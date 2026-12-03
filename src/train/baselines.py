"""Controlled baseline runners: B1 (Majority Voting), B2 (FlatGPT+HSB), FlatGPT+Mid, and Upper (Oracle)."""

from __future__ import annotations

import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from src.tiny_vm.isa import Program, State, encode_input
from src.tiny_vm.program_gen import generate_batch
from src.tiny_vm.vm_oracle import exec_program, exec_program_trace
from src.train.bootstrap_loop import (
    Record,
    _ZERO_STATE,
    build_anchor_records_from_m0,
    load_model_from_ckpt,
    predict_states_batched,
    run_loop_hsb,
    train_round_reset_to_m0,
)


def _majority_vote_collect(
    model: torch.nn.Module,
    items: list[tuple[State, Program]],
    num_steps: int,
    temperature: float,
    infer_batch_size: int,
    pseudo_val_ratio: float,
    seed: int,
    device: torch.device,
) -> tuple[list[Record], list[Record], dict[str, Any]]:
    """Direct 4-sample temperature majority voting (>= 3/4 agreement) with 90/10 Pseudo-Val split."""
    t0 = time.perf_counter()
    sampled = predict_states_batched(
        model,
        [s0 for s0, _ in items],
        [p for _, p in items],
        num_steps=num_steps,
        device=device,
        batch_size=max(32, infer_batch_size // 4),
        temperature=temperature,
        num_samples=4,
    )
    elapsed = time.perf_counter() - t0

    accepted: list[Record] = []
    for (s0, prog), four_preds in zip(items, sampled):
        top_state, cnt = Counter(four_preds).most_common(1)[0]
        if cnt >= 3:
            accepted.append((encode_input(s0, prog), top_state, 1.0, _ZERO_STATE, -1.0))

    rng = random.Random(seed + 19)
    rng.shuffle(accepted)
    n_val = min(2000, max(50, int(round(len(accepted) * pseudo_val_ratio)))) if len(accepted) >= 200 else 0
    val_records = accepted[:n_val]
    train_records = accepted[n_val:]

    stats = {
        "queried": len(items),
        "accepted_primary": len(accepted),
        "accept_rate": len(accepted) / max(1, len(items)),
        "val_records": len(val_records),
        "collect_seconds": elapsed,
    }
    return train_records, val_records, stats


def run_b1_majority_voting(
    cfg: dict[str, Any],
    m0_ckpt_path: str | Path,
    seed: int = 42,
    save_dir: str | Path | None = None,
    max_horizon: int = 16,
) -> dict[str, Any]:
    """B1: Identical LoopTRM, Reset-to-M0, 45/25/30 replay, and Pseudo-Val early stopping with direct MV."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_cfg = cfg["bootstrap"]
    ladder = [int(h) for h in b_cfg["ladder"] if int(h) <= max_horizon]
    t_map = {int(k): int(v) for k, v in b_cfg["t_map"].items()}
    tau = float(b_cfg["b1_temperature"])
    max_hist_per_rung = int(b_cfg.get("max_history_per_rung", 15000))
    out_dir = Path(save_dir) if save_dir is not None else Path(f"checkpoints/seed_{seed}/b1_mv")
    out_dir.mkdir(parents=True, exist_ok=True)

    current_model, m0_payload = load_model_from_ckpt(m0_ckpt_path, device)
    h_init = int(cfg.get("stage0", {}).get("max_horizon", 1))
    t_atomic = int(t_map.get(h_init, 3))
    anchor_records = build_anchor_records_from_m0(
        current_model,
        count=int(b_cfg.get("anchor_pool_size", 12000)),
        t_atomic=t_atomic,
        seed=seed * 1000 + 7,
        device=device,
        max_horizon=h_init,
    )

    h_prev = h_init
    history_pools: list[list[Record]] = []
    round_logs: list[dict[str, Any]] = []
    stalled_rounds = 0
    latest_ckpt = Path(m0_ckpt_path)

    for rnd, h_target in enumerate(ladder, start=1):
        h_lo = min(h_target, max(h_prev + 1, int(0.75 * h_target)))
        items = generate_batch(
            count=int(b_cfg["collect_size"]),
            horizon_min=h_lo,
            horizon_max=h_target,
            seed=seed * 1000 + rnd * 59,
            allow_while=(h_target >= 4),
            split="train",
        )
        round_records, val_records, collect_stats = _majority_vote_collect(
            model=current_model,
            items=items,
            num_steps=int(t_map[h_target]),
            temperature=tau,
            infer_batch_size=int(b_cfg["infer_batch_size"]),
            pseudo_val_ratio=float(b_cfg.get("pseudo_val_ratio", 0.10)),
            seed=seed * 1000 + rnd * 67,
            device=device,
        )
        if len(round_records) < 200:
            stalled_rounds += 1
            round_logs.append(
                {"round": rnd, "h_target": h_target, "collect": collect_stats, "stalled": True}
            )
            print(f"[b1_mv:seed{seed}] Round {rnd} H={h_target} stalled (accept={len(round_records)})", flush=True)
            if stalled_rounds >= 2:
                break
            continue
        stalled_rounds = 0

        del current_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        new_model, train_stats = train_round_reset_to_m0(
            m0_ckpt_path=m0_ckpt_path,
            round_records=round_records,
            val_records=val_records,
            history_pools=history_pools,
            anchor_records=anchor_records,
            t_lo=int(t_map[h_prev]),
            t_hi=int(t_map[h_target]),
            cfg=cfg,
            seed=seed * 1000 + rnd * 83,
            device=device,
            lambda_mid=0.0,
        )
        ckpt_file = out_dir / f"M{rnd}_H{h_target}.pt"
        torch.save(
            {
                "arch": m0_payload["arch"],
                "run_name": "b1_mv",
                "seed": seed,
                "round": rnd,
                "horizon": h_target,
                "config": new_model.config_dict(),
                "state_dict": new_model.state_dict(),
            },
            ckpt_file,
        )
        latest_ckpt = ckpt_file
        current_model = new_model
        if len(round_records) > max_hist_per_rung:
            history_pools.append(random.Random(seed + rnd).sample(round_records, max_hist_per_rung))
        else:
            history_pools.append(round_records)
        del val_records
        h_prev = h_target
        round_logs.append(
            {
                "round": rnd,
                "h_target": h_target,
                "collect": collect_stats,
                "train": train_stats,
                "checkpoint": str(ckpt_file),
            }
        )
        print(
            f"[b1_mv:seed{seed}] Round {rnd} -> H={h_target} | "
            f"accept={collect_stats['accept_rate']*100:.1f}% "
            f"pval_em={train_stats['best_pseudo_val_em']*100:.1f}% "
            f"train={train_stats['train_seconds']:.1f}s vram={train_stats['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    del history_pools, anchor_records
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "run_name": "b1_mv",
        "arch": m0_payload["arch"],
        "seed": seed,
        "h_final": h_prev,
        "final_checkpoint": str(latest_ckpt),
        "rounds": round_logs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_b2_flat_hsb(
    cfg: dict[str, Any],
    m0_flat_ckpt_path: str | Path,
    seed: int = 42,
    save_dir: str | Path | None = None,
    lambda_mid: float = 0.0,
    run_name: str = "b2_flat_hsb",
) -> dict[str, Any]:
    """B2: Parameter-matched 6-layer FlatGPT running identical 2+2 HSB self-bootstrapping."""
    out_dir = Path(save_dir) if save_dir is not None else Path(f"checkpoints/seed_{seed}/{run_name}")
    return run_loop_hsb(
        cfg=cfg,
        m0_ckpt_path=m0_flat_ckpt_path,
        run_name=run_name,
        seed=seed,
        save_dir=out_dir,
        lambda_mid_override=lambda_mid,
    )


def run_upper_oracle(
    cfg: dict[str, Any],
    m0_ckpt_path: str | Path,
    seed: int = 42,
    save_dir: str | Path | None = None,
    max_horizon: int = 16,
) -> dict[str, Any]:
    """Upper bound: Identical LoopTRM, 45/25/30 anchor replay, and midpoint supervision with exact oracle labels."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_cfg = cfg["bootstrap"]
    ladder = [int(h) for h in b_cfg["ladder"] if int(h) <= max_horizon]
    t_map = {int(k): int(v) for k, v in b_cfg["t_map"].items()}
    lambda_mid = float(b_cfg.get("lambda_mid", 0.5))
    pseudo_val_ratio = float(b_cfg.get("pseudo_val_ratio", 0.10))
    max_hist_per_rung = int(b_cfg.get("max_history_per_rung", 15000))
    out_dir = Path(save_dir) if save_dir is not None else Path(f"checkpoints/seed_{seed}/upper_oracle")
    out_dir.mkdir(parents=True, exist_ok=True)

    current_model, m0_payload = load_model_from_ckpt(m0_ckpt_path, device)
    h_init = int(cfg.get("stage0", {}).get("max_horizon", 1))
    t_atomic = int(t_map.get(h_init, 3))
    anchor_records = build_anchor_records_from_m0(
        current_model,
        count=int(b_cfg.get("anchor_pool_size", 12000)),
        t_atomic=t_atomic,
        seed=seed * 1000 + 7,
        device=device,
        max_horizon=h_init,
    )
    del current_model

    h_prev = h_init
    history_pools: list[list[Record]] = []
    round_logs: list[dict[str, Any]] = []
    latest_ckpt = Path(m0_ckpt_path)
    low_val_streak = 0

    for rnd, h_target in enumerate(ladder, start=1):
        h_lo = min(h_target, max(h_prev + 1, int(0.75 * h_target)))
        items = generate_batch(
            count=int(b_cfg["collect_size"]),
            horizon_min=h_lo,
            horizon_max=h_target,
            seed=seed * 1000 + rnd * 59,
            allow_while=(h_target >= 4),
            split="train",
        )
        all_recs: list[Record] = []
        for s0, prog in items:
            trace = exec_program_trace(prog, s0)
            y_final = trace[-1]
            if len(prog) >= 2:
                mid_idx = len(prog) // 2
                y_mid = trace[mid_idx]
                alpha = mid_idx / float(len(prog))
            else:
                y_mid = _ZERO_STATE
                alpha = -1.0
            all_recs.append((encode_input(s0, prog), y_final, 1.0, y_mid, alpha))

        rng = random.Random(seed * 1000 + rnd * 71)
        rng.shuffle(all_recs)
        n_val = min(2000, max(100, int(round(len(all_recs) * pseudo_val_ratio))))
        val_records = all_recs[:n_val]
        round_records = all_recs[n_val:]

        new_model, train_stats = train_round_reset_to_m0(
            m0_ckpt_path=m0_ckpt_path,
            round_records=round_records,
            val_records=val_records,
            history_pools=history_pools,
            anchor_records=anchor_records,
            t_lo=int(t_map[h_prev]),
            t_hi=int(t_map[h_target]),
            cfg=cfg,
            seed=seed * 1000 + rnd * 83,
            device=device,
            lambda_mid=lambda_mid,
        )
        ckpt_file = out_dir / f"M{rnd}_H{h_target}.pt"
        torch.save(
            {
                "arch": m0_payload["arch"],
                "run_name": "upper_oracle",
                "seed": seed,
                "round": rnd,
                "horizon": h_target,
                "config": new_model.config_dict(),
                "state_dict": new_model.state_dict(),
            },
            ckpt_file,
        )
        del new_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        latest_ckpt = ckpt_file
        if len(round_records) > max_hist_per_rung:
            history_pools.append(random.Random(seed + rnd).sample(round_records, max_hist_per_rung))
        else:
            history_pools.append(round_records)
        h_prev = h_target
        round_logs.append(
            {
                "round": rnd,
                "h_target": h_target,
                "train": train_stats,
                "checkpoint": str(ckpt_file),
            }
        )
        print(
            f"[upper_oracle:seed{seed}] Round {rnd} -> H={h_target} | "
            f"val_em={train_stats['best_pseudo_val_em']*100:.1f}% "
            f"(ep={train_stats['best_epoch']}/{train_stats['epochs_run']}) "
            f"train={train_stats['train_seconds']:.1f}s vram={train_stats['peak_vram_gb']:.2f}GB",
            flush=True,
        )
        if train_stats["best_pseudo_val_em"] < 0.05:
            low_val_streak += 1
            if low_val_streak >= 2:
                break
        else:
            low_val_streak = 0

    del history_pools, anchor_records
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "run_name": "upper_oracle",
        "arch": m0_payload["arch"],
        "seed": seed,
        "h_final": h_prev,
        "final_checkpoint": str(latest_ckpt),
        "rounds": round_logs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
