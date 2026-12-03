"""Resumable multi-seed experiment runner for Loop-HSB (18k scaling + midpoint supervision + 30% anchors)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.eval.eval_suite import (
    aggregate_multi_seed_reports,
    run_pilot_audit,
    run_seed_full_eval,
)
from src.tiny_vm.airgap import verify_oracle_airgap
from src.train.baselines import run_b1_majority_voting, run_b2_flat_hsb, run_upper_oracle
from src.train.bootstrap_loop import run_loop_hsb
from src.train.stage0_pretrain import train_stage0


ROOT = Path(__file__).resolve().parent


def _ensure_stage0(cfg: dict[str, Any], seed: int) -> tuple[Path, Path]:
    m0_trm = ROOT / f"checkpoints/seed_{seed}/M0_atomic_base.pt"
    m0_flat = ROOT / f"checkpoints/seed_{seed}/M0_flat_base.pt"
    if not m0_trm.exists():
        train_stage0(cfg, arch="loop_trm", seed=seed, save_path=m0_trm)
    else:
        print(f"[Resume] Using existing {m0_trm}", flush=True)
    if not m0_flat.exists():
        train_stage0(cfg, arch="flat_gpt", seed=seed, save_path=m0_flat)
    else:
        print(f"[Resume] Using existing {m0_flat}", flush=True)
    return m0_trm, m0_flat


def _run_or_load(summary_path: Path, fn) -> dict[str, Any]:
    if summary_path.exists():
        print(f"[Resume] Loaded existing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    res = fn()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_seed(
    cfg: dict[str, Any],
    seed: int,
    run_upper: bool,
    run_ablations: bool,
    exp_tag: str = "v2_18k",
) -> dict[str, Any]:
    """Runs all experimental groups and full evaluation for one random seed."""
    verify_oracle_airgap()
    m0_trm, m0_flat = _ensure_stage0(cfg, seed=seed)

    if seed == int(cfg["seed"]):
        pilot_file = ROOT / f"results/seed_{seed}/pilot_audit.json"
        if not pilot_file.exists():
            run_pilot_audit(cfg, m0_ckpt_path=m0_trm, seed=seed, out_path=pilot_file)

    base_dir = ROOT / f"checkpoints/{exp_tag}/seed_{seed}"
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ours-Full (LoopTRM + 2+2 HSB + 30% Anchor + Midpoint Supervision)
    ours_sum = _run_or_load(
        base_dir / "ours_full/summary.json",
        lambda: run_loop_hsb(
            cfg, m0_trm, run_name="ours_full", seed=seed, save_dir=base_dir / "ours_full", lambda_mid_override=0.5
        ),
    )

    # 2. Ours-NoMid (LoopTRM + 2+2 HSB + 30% Anchor, lambda_mid=0.0)
    ours_nomid_sum = _run_or_load(
        base_dir / "ours_nomid/summary.json",
        lambda: run_loop_hsb(
            cfg, m0_trm, run_name="ours_nomid", seed=seed, save_dir=base_dir / "ours_nomid", lambda_mid_override=0.0
        ),
    )

    # 3. B2-FlatGPT+HSB (parameter-matched 6-layer FlatGPT + 2+2 HSB + 30% Anchor)
    b2_sum = _run_or_load(
        base_dir / "b2_flat_hsb/summary.json",
        lambda: run_b2_flat_hsb(
            cfg, m0_flat, seed=seed, save_dir=base_dir / "b2_flat_hsb", lambda_mid=0.0, run_name="b2_flat_hsb"
        ),
    )

    # 4. B2-FlatGPT+Mid-Aux (layer-3 midpoint aux head for fair architectural comparison)
    b2_mid_sum = _run_or_load(
        base_dir / "b2_flat_mid/summary.json",
        lambda: run_b2_flat_hsb(
            cfg, m0_flat, seed=seed, save_dir=base_dir / "b2_flat_mid", lambda_mid=0.5, run_name="b2_flat_mid"
        ),
    )

    # 5. B1-Majority Voting (same 18k + 30% Anchor + Pseudo-Val early stop, capped at max(8, ours_h_final))
    b1_max_h = max(8, int(ours_sum.get("h_final", 8)))
    b1_sum = _run_or_load(
        base_dir / "b1_mv/summary.json",
        lambda: run_b1_majority_voting(
            cfg, m0_trm, seed=seed, save_dir=base_dir / "b1_mv", max_horizon=b1_max_h
        ),
    )

    ckpt_map: dict[str, str | Path] = {
        "B0": m0_trm,
        "B1": Path(b1_sum["final_checkpoint"]),
        "B2": Path(b2_sum["final_checkpoint"]),
        "B2_Mid": Path(b2_mid_sum["final_checkpoint"]),
        "Ours_NoMid": Path(ours_nomid_sum["final_checkpoint"]),
        "Ours": Path(ours_sum["final_checkpoint"]),
    }

    # 6. Optional 10%-anchor ablation (primary seed)
    if run_ablations:
        low_anc_sum = _run_or_load(
            base_dir / "ours_low_anchor/summary.json",
            lambda: run_loop_hsb(
                cfg,
                m0_trm,
                run_name="ours_low_anchor",
                seed=seed,
                save_dir=base_dir / "ours_low_anchor",
                lambda_mid_override=0.5,
                anchor_ratio_override=0.10,
            ),
        )
        ckpt_map["Ours_LowAnchor"] = Path(low_anc_sum["final_checkpoint"])

    # 7. Upper-Oracle bound (identical 18k + 30% Anchor + Midpoint Supervision)
    if run_upper:
        upper_max_h = max(12, int(ours_sum.get("h_final", 12)))
        upper_sum = _run_or_load(
            base_dir / "upper_oracle/summary.json",
            lambda: run_upper_oracle(
                cfg, m0_trm, seed=seed, save_dir=base_dir / "upper_oracle", max_horizon=upper_max_h
            ),
        )
        ckpt_map["Upper"] = Path(upper_sum["final_checkpoint"])

    eval_file = ROOT / f"results/{exp_tag}/seed_{seed}/eval_suite.json"
    if eval_file.exists():
        print(f"[Resume] Loaded existing {eval_file}", flush=True)
        return json.loads(eval_file.read_text(encoding="utf-8"))
    return run_seed_full_eval(cfg, seed, ckpt_map, ours_sum, b1_sum, out_path=eval_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Loop-HSB upgraded multi-seed experiments")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--exp-tag", default="v2_18k")
    parser.add_argument("--all-upper", action="store_true", help="Run Upper oracle on every seed")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    reports: list[dict[str, Any]] = []
    primary_seed = int(cfg["seeds"][0])
    for s in args.seeds:
        print(f"\n================ RUNNING SEED {s} ({args.exp_tag}) ================", flush=True)
        rep = run_seed(
            cfg,
            seed=s,
            run_upper=(s == primary_seed or args.all_upper),
            run_ablations=(s == primary_seed),
            exp_tag=args.exp_tag,
        )
        reports.append(rep)
        aggregate_multi_seed_reports(reports, out_path=ROOT / "results/aggregated_eval.json")
        # Compact summary print for immediate inspection
        k2m = rep["k2"]["models"]
        print(f"\n--- Seed {s} Horizon Exact Match Summary ---", flush=True)
        for m_name, curve in k2m.items():
            row = "  ".join(f"H{h}={curve[h]*100:5.1f}%" for h in ("1", "2", "4", "6", "8", "12", "16") if h in curve)
            print(f"  {m_name:14s}: {row}", flush=True)

    print(
        f"\nCompleted seeds {args.seeds} in {(time.perf_counter() - t0)/60:.1f} min -> results/aggregated_eval.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
