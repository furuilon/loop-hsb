"""Core verifier-free Loop-HSB bootstrapping engine (strictly air-gapped from any external interpreter)."""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

from src.model.flat_gpt import FlatGPT
from src.model.loop_trm import LoopTRM
from src.tiny_vm.airgap import verify_oracle_airgap
from src.tiny_vm.hsb_views import HSBItemResult, run_hsb_batch
from src.tiny_vm.isa import Program, State, encode_input, pad_batch
from src.tiny_vm.program_gen import generate_batch, generate_stage0_items


# (token_ids, target_state, sample_weight, mid_state, mid_alpha)
# mid_alpha < 0.0 marks records without midpoint supervision (e.g., H <= 1 anchors or swapped views)
Record = tuple[list[int], State, float, State, float]
_ZERO_STATE: State = (0, 0, 0, 0)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_from_ckpt(ckpt_path: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = payload["arch"]
    cfg_dict = dict(payload["config"])
    cfg_dict.pop("arch", None)
    if arch == "loop_trm":
        model: torch.nn.Module = LoopTRM(**cfg_dict).to(device)
    elif arch == "flat_gpt":
        model = FlatGPT(**cfg_dict).to(device)
    else:
        raise ValueError(f"Unsupported arch in checkpoint: {arch}")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


@torch.inference_mode()
def predict_states_batched(
    model: torch.nn.Module,
    states: Sequence[State],
    progs: Sequence[Program],
    num_steps: int,
    device: torch.device,
    batch_size: int = 256,
    temperature: float = 0.0,
    num_samples: int = 1,
) -> list[Any]:
    """Length-bucketed bf16 inference returning list of State (num_samples==1) or list[list[State]]."""
    model.eval()
    n = len(states)
    if n == 0:
        return []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    seqs = [encode_input(s, p) for s, p in zip(states, progs)]
    order = sorted(range(n), key=lambda i: len(seqs[i]))
    results: list[Any] = [None] * n

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        idxs = order[start:end]
        batch_seqs = [seqs[i] for i in idxs]
        padded, masks = pad_batch(batch_seqs)
        x = torch.tensor(padded, dtype=torch.long, device=device)
        m = torch.tensor(masks, dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            preds = model.predict(
                x, m, num_steps=num_steps, temperature=temperature, num_samples=num_samples
            )
        preds_cpu = preds.cpu().tolist()
        if num_samples == 1:
            for orig_i, row in zip(idxs, preds_cpu):
                results[orig_i] = tuple(int(v) for v in row)
        else:
            for orig_i, item in zip(idxs, preds_cpu):
                results[orig_i] = [tuple(int(v) for v in s_row) for s_row in item]
    return results


@torch.inference_mode()
def evaluate_encoded_exact_match(
    model: torch.nn.Module,
    records: Sequence[Record],
    num_steps: int,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """Computes greedy 4-register Exact Match on pre-encoded pseudo-validation records."""
    if not records:
        return 0.0
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    order = sorted(range(len(records)), key=lambda i: len(records[i][0]))
    correct = 0
    total = len(records)

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        idxs = order[start:end]
        seqs = [records[i][0] for i in idxs]
        tgts = [records[i][1] for i in idxs]
        padded, masks = pad_batch(seqs)
        x = torch.tensor(padded, dtype=torch.long, device=device)
        m = torch.tensor(masks, dtype=torch.long, device=device)
        y = torch.tensor(tgts, dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            preds = model.predict(x, m, num_steps=num_steps, temperature=0.0)
        correct += int((preds == y).all(dim=-1).sum().item())
    return correct / max(1, total)


def make_chunk_predictor(
    model: torch.nn.Module,
    num_steps: int,
    device: torch.device,
    batch_size: int = 256,
) -> Callable[[Sequence[State], Sequence[Program]], list[State]]:
    def _predict(states: Sequence[State], progs: Sequence[Program]) -> list[State]:
        return predict_states_batched(
            model, states, progs, num_steps=num_steps, device=device, batch_size=batch_size, temperature=0.0
        )

    return _predict


def _collate_records(
    batch: Sequence[Record],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    wts = [b[2] for b in batch]
    mids = [b[3] for b in batch]
    alphas = [b[4] for b in batch]
    padded, masks = pad_batch(seqs)
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(masks, dtype=torch.long),
        torch.tensor(tgts, dtype=torch.long),
        torch.tensor(wts, dtype=torch.float32),
        torch.tensor(mids, dtype=torch.long),
        torch.tensor(alphas, dtype=torch.float32),
    )


def build_anchor_records_from_m0(
    m0_model: torch.nn.Module,
    count: int,
    t_atomic: int,
    seed: int,
    device: torch.device,
    max_horizon: int = 1,
) -> list[Record]:
    """
    Constructs Stage 0 atomic anchor records using the frozen M0 base model itself,
    preserving strict air-gap isolation without importing any external interpreter.
    """
    items = generate_stage0_items(count, seed=seed, max_horizon=max_horizon)
    states = [s0 for s0, _ in items]
    progs = [p for _, p in items]
    preds = predict_states_batched(
        m0_model, states, progs, num_steps=t_atomic, device=device, batch_size=256, temperature=0.0
    )
    return [(encode_input(s0, p), y, 1.0, _ZERO_STATE, -1.0) for (s0, p), y in zip(items, preds)]


def probe_next_horizon(
    model: torch.nn.Module,
    h_prev: int,
    ladder: list[int],
    t_map: dict[int, int],
    probe_size: int,
    min_accept_rate: float,
    infer_batch_size: int,
    max_unroll: int,
    seed: int,
    device: torch.device,
) -> tuple[Optional[int], int, dict[int, float]]:
    """
    Probes the next rung(s) above h_prev on unlabeled programs via 2+2 HSB views
    and selects the highest rung achieving >= min_accept_rate consensus acceptance.
    """
    max_lookahead = 1 if h_prev <= 2 else 2
    candidates = [h for h in ladder if h > h_prev][:max_lookahead]
    if not candidates:
        return None, h_prev, {}

    b_try_list = [h_prev]
    half_b = max(1, h_prev // 2)
    if half_b < h_prev:
        b_try_list.append(half_b)

    rates: dict[int, float] = {}
    chosen: Optional[int] = None
    chosen_b_max = h_prev

    for b_try in b_try_list:
        t_chunk = int(t_map.get(b_try, t_map.get(h_prev, 4)))
        predictor = make_chunk_predictor(model, num_steps=t_chunk, device=device, batch_size=infer_batch_size)
        for idx, h_cand in enumerate(candidates):
            probe_items = generate_batch(
                count=probe_size,
                horizon_min=h_cand,
                horizon_max=h_cand,
                seed=seed + idx * 97 + h_cand,
                allow_while=(h_cand >= 4),
                split="train",
            )
            res = run_hsb_batch(
                items=probe_items,
                chunk_predictor=predictor,
                b_max=b_try,
                infer_batch_size=infer_batch_size,
                max_unroll=max_unroll,
                seed=seed + idx * 131 + b_try,
            )
            accept_rate = sum(1 for r in res if r.consensus_state is not None) / max(1, len(res))
            rates[h_cand] = max(rates.get(h_cand, 0.0), accept_rate)
            if accept_rate >= min_accept_rate:
                chosen = h_cand
                chosen_b_max = b_try
        if chosen is not None:
            break
    return chosen, chosen_b_max, rates


def collect_hsb_pseudo_pool(
    model: torch.nn.Module,
    h_prev: int,
    h_target: int,
    t_map: dict[int, int],
    collect_size: int,
    infer_batch_size: int,
    max_unroll: int,
    aug_max_ratio: float,
    hard_sample_weight: float,
    pseudo_val_ratio: float,
    seed: int,
    device: torch.device,
) -> tuple[list[Record], list[Record], dict[str, Any]]:
    """
    Collects Direct-Free >= 3/4 consensus pseudo-labels with midpoint latent targets,
    splits 90/10 into (train_pool, pseudo_val_pool) before adding capped pi3/pi4
    augmentations strictly to the training split.
    """
    h_lo = min(h_target, max(h_prev + 1, int(0.75 * h_target)))
    items = generate_batch(
        count=collect_size,
        horizon_min=h_lo,
        horizon_max=h_target,
        seed=seed,
        allow_while=(h_target >= 4),
        split="train",
    )
    t_chunk = int(t_map[h_prev])
    predictor = make_chunk_predictor(model, num_steps=t_chunk, device=device, batch_size=infer_batch_size)

    t0 = time.perf_counter()
    hsb_results: list[HSBItemResult] = run_hsb_batch(
        items=items,
        chunk_predictor=predictor,
        b_max=h_prev,
        infer_batch_size=infer_batch_size,
        max_unroll=max_unroll,
        seed=seed + 17,
    )
    collect_sec = time.perf_counter() - t0

    accepted = [r for r in hsb_results if r.consensus_state is not None]
    accept_rate = len(accepted) / max(1, len(items))

    direct_preds: list[State] = []
    if accepted:
        t_direct = int(t_map[h_target])
        direct_preds = predict_states_batched(
            model,
            [r.s0 for r in accepted],
            [r.prog for r in accepted],
            num_steps=t_direct,
            device=device,
            batch_size=infer_batch_size,
            temperature=0.0,
        )

    rng = random.Random(seed + 53)
    paired = list(zip(accepted, direct_preds))
    rng.shuffle(paired)

    n_val = min(2000, max(50, int(round(len(paired) * pseudo_val_ratio)))) if len(paired) >= 200 else 0
    val_slice = paired[:n_val]
    train_slice = paired[n_val:]

    val_records: list[Record] = []
    for r, _ in val_slice:
        assert r.consensus_state is not None
        ms = r.mid_state if r.mid_state is not None else _ZERO_STATE
        ma = float(r.mid_alpha) if r.mid_alpha is not None else -1.0
        val_records.append((encode_input(r.s0, r.prog), r.consensus_state, 1.0, ms, ma))

    train_records: list[Record] = []
    aug_candidates: list[Record] = []
    hard_count = 0
    mid_valid_count = 0

    for r, s0_pred in train_slice:
        assert r.consensus_state is not None
        is_hard = s0_pred != r.consensus_state
        if is_hard:
            hard_count += 1
        w = float(hard_sample_weight) if is_hard else 1.0
        ms = r.mid_state if r.mid_state is not None else _ZERO_STATE
        ma = float(r.mid_alpha) if r.mid_alpha is not None else -1.0
        if ma > 0.0:
            mid_valid_count += 1
        train_records.append((encode_input(r.s0, r.prog), r.consensus_state, w, ms, ma))

        if r.pi3_aug is not None:
            a_s0, a_p, a_y, a_mid, a_alpha = r.pi3_aug
            ams = a_mid if a_mid is not None else _ZERO_STATE
            ama = float(a_alpha) if a_alpha is not None else -1.0
            aug_candidates.append((encode_input(a_s0, a_p), a_y, 1.0, ams, ama))
        if r.pi4_aug is not None:
            a_s0, a_p, a_y = r.pi4_aug
            aug_candidates.append((encode_input(a_s0, a_p), a_y, 1.0, _ZERO_STATE, -1.0))

    rng.shuffle(aug_candidates)
    max_aug = int((aug_max_ratio / max(1e-6, 1.0 - aug_max_ratio)) * len(train_records))
    selected_aug = aug_candidates[:max_aug]
    train_records.extend(selected_aug)

    stats = {
        "h_lo": h_lo,
        "h_target": h_target,
        "queried": len(items),
        "accepted_primary": len(accepted),
        "accept_rate": accept_rate,
        "hard_super_coverage_rate": hard_count / max(1, len(train_slice)),
        "midpoint_coverage_rate": mid_valid_count / max(1, len(train_slice)),
        "val_records": len(val_records),
        "aug_added": len(selected_aug),
        "total_train_records": len(train_records),
        "collect_seconds": collect_sec,
    }
    return train_records, val_records, stats


def _sample_with_replacement_if_needed(pool: Sequence[Record], n: int, rng: random.Random) -> list[Record]:
    if n <= 0 or not pool:
        return []
    if len(pool) >= n:
        return rng.sample(list(pool), n)
    out = list(pool)
    out.extend(rng.choices(pool, k=n - len(pool)))
    return out


def train_round_reset_to_m0(
    m0_ckpt_path: str | Path,
    round_records: list[Record],
    val_records: list[Record],
    history_pools: list[list[Record]],
    anchor_records: list[Record],
    t_lo: int,
    t_hi: int,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    lambda_mid: float = 0.5,
    anchor_ratio_override: float | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """
    Reset-to-M0 full re-compilation on a balanced mixture (default 45% new frontier /
    25% stratified history replay / 30% atomic anchors) with Pseudo-Val early stopping.
    """
    _set_seed(seed)
    model, m0_payload = load_model_from_ckpt(m0_ckpt_path, device)
    b_cfg = cfg["bootstrap"]
    rng = random.Random(seed + 303)

    anchor_ratio = float(anchor_ratio_override if anchor_ratio_override is not None else b_cfg["anchor_ratio"])
    new_ratio = float(b_cfg.get("new_ratio", 0.45))
    history_ratio = float(b_cfg.get("history_ratio", 0.25))

    n_new = len(round_records)
    replay_records: list[Record] = []
    if history_pools and history_ratio > 0.0:
        eff_new_ratio = max(0.10, 1.0 - anchor_ratio - history_ratio)
        n_hist_total = int(round(n_new * (history_ratio / eff_new_ratio)))
        per_pool = max(200, n_hist_total // len(history_pools))
        for pool in history_pools:
            replay_records.extend(_sample_with_replacement_if_needed(pool, per_pool, rng))
        n_anchors = int(round(n_new * (anchor_ratio / eff_new_ratio)))
    else:
        eff_new_ratio = max(0.10, 1.0 - anchor_ratio)
        n_anchors = int(round(n_new * (anchor_ratio / eff_new_ratio)))

    sampled_anchors = _sample_with_replacement_if_needed(anchor_records, max(300, n_anchors), rng)
    all_records = list(round_records) + replay_records + sampled_anchors
    batch_size = int(b_cfg["train_batch_size"])

    indexed = [(len(r[0]) + rng.randint(0, 4), r) for r in all_records]
    indexed.sort(key=lambda pair: pair[0])
    ordered = [pair[1] for pair in indexed]
    cached_batches = [
        _collate_records(ordered[start : start + batch_size])
        for start in range(0, len(ordered), batch_size)
    ]
    del indexed, ordered, all_records

    max_epochs = int(b_cfg.get("max_epochs_per_round", 14))
    patience = int(b_cfg.get("early_stop_patience", 3))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(b_cfg["lr"]), weight_decay=float(b_cfg["weight_decay"])
    )
    total_steps = max(1, max_epochs * len(cached_batches))
    warmup_steps = max(20, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    final_loss = 0.0
    final_mid_ce = 0.0
    final_tf_exact = 0.0
    best_val_em = -1.0
    best_epoch = 0
    best_state: Optional[dict[str, torch.Tensor]] = None
    no_improve = 0
    epochs_run = 0

    batch_indices = list(range(len(cached_batches)))
    for epoch_idx in range(1, max_epochs + 1):
        epochs_run = epoch_idx
        model.train()
        rng.shuffle(batch_indices)
        loss_sum = 0.0
        mid_sum = 0.0
        ex_sum = 0.0
        n_b = 0

        for b_idx in batch_indices:
            x, mask, y, w, mid_y, mid_a = cached_batches[b_idx]
            t_steps = rng.randint(t_lo, t_hi)
            optimizer.zero_grad(set_to_none=True)

            seq_len = x.shape[1]
            n_chunks = 4 if (seq_len > 180 or t_steps >= 20) else (2 if (seq_len > 90 or t_steps >= 12) else 1)
            bsz_cur = x.shape[0]

            if n_chunks == 1 or bsz_cur < n_chunks:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    loss, st = model.compute_loss(
                        x.to(device, non_blocking=True),
                        mask.to(device, non_blocking=True),
                        y.to(device, non_blocking=True),
                        num_steps=t_steps,
                        sample_weights=w.to(device, non_blocking=True),
                        mid_targets=mid_y.to(device, non_blocking=True),
                        mid_alphas=mid_a.to(device, non_blocking=True),
                        lambda_mid=lambda_mid,
                    )
                loss.backward()
                b_loss, b_mid, b_ex = st["loss"], st.get("mid_ce", 0.0), st["tf_exact"]
            else:
                step_size = math.ceil(bsz_cur / n_chunks)
                b_loss, b_mid, b_ex = 0.0, 0.0, 0.0
                for c_start in range(0, bsz_cur, step_size):
                    c_end = min(bsz_cur, c_start + step_size)
                    frac = (c_end - c_start) / bsz_cur
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                        sub_loss, st = model.compute_loss(
                            x[c_start:c_end].to(device, non_blocking=True),
                            mask[c_start:c_end].to(device, non_blocking=True),
                            y[c_start:c_end].to(device, non_blocking=True),
                            num_steps=t_steps,
                            sample_weights=w[c_start:c_end].to(device, non_blocking=True),
                            mid_targets=mid_y[c_start:c_end].to(device, non_blocking=True),
                            mid_alphas=mid_a[c_start:c_end].to(device, non_blocking=True),
                            lambda_mid=lambda_mid,
                        )
                    (sub_loss * frac).backward()
                    b_loss += st["loss"] * frac
                    b_mid += st.get("mid_ce", 0.0) * frac
                    b_ex += st["tf_exact"] * frac

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += b_loss
            mid_sum += b_mid
            ex_sum += b_ex
            n_b += 1

        final_loss = loss_sum / max(1, n_b)
        final_mid_ce = mid_sum / max(1, n_b)
        final_tf_exact = ex_sum / max(1, n_b)

        if val_records:
            val_em = evaluate_encoded_exact_match(
                model, val_records, num_steps=t_hi, device=device, batch_size=256
            )
            if val_em > best_val_em + 1e-4:
                best_val_em = val_em
                best_epoch = epoch_idx
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience and epoch_idx >= patience + 2:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        del best_state

    elapsed = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )
    del cached_batches, optimizer, scheduler, replay_records, sampled_anchors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if peak_vram_gb > 3.0:
        raise RuntimeError(f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 3.0 GB hard limit!")

    model.eval()
    return model, {
        "arch": m0_payload["arch"],
        "new_samples": n_new,
        "anchor_ratio": anchor_ratio,
        "lambda_mid": float(lambda_mid),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_pseudo_val_em": max(0.0, best_val_em),
        "final_loss": final_loss,
        "final_mid_ce": final_mid_ce,
        "final_tf_exact": final_tf_exact,
        "train_seconds": elapsed,
        "peak_vram_gb": peak_vram_gb,
    }


def run_loop_hsb(
    cfg: dict[str, Any],
    m0_ckpt_path: str | Path,
    run_name: str = "ours",
    seed: int = 42,
    save_dir: str | Path | None = None,
    lambda_mid_override: float | None = None,
    anchor_ratio_override: float | None = None,
    collect_size_override: int | None = None,
) -> dict[str, Any]:
    """Executes the multi-round verifier-free Loop-HSB geometric frontier bootstrapping loop."""
    verify_oracle_airgap()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    b_cfg = cfg["bootstrap"]
    ladder = [int(h) for h in b_cfg["ladder"]]
    t_map = {int(k): int(v) for k, v in b_cfg["t_map"].items()}
    lambda_mid = float(lambda_mid_override if lambda_mid_override is not None else b_cfg.get("lambda_mid", 0.5))
    collect_size = int(collect_size_override if collect_size_override is not None else b_cfg["collect_size"])
    max_hist_per_rung = int(b_cfg.get("max_history_per_rung", 15000))

    out_dir = Path(save_dir) if save_dir is not None else Path(f"checkpoints/seed_{seed}/{run_name}")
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

    for rnd in range(1, len(ladder) + 1):
        h_target, b_max_used, probe_rates = probe_next_horizon(
            model=current_model,
            h_prev=h_prev,
            ladder=ladder,
            t_map=t_map,
            probe_size=int(b_cfg["probe_size"]),
            min_accept_rate=float(b_cfg["min_accept_rate"]),
            infer_batch_size=int(b_cfg["infer_batch_size"]),
            max_unroll=int(cfg["vm"]["max_while_unroll"]),
            seed=seed * 1000 + rnd * 31,
            device=device,
        )
        if h_target is None:
            stalled_rounds += 1
            round_logs.append(
                {
                    "round": rnd,
                    "h_prev": h_prev,
                    "h_target": None,
                    "probe_rates": probe_rates,
                    "stalled": True,
                }
            )
            print(f"[{run_name}:seed{seed}] Round {rnd} stalled at H_prev={h_prev}, rates={probe_rates}", flush=True)
            if stalled_rounds >= 2 or not probe_rates:
                break
            continue

        stalled_rounds = 0
        round_records, val_records, collect_stats = collect_hsb_pseudo_pool(
            model=current_model,
            h_prev=b_max_used,
            h_target=h_target,
            t_map=t_map,
            collect_size=collect_size,
            infer_batch_size=int(b_cfg["infer_batch_size"]),
            max_unroll=int(cfg["vm"]["max_while_unroll"]),
            aug_max_ratio=float(b_cfg["aug_max_ratio"]),
            hard_sample_weight=float(b_cfg["hard_sample_weight"]),
            pseudo_val_ratio=float(b_cfg.get("pseudo_val_ratio", 0.10)),
            seed=seed * 1000 + rnd * 59,
            device=device,
        )

        if len(round_records) < 200:
            round_logs.append(
                {
                    "round": rnd,
                    "h_prev": h_prev,
                    "h_target": h_target,
                    "probe_rates": probe_rates,
                    "collect": collect_stats,
                    "stalled": True,
                }
            )
            break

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
            lambda_mid=lambda_mid,
            anchor_ratio_override=anchor_ratio_override,
        )

        ckpt_file = out_dir / f"M{rnd}_H{h_target}.pt"
        torch.save(
            {
                "arch": m0_payload["arch"],
                "run_name": run_name,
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

        # Trim stored history pool to bound host RAM on 16GB workstations
        if len(round_records) > max_hist_per_rung:
            rng_trim = random.Random(seed + rnd * 19)
            history_pools.append(rng_trim.sample(round_records, max_hist_per_rung))
        else:
            history_pools.append(round_records)
        del val_records
        h_prev = h_target

        entry = {
            "round": rnd,
            "h_target": h_target,
            "b_max_used": b_max_used,
            "probe_rates": probe_rates,
            "collect": collect_stats,
            "train": train_stats,
            "checkpoint": str(ckpt_file),
        }
        round_logs.append(entry)
        print(
            f"[{run_name}:seed{seed}] Round {rnd} -> H={h_target} (b_max={b_max_used}) | "
            f"accept={collect_stats['accept_rate']*100:.1f}% mid_cov={collect_stats['midpoint_coverage_rate']*100:.1f}% "
            f"pval_em={train_stats['best_pseudo_val_em']*100:.1f}% (ep={train_stats['best_epoch']}/{train_stats['epochs_run']}) "
            f"loss={train_stats['final_loss']:.4f} collect={collect_stats['collect_seconds']:.1f}s "
            f"train={train_stats['train_seconds']:.1f}s vram={train_stats['peak_vram_gb']:.2f}GB",
            flush=True,
        )

        if h_prev >= ladder[-1]:
            break

    del history_pools, anchor_records
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "run_name": run_name,
        "arch": m0_payload["arch"],
        "seed": seed,
        "lambda_mid": lambda_mid,
        "collect_size": collect_size,
        "h_final": h_prev,
        "final_checkpoint": str(latest_ckpt),
        "rounds": round_logs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
