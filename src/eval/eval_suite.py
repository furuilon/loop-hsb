"""Automated evaluation suite and LaTeX table/macro exporter (read-only oracle access)."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.loop_trm import count_parameters
from src.tiny_vm.hsb_views import run_hsb_batch
from src.tiny_vm.isa import MOD, NUM_REGS, CondStmt, Program, State, encode_input, pad_batch
from src.tiny_vm.program_gen import generate_batch, generate_stage0_items
from src.tiny_vm.vm_oracle import exec_program, exec_program_trace
from src.train.bootstrap_loop import load_model_from_ckpt, make_chunk_predictor, predict_states_batched


MODEL_DISPLAY_ORDER = [
    ("B0", "B0 (Atomic Base)"),
    ("B1", "B1 (Majority Voting)"),
    ("B2", "B2 (FlatGPT + HSB)"),
    ("B2_Mid", "FlatGPT + Mid-Aux"),
    ("Ours_NoMid", "Loop-HSB (w/o Mid-Sup)"),
    ("Ours", r"\textbf{Loop-HSB (Full)}"),
    ("Upper", "Upper (Oracle)"),
]

SINGLE_SEED_KEYS = frozenset({"Upper", "Ours_LowAnchor"})


def _pairwise_collision_stats(
    path_groups: Sequence[Sequence[State | None]],
    truths: Sequence[State],
) -> dict[str, float]:
    """Computes conditional/unconditional wrong-answer collision rates, acceptance, and purity."""
    total_pairs = 0
    both_wrong_pairs = 0
    same_wrong_pairs = 0
    accepted = 0
    accepted_correct = 0

    for paths, truth in zip(path_groups, truths):
        valid = [p for p in paths if p is not None]
        if valid:
            top_s, cnt = Counter(valid).most_common(1)[0]
            if cnt >= 3:
                accepted += 1
                if top_s == truth:
                    accepted_correct += 1

        m = len(paths)
        for i in range(m):
            for j in range(i + 1, m):
                pi, pj = paths[i], paths[j]
                if pi is None or pj is None:
                    continue
                total_pairs += 1
                if pi != truth and pj != truth:
                    both_wrong_pairs += 1
                    if pi == pj:
                        same_wrong_pairs += 1

    n = max(1, len(truths))
    kappa_cond = same_wrong_pairs / both_wrong_pairs if both_wrong_pairs > 0 else 0.0
    kappa_uncond = same_wrong_pairs / max(1, total_pairs)
    accept_rate = accepted / n
    purity = accepted_correct / accepted if accepted > 0 else 0.0
    return {
        "kappa_cond": kappa_cond,
        "kappa_uncond": kappa_uncond,
        "both_wrong_pairs": float(both_wrong_pairs),
        "same_wrong_pairs": float(same_wrong_pairs),
        "accept_rate": accept_rate,
        "purity": purity,
        "accepted_count": float(accepted),
    }


def run_pilot_audit(
    cfg: dict[str, Any],
    m0_ckpt_path: str | Path,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audits direct accuracy, 2+2 HSB decomposition accuracy, purity, and error collision rates."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_ckpt(m0_ckpt_path, device)
    e_cfg = cfg["eval"]
    b_cfg = cfg["bootstrap"]
    t_map = {int(k): int(v) for k, v in b_cfg["t_map"].items()}
    tau = float(b_cfg["b1_temperature"])
    infer_bs = int(b_cfg["infer_batch_size"])
    max_unroll = int(cfg["vm"]["max_while_unroll"])
    b_max = int(cfg.get("stage0", {}).get("max_horizon", 1))

    chunk_pred = make_chunk_predictor(
        model, num_steps=int(t_map.get(b_max, 3)), device=device, batch_size=infer_bs
    )
    per_h: dict[str, Any] = {}
    dec_kappas: list[float] = []
    samp_kappas: list[float] = []
    direct_accs: list[float] = []
    hsb_accs: list[float] = []
    hsb_purities: list[float] = []

    for h in [int(x) for x in e_cfg["pilot_horizons"]]:
        items = generate_batch(
            count=int(e_cfg["pilot_num_problems"]),
            horizon_min=h,
            horizon_max=h,
            seed=seed * 500 + h,
            allow_while=(h >= 4),
            split="ood_test" if h >= 4 else "any",
        )
        truths = [exec_program(p, s0) for s0, p in items]

        direct_preds = predict_states_batched(
            model,
            [s0 for s0, _ in items],
            [p for _, p in items],
            num_steps=int(t_map[h]),
            device=device,
            batch_size=infer_bs,
            temperature=0.0,
        )
        direct_acc = sum(1 for p, t in zip(direct_preds, truths) if p == t) / max(1, len(truths))

        hsb_res = run_hsb_batch(
            items=items,
            chunk_predictor=chunk_pred,
            b_max=b_max,
            infer_batch_size=infer_bs,
            max_unroll=max_unroll,
            seed=seed * 500 + h + 11,
        )
        dec_stats = _pairwise_collision_stats([r.path_states for r in hsb_res], truths)
        hsb_acc = sum(
            1 for r, t in zip(hsb_res, truths) if r.consensus_state is not None and r.consensus_state == t
        ) / max(1, len(truths))

        samp_paths = predict_states_batched(
            model,
            [s0 for s0, _ in items],
            [p for _, p in items],
            num_steps=int(t_map[h]),
            device=device,
            batch_size=max(32, infer_bs // 4),
            temperature=tau,
            num_samples=4,
        )
        samp_stats = _pairwise_collision_stats(samp_paths, truths)

        ratio = dec_stats["kappa_cond"] / max(samp_stats["kappa_cond"], 1e-6)
        dec_kappas.append(dec_stats["kappa_cond"])
        samp_kappas.append(samp_stats["kappa_cond"])
        direct_accs.append(direct_acc)
        hsb_accs.append(hsb_acc)
        hsb_purities.append(dec_stats["purity"])
        per_h[str(h)] = {
            "direct_acc": direct_acc,
            "hsb_acc": hsb_acc,
            "hsb_dec": dec_stats,
            "b1_samp": samp_stats,
            "kappa_ratio": ratio,
        }
        print(
            f"[Pilot H={h}] direct={direct_acc*100:.2f}% -> HSB_acc={hsb_acc*100:.2f}% | "
            f"purity: HSB={dec_stats['purity']*100:.2f}% vs B1={samp_stats['purity']*100:.2f}% | "
            f"kappa_uncond: HSB={dec_stats['kappa_uncond']:.5f} vs B1={samp_stats['kappa_uncond']:.4f}",
            flush=True,
        )

    mean_dec = float(np.mean(dec_kappas))
    mean_samp = float(np.mean(samp_kappas))
    mean_uncond_dec = float(np.mean([v["hsb_dec"]["kappa_uncond"] for v in per_h.values()]))
    mean_uncond_samp = float(np.mean([v["b1_samp"]["kappa_uncond"] for v in per_h.values()]))
    mean_direct = float(np.mean(direct_accs))
    mean_hsb_acc = float(np.mean(hsb_accs))
    mean_purity = float(np.mean(hsb_purities))
    overall_ratio = mean_dec / max(mean_samp, 1e-6)
    overall_uncond_ratio = mean_uncond_dec / max(mean_uncond_samp, 1e-6)
    threshold = float(e_cfg["pilot_kappa_ratio_threshold"])
    min_purity = float(e_cfg.get("pilot_min_purity", 0.95))

    kappa_ok = (
        (mean_dec < threshold * mean_samp)
        or (mean_dec < 0.01)
        or (mean_uncond_dec < 0.01 and mean_uncond_dec < threshold * mean_uncond_samp)
    )
    passed = (mean_hsb_acc > mean_direct) and (mean_purity >= min_purity) and kappa_ok

    report = {
        "seed": seed,
        "b_max": b_max,
        "per_horizon": per_h,
        "mean_direct_acc": mean_direct,
        "mean_hsb_acc": mean_hsb_acc,
        "mean_hsb_purity": mean_purity,
        "mean_kappa_dec": mean_dec,
        "mean_kappa_samp": mean_samp,
        "mean_kappa_uncond_dec": mean_uncond_dec,
        "mean_kappa_uncond_samp": mean_uncond_samp,
        "overall_kappa_ratio": overall_ratio,
        "overall_uncond_ratio": overall_uncond_ratio,
        "threshold": threshold,
        "min_purity": min_purity,
        "kappa_ok": kappa_ok,
        "passed": passed,
    }
    save_file = Path(out_path) if out_path else Path(f"results/seed_{seed}/pilot_audit.json")
    save_file.parent.mkdir(parents=True, exist_ok=True)
    save_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise RuntimeError(
            f"Pilot gate failed: hsb_acc={mean_hsb_acc*100:.2f}% vs direct={mean_direct*100:.2f}%, "
            f"purity={mean_purity*100:.2f}%, kappa_uncond={mean_uncond_dec:.5f}"
        )
    return report


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def eval_k1_pass_at_k(
    models: dict[str, torch.nn.Module],
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Support expansion evaluation: unbiased pass@k (k=1..64) across unseen composite horizons."""
    e_cfg = cfg["eval"]
    t_map = {int(k): int(v) for k, v in cfg["bootstrap"]["t_map"].items()}
    n_samples = int(e_cfg["k1_samples"])
    tau = float(e_cfg["k1_temperature"])
    ks = [1, 2, 4, 8, 16, 32, 64]
    out: dict[str, Any] = {}

    for h in [int(x) for x in e_cfg["horizons_k1"]]:
        items = generate_batch(
            count=int(e_cfg["k1_num_problems"]),
            horizon_min=h,
            horizon_max=h,
            seed=seed * 700 + h,
            allow_while=(h >= 4),
            split="ood_test" if h >= 4 else "any",
        )
        truths = [exec_program(p, s0) for s0, p in items]
        out[str(h)] = {}
        for name, model in models.items():
            sampled = predict_states_batched(
                model,
                [s0 for s0, _ in items],
                [p for _, p in items],
                num_steps=int(t_map.get(h, 10)),
                device=device,
                batch_size=12,
                temperature=tau,
                num_samples=n_samples,
            )
            curve = {str(k): 0.0 for k in ks}
            for preds_n, truth in zip(sampled, truths):
                c = sum(1 for p in preds_n if p == truth)
                for k in ks:
                    curve[str(k)] += _unbiased_pass_at_k(n_samples, c, k)
            n_items = max(1, len(truths))
            out[str(h)][name] = {k_str: v / n_items for k_str, v in curve.items()}
    return out


def eval_k2_horizon_and_ttc(
    models: dict[str, torch.nn.Module],
    ours_round_ckpts: list[tuple[int, str | Path]],
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Horizon generalization across H and test-time compute scaling across recurrent steps T."""
    e_cfg = cfg["eval"]
    t_map = {int(k): int(v) for k, v in cfg["bootstrap"]["t_map"].items()}
    horizons = [int(h) for h in e_cfg["horizons_k2"]]
    n_prob = int(e_cfg["k2_num_problems"])

    horizon_curves: dict[str, dict[str, float]] = {name: {} for name in models}
    round_curves: dict[str, dict[str, float]] = {}

    datasets_by_h: dict[int, tuple[list[tuple[State, Program]], list[State]]] = {}
    for h in horizons:
        if h <= 1:
            items = generate_stage0_items(n_prob, seed=seed * 800 + h, max_horizon=1)
        elif h < 4:
            items = generate_batch(
                count=n_prob, horizon_min=h, horizon_max=h, seed=seed * 800 + h, allow_while=False, split="any"
            )
        else:
            items = generate_batch(
                count=n_prob, horizon_min=h, horizon_max=h, seed=seed * 800 + h, allow_while=True, split="ood_test"
            )
        truths = [exec_program(p, s0) for s0, p in items]
        datasets_by_h[h] = (items, truths)

    for name, model in models.items():
        for h in horizons:
            items, truths = datasets_by_h[h]
            preds = predict_states_batched(
                model,
                [s0 for s0, _ in items],
                [p for _, p in items],
                num_steps=int(t_map.get(h, 16)),
                device=device,
                batch_size=256,
                temperature=0.0,
            )
            acc = sum(1 for p, t in zip(preds, truths) if p == t) / max(1, len(truths))
            horizon_curves[name][str(h)] = acc

    for h_rnd, ckpt_p in ours_round_ckpts:
        m_rnd, _ = load_model_from_ckpt(ckpt_p, device)
        key = f"Ours_H{h_rnd}"
        round_curves[key] = {}
        for h in horizons:
            items, truths = datasets_by_h[h]
            preds = predict_states_batched(
                m_rnd,
                [s0 for s0, _ in items],
                [p for _, p in items],
                num_steps=int(t_map.get(h, 16)),
                device=device,
                batch_size=256,
                temperature=0.0,
            )
            round_curves[key][str(h)] = sum(1 for p, t in zip(preds, truths) if p == t) / max(1, len(truths))

    ttc_steps = [int(t) for t in e_cfg["ttc_steps"]]
    cfg_ttc_h = [int(h) for h in e_cfg.get("ttc_horizons", [2, 4, 6, 8])]
    ttc_horizons = [h for h in cfg_ttc_h if h in datasets_by_h]
    if not ttc_horizons:
        ttc_horizons = [h for h in horizons if h >= 2][:4]
    ttc_results: dict[str, dict[str, float]] = {}
    ours_model = models["Ours"]
    for h in ttc_horizons:
        items, truths = datasets_by_h[h]
        ttc_results[str(h)] = {}
        for t_val in ttc_steps:
            preds = predict_states_batched(
                ours_model,
                [s0 for s0, _ in items],
                [p for _, p in items],
                num_steps=t_val,
                device=device,
                batch_size=256,
                temperature=0.0,
            )
            ttc_results[str(h)][str(t_val)] = sum(1 for p, t in zip(preds, truths) if p == t) / max(1, len(truths))

    return {
        "horizons": horizons,
        "models": horizon_curves,
        "ours_rounds": round_curves,
        "ttc_steps": ttc_steps,
        "ttc_scaling": ttc_results,
    }


def _flip_first_cond_stmt(prog: Program) -> Program | None:
    """Flips IFGT <-> IFLT while preserving operand order on the first CondStmt."""
    stmts = list(prog.stmts)
    for idx, st in enumerate(stmts):
        if isinstance(st, CondStmt):
            new_op = "IFLT" if st.op == "IFGT" else "IFGT"
            stmts[idx] = CondStmt(new_op, st.r1, st.r2, st.body)
            return Program(tuple(stmts))
    return None


def eval_k3_cf_sensitivity(
    models: dict[str, torch.nn.Module],
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Balanced counterfactual sensitivity: 50% effective flips + 50% dead-branch flips."""
    e_cfg = cfg["eval"]
    t_map = {int(k): int(v) for k, v in cfg["bootstrap"]["t_map"].items()}
    half_n = int(e_cfg["k3_num_pairs"]) // 2
    h_cf = int(e_cfg.get("k3_horizon", 4))

    effective_pairs: list[tuple[State, Program, Program, State, State]] = []
    dead_pairs: list[tuple[State, Program, Program, State, State]] = []

    seed_ctr = 0
    while (len(effective_pairs) < half_n or len(dead_pairs) < half_n) and seed_ctr < 20000:
        seed_ctr += 1
        batch = generate_batch(
            32, h_cf, h_cf, seed=seed * 9000 + seed_ctr, allow_while=(h_cf >= 4), split="ood_test" if h_cf >= 4 else "any"
        )
        for s0, prog in batch:
            flipped = _flip_first_cond_stmt(prog)
            if flipped is None:
                continue
            y_orig = exec_program(prog, s0)
            y_flip = exec_program(flipped, s0)
            if y_orig != y_flip and len(effective_pairs) < half_n:
                effective_pairs.append((s0, prog, flipped, y_orig, y_flip))
            elif y_orig == y_flip and len(dead_pairs) < half_n:
                dead_pairs.append((s0, prog, flipped, y_orig, y_flip))

    results: dict[str, dict[str, float]] = {}
    t_eval = int(t_map.get(h_cf, 6))

    for name, model in models.items():
        eff_orig_p = predict_states_batched(
            model, [x[0] for x in effective_pairs], [x[1] for x in effective_pairs], t_eval, device, 256, 0.0
        )
        eff_flip_p = predict_states_batched(
            model, [x[0] for x in effective_pairs], [x[2] for x in effective_pairs], t_eval, device, 256, 0.0
        )
        eff_both = sum(
            1 for po, pf, x in zip(eff_orig_p, eff_flip_p, effective_pairs) if po == x[3] and pf == x[4]
        )
        eff_changed = sum(1 for po, pf in zip(eff_orig_p, eff_flip_p) if po != pf)

        dead_orig_p = predict_states_batched(
            model, [x[0] for x in dead_pairs], [x[1] for x in dead_pairs], t_eval, device, 256, 0.0
        )
        dead_flip_p = predict_states_batched(
            model, [x[0] for x in dead_pairs], [x[2] for x in dead_pairs], t_eval, device, 256, 0.0
        )
        dead_both = sum(
            1 for po, pf, x in zip(dead_orig_p, dead_flip_p, dead_pairs) if po == x[3] and pf == x[4]
        )
        dead_false_flip = sum(1 for po, pf in zip(dead_orig_p, dead_flip_p) if po != pf)

        results[name] = {
            "n_effective": float(len(effective_pairs)),
            "n_dead": float(len(dead_pairs)),
            "effective_pair_acc": eff_both / max(1, len(effective_pairs)),
            "effective_flip_recall": eff_changed / max(1, len(effective_pairs)),
            "dead_pair_acc": dead_both / max(1, len(dead_pairs)),
            "dead_false_flip_rate": dead_false_flip / max(1, len(dead_pairs)),
        }
    return results


def eval_k4_kappa_and_purity(
    ours_summary: dict[str, Any],
    b1_summary: dict[str, Any],
    m0_ckpt: str | Path,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Offline audit of collision rate kappa, consensus purity, and H<=1 retention per bootstrap round."""
    e_cfg = cfg["eval"]
    b_cfg = cfg["bootstrap"]
    t_map = {int(k): int(v) for k, v in b_cfg["t_map"].items()}
    tau = float(b_cfg["b1_temperature"])
    infer_bs = int(b_cfg["infer_batch_size"])
    max_unroll = int(cfg["vm"]["max_while_unroll"])
    n_prob = int(e_cfg["k4_num_problems"])

    h1_items = generate_stage0_items(400, seed=seed * 1201 + 1, max_horizon=1)
    h1_truths = [exec_program(p, s0) for s0, p in h1_items]
    t_h1 = int(t_map.get(1, 3))

    def _eval_h1(model_obj: torch.nn.Module) -> float:
        preds = predict_states_batched(
            model_obj, [s0 for s0, _ in h1_items], [p for _, p in h1_items], t_h1, device, 256, 0.0
        )
        return sum(1 for p, t in zip(preds, h1_truths) if p == t) / max(1, len(h1_truths))

    ours_traj: list[dict[str, Any]] = []
    prev_ckpt: str | Path = m0_ckpt
    prev_h = int(cfg.get("stage0", {}).get("max_horizon", 1))
    for entry in ours_summary["rounds"]:
        h_target = entry.get("h_target")
        if h_target is None or entry.get("stalled"):
            continue
        model, _ = load_model_from_ckpt(prev_ckpt, device)
        items = generate_batch(
            n_prob,
            h_target,
            h_target,
            seed=seed * 1100 + h_target,
            allow_while=(h_target >= 4),
            split="ood_test" if h_target >= 4 else "any",
        )
        truths = [exec_program(p, s0) for s0, p in items]
        b_max_eval = int(entry.get("b_max_used", prev_h))
        pred_fn = make_chunk_predictor(
            model, num_steps=int(t_map.get(b_max_eval, t_map[prev_h])), device=device, batch_size=infer_bs
        )
        hsb_res = run_hsb_batch(
            items, pred_fn, b_max=b_max_eval, infer_batch_size=infer_bs, max_unroll=max_unroll, seed=seed + h_target
        )
        stats = _pairwise_collision_stats([r.path_states for r in hsb_res], truths)

        post_model, _ = load_model_from_ckpt(entry["checkpoint"], device)
        h1_ret = _eval_h1(post_model)
        ours_traj.append(
            {"round": entry["round"], "h_prev": prev_h, "h_target": h_target, "h1_retention": h1_ret, **stats}
        )
        prev_ckpt = entry["checkpoint"]
        prev_h = h_target

    b1_traj: list[dict[str, Any]] = []
    prev_b1_ckpt: str | Path = m0_ckpt
    for entry in b1_summary["rounds"]:
        h_target = entry.get("h_target")
        if h_target is None:
            continue
        model, _ = load_model_from_ckpt(prev_b1_ckpt, device)
        items = generate_batch(
            n_prob,
            h_target,
            h_target,
            seed=seed * 1100 + h_target,
            allow_while=(h_target >= 4),
            split="ood_test" if h_target >= 4 else "any",
        )
        truths = [exec_program(p, s0) for s0, p in items]
        samp_paths = predict_states_batched(
            model,
            [s0 for s0, _ in items],
            [p for _, p in items],
            num_steps=int(t_map[h_target]),
            device=device,
            batch_size=max(32, infer_bs // 4),
            temperature=tau,
            num_samples=4,
        )
        stats = _pairwise_collision_stats(samp_paths, truths)
        if "checkpoint" in entry:
            post_b1, _ = load_model_from_ckpt(entry["checkpoint"], device)
            h1_ret = _eval_h1(post_b1)
            prev_b1_ckpt = entry["checkpoint"]
        else:
            h1_ret = _eval_h1(model)
        b1_traj.append({"round": entry["round"], "h_target": h_target, "h1_retention": h1_ret, **stats})

    return {"ours_trajectory": ours_traj, "b1_trajectory": b1_traj}


def eval_k5_latent_probe(
    ours_model: torch.nn.Module,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """
    Linear probing of LoopTRM answer latents Y_t across recurrent steps t=1..T:
    decodes midpoint state s_{H/2}, proportional trace state, and final state s_H,
    and tracks step-to-step fixed-point contraction ||Y_t - Y_{t-1}||_2.
    """
    e_cfg = cfg["eval"]
    h_probe = int(e_cfg.get("k5_horizon", 4))
    t_steps = int(e_cfg.get("k5_steps", 8))
    n_total = int(e_cfg["k5_num_problems"])
    n_train = int(0.7 * n_total)
    items = generate_batch(
        n_total,
        h_probe,
        h_probe,
        seed=seed * 1300 + h_probe,
        allow_while=(h_probe >= 4),
        split="ood_test" if h_probe >= 4 else "any",
    )
    traces = [exec_program_trace(p, s0) for s0, p in items]
    mid_idx = max(1, h_probe // 2)
    mid_truths = torch.tensor([tr[mid_idx] for tr in traces], dtype=torch.long, device=device)
    final_truths = torch.tensor([tr[-1] for tr in traces], dtype=torch.long, device=device)

    ours_model.eval()
    seqs = [encode_input(s0, p) for s0, p in items]
    all_step_ys: list[list[torch.Tensor]] = [[] for _ in range(t_steps)]

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    with torch.inference_mode():
        for start in range(0, n_total, 256):
            end = min(n_total, start + 256)
            padded, masks = pad_batch(seqs[start:end])
            x = torch.tensor(padded, dtype=torch.long, device=device)
            m = torch.tensor(masks, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                _, ys = ours_model.run_latents(
                    x, m, num_steps=t_steps, truncated_bptt=False, return_all_y=True, use_checkpoint=False
                )
            for t_idx, y_t in enumerate(ys):
                all_step_ys[t_idx].append(y_t.float())

    ys_per_step = [torch.cat(chunks, dim=0) for chunks in all_step_ys]
    d_model = ys_per_step[0].shape[-1]

    def _fit_linear_probe(feat: torch.Tensor, target: torch.Tensor) -> float:
        x_tr, y_tr = feat[:n_train], target[:n_train]
        x_va, y_va = feat[n_train:], target[n_train:]
        torch.manual_seed(seed)
        probe = nn.Linear(d_model, MOD).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=3e-2, weight_decay=1e-3)
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            logits = probe(x_tr)
            loss = F.cross_entropy(logits.reshape(-1, MOD), y_tr.reshape(-1))
            loss.backward()
            opt.step()
        with torch.no_grad():
            preds = probe(x_va).argmax(dim=-1)
            return float((preds == y_va).all(dim=-1).float().mean().item())

    final_em_curve: list[float] = []
    mid_em_curve: list[float] = []
    inter_em_curve: list[float] = []
    delta_norms: list[float] = []

    for t_idx in range(t_steps):
        y_t = ys_per_step[t_idx]
        final_em_curve.append(_fit_linear_probe(y_t, final_truths))
        mid_em_curve.append(_fit_linear_probe(y_t, mid_truths))

        prog_step = min(h_probe, max(1, round((t_idx + 1) * h_probe / t_steps)))
        inter_truths = torch.tensor([tr[prog_step] for tr in traces], dtype=torch.long, device=device)
        inter_em_curve.append(_fit_linear_probe(y_t, inter_truths))

        if t_idx > 0:
            diff = (ys_per_step[t_idx] - ys_per_step[t_idx - 1]).norm(dim=-1).mean().item()
            delta_norms.append(float(diff))

    return {
        "horizon": h_probe,
        "num_steps": t_steps,
        "steps": list(range(1, t_steps + 1)),
        "midpoint_state_probe_em": mid_em_curve,
        "final_state_probe_em": final_em_curve,
        "intermediate_state_probe_em": inter_em_curve,
        "delta_steps": list(range(2, t_steps + 1)),
        "contraction_l2_norm": delta_norms,
    }


def export_latex_tables(
    agg_results: dict[str, Any],
    tables_dir: str | Path = "paper/tables",
    baseline_3k_path: str | Path | None = "results/baseline_3k/aggregated_eval_3k.json",
) -> None:
    """Exports three publication booktabs LaTeX tables and exact scalar macros."""
    tdir = Path(tables_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    # Table 1: Main Horizon Generalization
    k2 = agg_results["k2"]["models"]
    ref_model = "Ours" if "Ours" in k2 else next(iter(k2))
    raw_horizons = agg_results["k2"].get("horizons", sorted(k2[ref_model].keys(), key=int))
    avail_h = [str(h) for h in raw_horizons if str(h) in k2[ref_model]]
    show_h = [h for h in ("1", "2", "4", "6", "8", "12", "16") if h in avail_h]
    if not show_h:
        show_h = avail_h[:7]

    def _fmt_cell(val: dict[str, float], single_seed: bool) -> str:
        if single_seed:
            return f"{val['mean']*100:.1f}$^\\dagger$"
        return f"{val['mean']*100:.1f}$\\pm${val['std']*100:.1f}"

    def _fmt_macro(val: dict[str, float], single_seed: bool) -> str:
        if single_seed:
            return f"{val['mean']*100:.1f}\\%$^\\dagger$"
        return f"{val['mean']*100:.1f}\\% $\\pm$ {val['std']*100:.1f}\\%"

    col_spec = "l" + "c" * len(show_h)
    header_cols = " & ".join(f"$H{{=}}{h}$" for h in show_h)
    lines_main = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Method & {header_cols} \\\\",
        r"\midrule",
    ]
    for key, label in MODEL_DISPLAY_ORDER:
        if key not in k2:
            continue
        is_single = key in SINGLE_SEED_KEYS
        vals = [
            _fmt_cell(k2[key][h], is_single)
            if h in k2[key]
            else "--"
            for h in show_h
        ]
        lines_main.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines_main.extend([r"\bottomrule", r"\end{tabular}"])
    (tdir / "table_main_horizons.tex").write_text("\n".join(lines_main) + "\n", encoding="utf-8")

    # Table 2: Balanced Counterfactual Sensitivity
    k3 = agg_results["k3"]
    lines_cf = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Eff.\ Pair Acc (\%) $\uparrow$ & Eff.\ Flip Rec.\ (\%) $\uparrow$ & Dead Pair Acc (\%) $\uparrow$ & Dead False-Flip (\%) $\downarrow$ \\",
        r"\midrule",
    ]
    for key, label in MODEL_DISPLAY_ORDER:
        if key not in k3:
            continue
        m = k3[key]
        is_single = key in SINGLE_SEED_KEYS
        lines_cf.append(
            f"{label} & "
            f"{_fmt_cell(m['effective_pair_acc'], is_single)} & "
            f"{_fmt_cell(m['effective_flip_recall'], is_single)} & "
            f"{_fmt_cell(m['dead_pair_acc'], is_single)} & "
            f"{_fmt_cell(m['dead_false_flip_rate'], is_single)} \\\\"
        )
    lines_cf.extend([r"\bottomrule", r"\end{tabular}"])
    (tdir / "table_cf_sensitivity.tex").write_text("\n".join(lines_cf) + "\n", encoding="utf-8")

    # Table 3: Component Ablation & Sample-Complexity Scaling (3k vs 18k + component ablations)
    b3k = None
    if baseline_3k_path and Path(baseline_3k_path).exists():
        b3k = json.loads(Path(baseline_3k_path).read_text(encoding="utf-8"))

    ab_rows: list[tuple[str, str, str, str, str]] = []
    def _fmt(entry: dict[str, dict[str, float]] | None, h: str, single_seed: bool = False) -> str:
        if not entry or h not in entry:
            return "--"
        return _fmt_cell(entry[h], single_seed)

    if "Ours" in k2:
        ab_rows.append((r"\textbf{Loop-HSB (Full, 18k, 30\% Anchor, Mid-Sup)}", _fmt(k2["Ours"], "1"), _fmt(k2["Ours"], "2"), _fmt(k2["Ours"], "4"), _fmt(k2["Ours"], "8")))
    if "Ours_NoMid" in k2:
        ab_rows.append(("w/o Midpoint Supervision (18k, 30\\% Anchor)", _fmt(k2["Ours_NoMid"], "1"), _fmt(k2["Ours_NoMid"], "2"), _fmt(k2["Ours_NoMid"], "4"), _fmt(k2["Ours_NoMid"], "8")))
    if "Ours_LowAnchor" in k2:
        ab_rows.append(("w/o 30\\% Anchor Replay (18k, 10\\% Anchor)", _fmt(k2["Ours_LowAnchor"], "1", True), _fmt(k2["Ours_LowAnchor"], "2", True), _fmt(k2["Ours_LowAnchor"], "4", True), _fmt(k2["Ours_LowAnchor"], "8", True)))
    if "B1" in k2:
        ab_rows.append(("w/o Heterogeneous Views (B1 MajVote, 18k)", _fmt(k2["B1"], "1"), _fmt(k2["B1"], "2"), _fmt(k2["B1"], "4"), _fmt(k2["B1"], "8")))
    if b3k and "Ours" in b3k.get("k2", {}).get("models", {}):
        m3 = b3k["k2"]["models"]["Ours"]
        ab_rows.append(("Sample-Budget Control (3k/round, 10\\% Anchor)", _fmt(m3, "1"), _fmt(m3, "2"), _fmt(m3, "4"), _fmt(m3, "8")))

    lines_ab = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & $H{=}1$ (\%) & $H{=}2$ (\%) & $H{=}4$ (\%) & $H{=}8$ (\%) \\",
        r"\midrule",
    ]
    for row in ab_rows:
        lines_ab.append(" & ".join(row) + r" \\")
    lines_ab.extend([r"\bottomrule", r"\end{tabular}"])
    (tdir / "table_ablation.tex").write_text("\n".join(lines_ab) + "\n", encoding="utf-8")

    # Auto-generated scalar macros (zero manual transcription)
    macros: list[str] = ["% Auto-generated by src/eval/eval_suite.py"]
    h_words = {
        "1": "One",
        "2": "Two",
        "4": "Four",
        "6": "Six",
        "8": "Eight",
        "12": "Twelve",
        "16": "Sixteen",
        "24": "TwentyFour",
        "32": "ThirtyTwo",
        "48": "FortyEight",
    }
    prefix_map = [
        ("B0", "BZero"),
        ("B1", "BOne"),
        ("B2", "BTwo"),
        ("B2_Mid", "BTwoMid"),
        ("Ours_NoMid", "OursNoMid"),
        ("Ours_LowAnchor", "OursLowAnchor"),
        ("Ours", "Ours"),
        ("Upper", "Upper"),
    ]
    for m_key, m_prefix in prefix_map:
        is_single = m_key in SINGLE_SEED_KEYS
        for h_str, h_word in h_words.items():
            if m_key in k2 and h_str in k2[m_key]:
                val = k2[m_key][h_str]
                macros.append(
                    f"\\newcommand{{\\{m_prefix}H{h_word}}}{{{_fmt_macro(val, is_single)}}}"
                )
            else:
                macros.append(f"\\newcommand{{\\{m_prefix}H{h_word}}}{{--}}")

    if b3k and "Ours" in b3k.get("k2", {}).get("models", {}):
        m3 = b3k["k2"]["models"]["Ours"]
        for h_str, h_word in [("1", "One"), ("2", "Two"), ("4", "Four")]:
            if h_str in m3:
                v = m3[h_str]
                macros.append(f"\\newcommand{{\\OldThreeKOursH{h_word}}}{{{v['mean']*100:.1f}\\% $\\pm$ {v['std']*100:.1f}\\%}}")
            else:
                macros.append(f"\\newcommand{{\\OldThreeKOursH{h_word}}}{{--}}")
    else:
        for h_word in ("One", "Two", "Four"):
            macros.append(f"\\newcommand{{\\OldThreeKOursH{h_word}}}{{--}}")

    ogr = agg_results.get("oracle_gap_recovery", {})
    for h_str, h_word in [("2", "Two"), ("4", "Four"), ("6", "Six"), ("8", "Eight"), ("12", "Twelve"), ("16", "Sixteen")]:
        if h_str in ogr:
            macros.append(f"\\newcommand{{\\OGRH{h_word}}}{{{ogr[h_str]['mean']*100:.1f}\\%}}")
        else:
            macros.append(f"\\newcommand{{\\OGRH{h_word}}}{{N/A}}")

    if "Ours" in k3 and "B1" in k3:
        macros.append(f"\\newcommand{{\\OursEffPair}}{{{k3['Ours']['effective_pair_acc']['mean']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\BOneEffPair}}{{{k3['B1']['effective_pair_acc']['mean']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\OursDeadFalseFlip}}{{{k3['Ours']['dead_false_flip_rate']['mean']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\BTwoEffPair}}{{{k3['B2']['effective_pair_acc']['mean']*100:.1f}\\%}}" if "B2" in k3 else r"\newcommand{\BTwoEffPair}{--}")
    else:
        macros.extend([
            r"\newcommand{\OursEffPair}{--}",
            r"\newcommand{\BOneEffPair}{--}",
            r"\newcommand{\OursDeadFalseFlip}{--}",
            r"\newcommand{\BTwoEffPair}{--}",
        ])

    k4_ours = agg_results.get("k4", {}).get("ours_trajectory", [])
    k4_b1 = agg_results.get("k4", {}).get("b1_trajectory", [])
    if k4_ours:
        macros.append(f"\\newcommand{{\\OursMeanPurity}}{{{np.mean([x['purity']['mean'] for x in k4_ours])*100:.1f}\\%}}")
        k_key = "kappa_uncond" if "kappa_uncond" in k4_ours[0] else "kappa_cond"
        macros.append(f"\\newcommand{{\\OursMeanKappa}}{{{np.mean([x[k_key]['mean'] for x in k4_ours]):.4f}}}")
    else:
        macros.extend([r"\newcommand{\OursMeanPurity}{--}", r"\newcommand{\OursMeanKappa}{--}"])
    if k4_b1:
        macros.append(f"\\newcommand{{\\BOneMeanPurity}}{{{np.mean([x['purity']['mean'] for x in k4_b1])*100:.1f}\\%}}")
        k_key = "kappa_uncond" if "kappa_uncond" in k4_b1[0] else "kappa_cond"
        macros.append(f"\\newcommand{{\\BOneMeanKappa}}{{{np.mean([x[k_key]['mean'] for x in k4_b1]):.4f}}}")
    else:
        macros.extend([r"\newcommand{\BOneMeanPurity}{--}", r"\newcommand{\BOneMeanKappa}{--}"])

    # Pilot macros from primary seed
    pilot_candidates = [Path("results/v2_18k/seed_42/pilot_audit.json"), Path("results/seed_42/pilot_audit.json"), Path("results/baseline_3k/pilot_3k.json")]
    pilot_file = next((p for p in pilot_candidates if p.exists()), None)
    if pilot_file is not None:
        pilot = json.loads(pilot_file.read_text(encoding="utf-8"))
        b1_purs = [v["b1_samp"]["purity"] for v in pilot["per_horizon"].values()]
        macros.append(f"\\newcommand{{\\PilotDirectAcc}}{{{pilot['mean_direct_acc']*100:.2f}\\%}}")
        macros.append(f"\\newcommand{{\\PilotHSBAcc}}{{{pilot['mean_hsb_acc']*100:.2f}\\%}}")
        macros.append(f"\\newcommand{{\\PilotHSBPurity}}{{{pilot['mean_hsb_purity']*100:.2f}\\%}}")
        macros.append(f"\\newcommand{{\\PilotBOnePurity}}{{{float(np.mean(b1_purs))*100:.2f}\\%}}")
        macros.append(f"\\newcommand{{\\PilotKappaUncondDec}}{{{pilot['mean_kappa_uncond_dec']:.5f}}}")
        macros.append(f"\\newcommand{{\\PilotKappaUncondSamp}}{{{pilot['mean_kappa_uncond_samp']:.4f}}}")
    else:
        macros.extend([
            r"\newcommand{\PilotDirectAcc}{--}",
            r"\newcommand{\PilotHSBAcc}{--}",
            r"\newcommand{\PilotHSBPurity}{--}",
            r"\newcommand{\PilotBOnePurity}{--}",
            r"\newcommand{\PilotKappaUncondDec}{--}",
            r"\newcommand{\PilotKappaUncondSamp}{--}",
        ])

    ttc = agg_results.get("k2", {}).get("ttc_scaling", {})
    ttc_h_key = "4" if "4" in ttc else ("2" if "2" in ttc else (next(iter(ttc)) if ttc else ""))
    if ttc_h_key:
        t_keys = sorted(ttc[ttc_h_key].keys(), key=int)
        t_lo_k, t_hi_k = t_keys[0], t_keys[-1]
        macros.append(f"\\newcommand{{\\TTCMainHorizon}}{{{ttc_h_key}}}")
        macros.append(f"\\newcommand{{\\TTCMainTLo}}{{{t_lo_k}}}")
        macros.append(f"\\newcommand{{\\TTCMainTHi}}{{{t_hi_k}}}")
        macros.append(f"\\newcommand{{\\TTCMainAccLo}}{{{ttc[ttc_h_key][t_lo_k]['mean']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\TTCMainAccHi}}{{{ttc[ttc_h_key][t_hi_k]['mean']*100:.1f}\\%}}")
    else:
        macros.extend([
            r"\newcommand{\TTCMainHorizon}{4}",
            r"\newcommand{\TTCMainTLo}{2}",
            r"\newcommand{\TTCMainTHi}{24}",
            r"\newcommand{\TTCMainAccLo}{--}",
            r"\newcommand{\TTCMainAccHi}{--}",
        ])

    if "2" in ttc and ttc["2"]:
        peak_h2 = max(v["mean"] for v in ttc["2"].values())
        macros.append(f"\\newcommand{{\\TTCHTwoPeak}}{{{peak_h2*100:.1f}\\%}}")
    else:
        macros.append(r"\newcommand{\TTCHTwoPeak}{--}")

    k1 = agg_results.get("k1", {})
    for h_str, h_word in [("2", "Two"), ("4", "Four")]:
        for m_key, m_prefix in [
            ("B0", "BZero"),
            ("B1", "BOne"),
            ("B2", "BTwo"),
            ("B2_Mid", "BTwoMid"),
            ("Ours_NoMid", "OursNoMid"),
            ("Ours", "Ours"),
            ("Upper", "Upper"),
        ]:
            val = k1.get(h_str, {}).get(m_key, {}).get("64")
            if val is not None:
                if m_key in SINGLE_SEED_KEYS:
                    macros.append(f"\\newcommand{{\\PassSixtyFour{m_prefix}H{h_word}}}{{{val['mean']*100:.1f}\\%$^\\dagger$}}")
                else:
                    macros.append(f"\\newcommand{{\\PassSixtyFour{m_prefix}H{h_word}}}{{{val['mean']*100:.1f}\\%}}")
            else:
                macros.append(f"\\newcommand{{\\PassSixtyFour{m_prefix}H{h_word}}}{{--}}")

    k5 = agg_results.get("k5", {})
    if k5 and k5.get("contraction_l2_norm"):
        macros.append(f"\\newcommand{{\\ProbeHorizon}}{{{k5.get('horizon', 4)}}}")
        macros.append(f"\\newcommand{{\\ProbeNormStart}}{{{k5['contraction_l2_norm'][0]['mean']:.2f}}}")
        macros.append(f"\\newcommand{{\\ProbeNormEnd}}{{{k5['contraction_l2_norm'][-1]['mean']:.2f}}}")
        if k5.get("midpoint_state_probe_em"):
            macros.append(f"\\newcommand{{\\ProbeMidMin}}{{{min(x['mean'] for x in k5['midpoint_state_probe_em'])*100:.1f}\\%}}")
            macros.append(f"\\newcommand{{\\ProbeMidPeak}}{{{max(x['mean'] for x in k5['midpoint_state_probe_em'])*100:.1f}\\%}}")
        else:
            macros.extend([r"\newcommand{\ProbeMidMin}{--}", r"\newcommand{\ProbeMidPeak}{--}"])
        if k5.get("final_state_probe_em"):
            macros.append(f"\\newcommand{{\\ProbeFinalMin}}{{{min(x['mean'] for x in k5['final_state_probe_em'])*100:.1f}\\%}}")
            macros.append(f"\\newcommand{{\\ProbeFinalPeak}}{{{max(x['mean'] for x in k5['final_state_probe_em'])*100:.1f}\\%}}")
        else:
            macros.extend([r"\newcommand{\ProbeFinalMin}{--}", r"\newcommand{\ProbeFinalPeak}{--}"])
    else:
        macros.extend([
            r"\newcommand{\ProbeHorizon}{4}",
            r"\newcommand{\ProbeNormStart}{--}",
            r"\newcommand{\ProbeNormEnd}{--}",
            r"\newcommand{\ProbeMidMin}{--}",
            r"\newcommand{\ProbeMidPeak}{--}",
            r"\newcommand{\ProbeFinalMin}{--}",
            r"\newcommand{\ProbeFinalPeak}{--}",
        ])

    seeds_list = agg_results.get("seeds", [42])
    macros.append(f"\\newcommand{{\\NumSeeds}}{{{len(seeds_list)}}}")
    macros.append(f"\\newcommand{{\\SeedList}}{{{', '.join(str(s) for s in seeds_list)}}}")
    macros.append(f"\\newcommand{{\\CFHorizon}}{{{agg_results.get('k3_horizon', 4)}}}")
    params_m = agg_results.get("model_params_m", 4.09)
    macros.append(f"\\newcommand{{\\ModelParamsM}}{{{params_m:.2f}M}}")
    (tdir / "metrics_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def run_seed_full_eval(
    cfg: dict[str, Any],
    seed: int,
    ckpt_map: dict[str, str | Path],
    ours_summary: dict[str, Any],
    b1_summary: dict[str, Any],
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs the complete evaluation suite for one random seed and saves JSON results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {name: load_model_from_ckpt(path, device)[0] for name, path in ckpt_map.items()}

    ours_round_ckpts = [
        (int(r["h_target"]), r["checkpoint"])
        for r in ours_summary["rounds"]
        if "checkpoint" in r and r.get("h_target") is not None
    ]

    k1 = eval_k1_pass_at_k(models, cfg, seed, device)
    k2 = eval_k2_horizon_and_ttc(models, ours_round_ckpts, cfg, seed, device)
    k3 = eval_k3_cf_sensitivity(models, cfg, seed, device)
    k4 = eval_k4_kappa_and_purity(ours_summary, b1_summary, ckpt_map["B0"], cfg, seed, device)
    k5 = eval_k5_latent_probe(models["Ours"], cfg, seed, device)

    ogr: dict[str, float] = {}
    if "Upper" in k2["models"]:
        for h_str in ("2", "4", "6", "8", "12", "16"):
            if h_str in k2["models"]["Ours"] and h_str in k2["models"]["Upper"]:
                b0 = k2["models"]["B0"][h_str]
                ours = k2["models"]["Ours"][h_str]
                up = k2["models"]["Upper"][h_str]
                if up > b0 + 1e-3:
                    ogr[h_str] = (ours - b0) / (up - b0)

    ours_params_m = count_parameters(models["Ours"]) / 1e6
    report = {
        "seed": seed,
        "model_params_m": ours_params_m,
        "max_train_horizon": int(ours_summary.get("h_final", 16)),
        "k3_horizon": int(cfg["eval"].get("k3_horizon", 4)),
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "k4": k4,
        "k5": k5,
        "oracle_gap_recovery": ogr,
    }
    save_file = Path(out_path) if out_path else Path(f"results/seed_{seed}/eval_suite.json")
    save_file.parent.mkdir(parents=True, exist_ok=True)
    save_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Eval:seed{seed}] Saved evaluation report -> {save_file}", flush=True)
    return report


def aggregate_multi_seed_reports(
    reports: list[dict[str, Any]],
    out_path: str | Path = "results/aggregated_eval.json",
) -> dict[str, Any]:
    """Aggregates mean +- std across seeds (gracefully handling seed-42-only ablations or Upper)."""

    def _ms(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}

    all_models: list[str] = []
    for r in reports:
        for m_name in r["k2"]["models"]:
            if m_name not in all_models:
                all_models.append(m_name)

    k1_agg: dict[str, Any] = {}
    for h_str in reports[0]["k1"]:
        k1_agg[h_str] = {}
        for m_name in all_models:
            avail = [r for r in reports if m_name in r["k1"][h_str]]
            if not avail:
                continue
            k1_agg[h_str][m_name] = {
                k_str: _ms([r["k1"][h_str][m_name][k_str] for r in avail])
                for k_str in avail[0]["k1"][h_str][m_name]
            }

    k2_models: dict[str, Any] = {}
    for m_name in all_models:
        avail = [r for r in reports if m_name in r["k2"]["models"]]
        if not avail:
            continue
        k2_models[m_name] = {
            h_str: _ms([r["k2"]["models"][m_name][h_str] for r in avail])
            for h_str in avail[0]["k2"]["models"][m_name]
        }

    ttc_agg: dict[str, Any] = {}
    for h_str in reports[0]["k2"]["ttc_scaling"]:
        ttc_agg[h_str] = {
            t_str: _ms([r["k2"]["ttc_scaling"][h_str][t_str] for r in reports])
            for t_str in reports[0]["k2"]["ttc_scaling"][h_str]
        }

    k3_agg: dict[str, Any] = {}
    for m_name in all_models:
        avail = [r for r in reports if m_name in r["k3"]]
        if not avail:
            continue
        k3_agg[m_name] = {
            metric: _ms([r["k3"][m_name][metric] for r in avail])
            for metric in avail[0]["k3"][m_name]
        }

    def _agg_traj(key: str) -> list[dict[str, Any]]:
        by_h: dict[int, list[dict[str, Any]]] = {}
        for r in reports:
            for item in r["k4"][key]:
                by_h.setdefault(int(item["h_target"]), []).append(item)
        out_list = []
        for h in sorted(by_h):
            rows = by_h[h]
            entry = {
                "h_target": h,
                "kappa_cond": _ms([x["kappa_cond"] for x in rows]),
                "kappa_uncond": _ms([x["kappa_uncond"] for x in rows]),
                "purity": _ms([x["purity"] for x in rows]),
                "accept_rate": _ms([x["accept_rate"] for x in rows]),
            }
            if all("h1_retention" in x for x in rows):
                entry["h1_retention"] = _ms([x["h1_retention"] for x in rows])
            out_list.append(entry)
        return out_list

    steps = reports[0]["k5"]["steps"]
    k5_agg: dict[str, Any] = {
        "horizon": reports[0]["k5"]["horizon"],
        "steps": steps,
        "final_state_probe_em": [_ms([r["k5"]["final_state_probe_em"][i] for r in reports]) for i in range(len(steps))],
        "intermediate_state_probe_em": [
            _ms([r["k5"]["intermediate_state_probe_em"][i] for r in reports]) for i in range(len(steps))
        ],
        "delta_steps": reports[0]["k5"]["delta_steps"],
        "contraction_l2_norm": [
            _ms([r["k5"]["contraction_l2_norm"][i] for r in reports])
            for i in range(len(reports[0]["k5"]["delta_steps"]))
        ],
    }
    if all("midpoint_state_probe_em" in r["k5"] for r in reports):
        k5_agg["midpoint_state_probe_em"] = [
            _ms([r["k5"]["midpoint_state_probe_em"][i] for r in reports]) for i in range(len(steps))
        ]

    ogr_reports = [r for r in reports if r.get("oracle_gap_recovery")]
    ogr_agg: dict[str, Any] = {}
    if ogr_reports:
        all_ogr_h = sorted({h for r in ogr_reports for h in r["oracle_gap_recovery"]}, key=int)
        for h_str in all_ogr_h:
            vals = [r["oracle_gap_recovery"][h_str] for r in ogr_reports if h_str in r["oracle_gap_recovery"]]
            if vals:
                ogr_agg[h_str] = _ms(vals)

    agg = {
        "seeds": [r["seed"] for r in reports],
        "model_params_m": float(reports[0].get("model_params_m", 4.09)),
        "max_train_horizon": int(max(r.get("max_train_horizon", 16) for r in reports)),
        "k3_horizon": int(reports[0].get("k3_horizon", 4)),
        "k1": k1_agg,
        "k2": {
            "horizons": reports[0]["k2"]["horizons"],
            "models": k2_models,
            "ttc_steps": reports[0]["k2"]["ttc_steps"],
            "ttc_scaling": ttc_agg,
        },
        "k3": k3_agg,
        "k4": {
            "ours_trajectory": _agg_traj("ours_trajectory"),
            "b1_trajectory": _agg_traj("b1_trajectory"),
        },
        "k5": k5_agg,
        "oracle_gap_recovery": ogr_agg,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    export_latex_tables(agg)
    return agg
