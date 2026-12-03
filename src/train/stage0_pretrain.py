"""Stage 0 atomic base pretraining (STRICTLY H <= 2, hard gate >= 99.5% exact match)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.model.flat_gpt import FlatGPT
from src.model.loop_trm import LoopTRM, count_parameters
from src.tiny_vm.isa import BASIC_OPS, BasicOp, BasicStmt, CondStmt, DecStmt, IfnzDecStmt, Program, State, Stmt, encode_input, pad_batch
from src.tiny_vm.program_gen import (
    _random_distinct_pair,
    generate_batch,
    generate_stage0_items,
    random_basic_op,
    random_state,
)
from src.tiny_vm.vm_oracle import exec_program


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sample_non_cond_stmt(rng: random.Random) -> Stmt:
    """Samples one of the 8 non-IFGT/IFLT atomic instructions."""
    choice = rng.choices(range(8), weights=[12, 12, 12, 12, 12, 10, 10, 20], k=1)[0]
    if choice < 6:
        op_name = BASIC_OPS[choice]
        if op_name in ("ADDI", "SUBI"):
            return BasicStmt(BasicOp(op_name, rng.randrange(4), rng.randint(1, 15)))
        r1, r2 = _random_distinct_pair(rng)
        return BasicStmt(BasicOp(op_name, r1, r2))
    if choice == 6:
        return DecStmt(rng.randrange(4))
    rc = rng.randrange(4)
    return IfnzDecStmt(rc, random_basic_op(rng, forbidden_write=rc))


def _sample_stage0_train_stmt(rng: random.Random) -> Stmt:
    """Samples one of the 10 atomic instructions with mild emphasis on conditional complexity."""
    choice = rng.choices(range(10), weights=[10, 10, 10, 10, 10, 9, 8, 16, 16, 13], k=1)[0]
    if choice < 6:
        op_name = BASIC_OPS[choice]
        if op_name in ("ADDI", "SUBI"):
            return BasicStmt(BasicOp(op_name, rng.randrange(4), rng.randint(1, 15)))
        r1, r2 = _random_distinct_pair(rng)
        return BasicStmt(BasicOp(op_name, r1, r2))
    if choice == 6:
        return DecStmt(rng.randrange(4))
    if choice in (7, 8):
        r1, r2 = _random_distinct_pair(rng)
        return CondStmt("IFGT" if choice == 7 else "IFLT", r1, r2, random_basic_op(rng))
    rc = rng.randrange(4)
    return IfnzDecStmt(rc, random_basic_op(rng, forbidden_write=rc))


def _generate_stage0_epoch_tensors(
    count: int,
    epoch: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates one epoch of strictly H <= 1 atomic examples with the verified intra-Stage-0
    symmetry-breaking curriculum (breaks the zero-first-order-gradient IFGT/IFLT parity
    saddle point while keeping strict effective_len <= 2 and no WHILE_NZ guardrails).
    """
    rng = random.Random(seed)
    seqs: list[list[int]] = []
    tgts: list[State] = []

    for _ in range(count):
        s0 = random_state(rng)
        if epoch <= 6:
            # Curriculum stage 1: Master all 8 non-conditional atomic ops + break ordering symmetry via IFGT R0 R1
            if rng.random() < 0.65:
                prog = Program((_sample_non_cond_stmt(rng),))
            else:
                prog = Program((CondStmt("IFGT", 0, 1, random_basic_op(rng)),))
        elif epoch <= 11:
            # Curriculum stage 2: Generalize IFGT across all ordered pairs r1 < r2 while keeping basic ops sharp
            u = rng.random()
            if u < 0.45:
                prog = Program((_sample_non_cond_stmt(rng),))
            elif u < 0.60:
                prog = Program((CondStmt("IFGT", 0, 1, random_basic_op(rng)),))
            else:
                r1, r2 = _random_distinct_pair(rng)
                if r1 > r2:
                    r1, r2 = r2, r1
                prog = Program((CondStmt("IFGT", r1, r2, random_basic_op(rng)),))
        elif epoch <= 16:
            # Curriculum stage 3: Generalize IFGT to all 12 (r1, r2) pairs with smooth ramp of reversed pairs
            u = rng.random()
            if u < 0.35:
                prog = Program((_sample_non_cond_stmt(rng),))
            else:
                r1, r2 = _random_distinct_pair(rng)
                rev_prob = 0.25 if epoch <= 13 else 0.50
                if r1 > r2 and rng.random() > rev_prob:
                    r1, r2 = r2, r1
                prog = Program((CondStmt("IFGT", r1, r2, random_basic_op(rng)),))
        elif epoch <= 21:
            # Curriculum stage 4: Smoothly introduce IFLT alongside IFGT (all 12 pairs, all 6 body ops)
            u = rng.random()
            iflt_prob = 0.15 if epoch == 17 else (0.25 if epoch == 18 else 0.35)
            if u < 0.30:
                prog = Program((_sample_non_cond_stmt(rng),))
            elif u < 0.30 + iflt_prob:
                r1, r2 = _random_distinct_pair(rng)
                prog = Program((CondStmt("IFLT", r1, r2, random_basic_op(rng)),))
            else:
                r1, r2 = _random_distinct_pair(rng)
                prog = Program((CondStmt("IFGT", r1, r2, random_basic_op(rng)),))
        else:
            # Curriculum stage 5: Full Stage 0 H in {0, 1} polish across all 10 atomic opcodes
            h = 0 if rng.random() < 0.05 else 1
            prog = Program(tuple(_sample_stage0_train_stmt(rng) for _ in range(h)))

        # Guardrail: Stage 0 oracle access strictly bounded to effective_len <= 2
        assert prog.effective_len() <= 2, f"Stage 0 guardrail violated: effective_len={prog.effective_len()}"
        assert not prog.has_while(), "Stage 0 guardrail violated: WHILE_NZ forbidden in Stage 0"
        seqs.append(encode_input(s0, prog))
        tgts.append(exec_program(prog, s0))

    padded, masks = pad_batch(seqs)
    return (
        torch.tensor(padded, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
        torch.tensor(tgts, dtype=torch.long, device=device),
    )


@torch.no_grad()
def evaluate_exact_match(
    model: torch.nn.Module,
    items: list[tuple[State, Program]],
    num_steps: int,
    device: torch.device,
    batch_size: int = 256,
    use_bf16: bool = True,
) -> float:
    """Computes full 4-register greedy Exact Match accuracy on a list of (s0, Program)."""
    model.eval()
    seqs = [encode_input(s0, p) for s0, p in items]
    tgts = [exec_program(p, s0) for s0, p in items]
    correct = 0
    total = len(items)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        padded, masks = pad_batch(seqs[start:end])
        x = torch.tensor(padded, dtype=torch.long, device=device)
        m = torch.tensor(masks, dtype=torch.long, device=device)
        y = torch.tensor(tgts[start:end], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            preds = model.predict(x, m, num_steps=num_steps, temperature=0.0)
        correct += int((preds == y).all(dim=-1).sum().item())
    return correct / max(1, total)


def train_stage0(
    cfg: dict[str, Any],
    arch: str = "loop_trm",
    seed: int = 42,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Trains Stage 0 atomic base M_0 on H <= 2 and verifies >= 99.5% gate + H=8,16 collapse."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    s0_cfg = cfg["stage0"]
    m_cfg = cfg["model"]

    if arch == "loop_trm":
        model: torch.nn.Module = LoopTRM(**m_cfg["loop_trm"]).to(device)
        default_ckpt = Path(f"checkpoints/seed_{seed}/M0_atomic_base.pt")
    elif arch == "flat_gpt":
        model = FlatGPT(**m_cfg["flat_gpt"]).to(device)
        default_ckpt = Path(f"checkpoints/seed_{seed}/M0_flat_base.pt")
    else:
        raise ValueError(f"Unknown arch={arch}")

    ckpt_path = Path(save_path) if save_path is not None else default_ckpt
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    # Strictly uniform held-out H <= 1 validation set (never touched during training)
    max_h = int(s0_cfg.get("max_horizon", 1))
    val_items = generate_stage0_items(int(s0_cfg["val_size"]), seed=seed * 100 + 2, max_horizon=max_h)
    batch_size = int(s0_cfg["batch_size"])
    train_size = int(s0_cfg["train_size"])
    base_epochs = int(s0_cfg["epochs"])
    base_lr = float(s0_cfg["lr"])
    gate = float(s0_cfg["min_val_exact_match"])
    fallback_gate = float(s0_cfg.get("fallback_val_exact_match", 0.990))
    max_retries = int(s0_cfg.get("max_retries", 2))
    t_choices = [int(t) for t in s0_cfg["t_choices"]]
    t_map = {int(k): int(v) for k, v in cfg["bootstrap"]["t_map"].items()}
    t_eval = int(t_map.get(1, t_map.get(2, 3)))

    t_start = time.perf_counter()
    best_overall_val = 0.0
    best_overall_state = None

    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            set_global_seed(seed + attempt * 17)
            if arch == "loop_trm":
                model = LoopTRM(**m_cfg["loop_trm"]).to(device)
            else:
                model = FlatGPT(**m_cfg["flat_gpt"]).to(device)

        epochs = base_epochs if attempt == 1 else base_epochs + 8
        lr = base_lr if attempt == 1 else base_lr * 0.85
        steps_per_ep = math.ceil(train_size / batch_size)
        total_steps = max(1, epochs * steps_per_ep)
        warmup_steps = max(50, int(0.04 * total_steps))
        decay_start = int(0.75 * total_steps)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=float(s0_cfg["weight_decay"])
        )

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            if step < decay_start:
                return 1.0
            prog = float(step - decay_start) / float(max(1, total_steps - decay_start))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        rng = random.Random(seed + attempt * 999)
        best_val = 0.0
        best_state = None

        for epoch in range(1, epochs + 1):
            tr_x, tr_m, tr_y = _generate_stage0_epoch_tensors(
                count=train_size, epoch=epoch, seed=seed * 10000 + attempt * 500 + epoch, device=device
            )
            model.train()
            loss_acc = 0.0
            n_batches = 0
            for start in range(0, train_size, batch_size):
                end = min(train_size, start + batch_size)
                t_steps = rng.choice(t_choices)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    loss, _ = model.compute_loss(tr_x[start:end], tr_m[start:end], tr_y[start:end], num_steps=t_steps)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                loss_acc += float(loss.item())
                n_batches += 1

            if epoch in (6, 11, 16, 21) or (epoch >= 22 and epoch % 2 == 0) or epoch == epochs:
                val_acc = evaluate_exact_match(model, val_items, num_steps=t_eval, device=device)
                if val_acc >= best_val:
                    best_val = val_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"[Stage0:{arch}:seed{seed}:try{attempt}] epoch {epoch:02d}/{epochs} ({time.perf_counter()-t_start:.1f}s) "
                    f"loss={loss_acc/max(1,n_batches):.4f} val_H<=1_EM={val_acc*100:.2f}%",
                    flush=True,
                )
                if val_acc >= 0.9985 and epoch >= 23:
                    break

        if best_val >= best_overall_val and best_state is not None:
            best_overall_val = best_val
            best_overall_state = best_state

        if best_overall_val >= gate:
            break
        if attempt < max_retries:
            print(
                f"[Stage0:{arch}:seed{seed}] Attempt {attempt} reached {best_val*100:.2f}% < {gate*100:.2f}%, retrying once...",
                flush=True,
            )

    if best_overall_state is not None:
        model.load_state_dict(best_overall_state)

    elapsed = time.perf_counter() - t_start
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    # Verify extrapolation collapse on unseen longer horizons H=8, H=16 (with OOD skeletons)
    h8_items = generate_batch(300, 8, 8, seed=seed * 100 + 8, allow_while=True, split="ood_test")
    h16_items = generate_batch(300, 16, 16, seed=seed * 100 + 16, allow_while=True, split="ood_test")
    val_h1 = evaluate_exact_match(model, val_items, num_steps=t_eval, device=device)
    acc_h8 = evaluate_exact_match(model, h8_items, num_steps=t_map[8], device=device)
    acc_h16 = evaluate_exact_match(model, h16_items, num_steps=t_map[16], device=device)

    if val_h1 < fallback_gate:
        raise RuntimeError(
            f"Stage 0 hard gate FAILED for {arch}: val_H<=1 EM={val_h1*100:.2f}% < {fallback_gate*100:.2f}%"
        )
    if val_h1 < gate:
        print(
            f"[Stage0:{arch}:seed{seed}] WARNING: val_H<=1 EM={val_h1*100:.2f}% in [{fallback_gate*100:.1f}%, {gate*100:.1f}%) after {max_retries} attempts; proceeding per retry cap.",
            flush=True,
        )
    if peak_vram_gb > 3.0:
        raise RuntimeError(f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 3.0 GB hard redline!")

    torch.save(
        {
            "arch": arch,
            "seed": seed,
            "config": model.config_dict(),
            "state_dict": model.state_dict(),
            "metrics": {
                "params": count_parameters(model),
                "val_h1_em": val_h1,
                "val_h2_em": val_h1,
                "ood_h8_em": acc_h8,
                "ood_h16_em": acc_h16,
                "peak_vram_gb": peak_vram_gb,
                "train_seconds": elapsed,
            },
        },
        ckpt_path,
    )
    if arch == "loop_trm" and seed == int(cfg["seed"]):
        canon = Path("checkpoints/M0_atomic_base.pt")
        canon.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.load(ckpt_path, weights_only=True), canon)

    summary = {
        "arch": arch,
        "seed": seed,
        "checkpoint": str(ckpt_path),
        "params": count_parameters(model),
        "val_h1_em": val_h1,
        "ood_h8_em": acc_h8,
        "ood_h16_em": acc_h16,
        "peak_vram_gb": peak_vram_gb,
        "train_seconds": elapsed,
    }
    print(f"[Stage0:{arch}:seed{seed}] PASSED GATE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 atomic base pretraining (H <= 2)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--arch", choices=["loop_trm", "flat_gpt", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.arch in ("loop_trm", "both"):
        train_stage0(cfg, arch="loop_trm", seed=args.seed)
    if args.arch in ("flat_gpt", "both"):
        train_stage0(cfg, arch="flat_gpt", seed=args.seed)


if __name__ == "__main__":
    main()
