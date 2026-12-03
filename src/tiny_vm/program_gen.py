"""Unlabeled Tiny-VM program generator with strict CFG skeleton hash zero-overlap splitting."""

from __future__ import annotations

import hashlib
import random
from typing import Literal

from src.tiny_vm.isa import (
    BASIC_OPS,
    MOD,
    NUM_REGS,
    BasicOp,
    BasicStmt,
    CondStmt,
    DecStmt,
    IfnzDecStmt,
    Program,
    State,
    Stmt,
    WhileNzStmt,
)


LADDER = [2, 4, 6, 8, 12, 16, 24, 32]
SplitKind = Literal["any", "train", "ood_test"]


def random_state(rng: random.Random) -> State:
    """Uniformly samples s0 = (v0, v1, v2, v3) from {0..15}^4."""
    return (
        rng.randrange(MOD),
        rng.randrange(MOD),
        rng.randrange(MOD),
        rng.randrange(MOD),
    )


def _random_distinct_pair(rng: random.Random) -> tuple[int, int]:
    r1 = rng.randrange(NUM_REGS)
    r2 = rng.choice([r for r in range(NUM_REGS) if r != r1])
    return r1, r2


def random_basic_op(rng: random.Random, forbidden_write: int | None = None) -> BasicOp:
    """Samples one of the 6 core BasicOps, optionally forbidding writes to forbidden_write."""
    allowed_r1 = [r for r in range(NUM_REGS) if r != forbidden_write]
    op = rng.choice(BASIC_OPS)
    if op in ("ADDI", "SUBI"):
        r1 = rng.choice(allowed_r1)
        k = rng.randint(1, MOD - 1)
        return BasicOp(op, r1, k)
    if op == "SWAP":
        # SWAP writes both r1 and r2, so neither may equal forbidden_write
        r1 = rng.choice(allowed_r1)
        r2 = rng.choice([r for r in allowed_r1 if r != r1])
        return BasicOp(op, r1, r2)
    r1 = rng.choice(allowed_r1)
    r2 = rng.choice([r for r in range(NUM_REGS) if r != r1])
    return BasicOp(op, r1, r2)


def random_atomic_stmt(rng: random.Random, uniform_op: bool = True) -> Stmt:
    """Samples one of the 10 atomic instructions uniformly."""
    if uniform_op:
        choice = rng.randrange(10)
    else:
        choice = rng.choices(range(10), weights=[12, 12, 12, 12, 12, 8, 8, 10, 10, 10], k=1)[0]

    if choice < 6:
        op_name = BASIC_OPS[choice]
        if op_name in ("ADDI", "SUBI"):
            return BasicStmt(BasicOp(op_name, rng.randrange(NUM_REGS), rng.randint(1, MOD - 1)))
        r1, r2 = _random_distinct_pair(rng)
        return BasicStmt(BasicOp(op_name, r1, r2))
    if choice == 6:
        return DecStmt(rng.randrange(NUM_REGS))
    if choice in (7, 8):
        cond_op = "IFGT" if choice == 7 else "IFLT"
        r1, r2 = _random_distinct_pair(rng)
        return CondStmt(cond_op, r1, r2, random_basic_op(rng))
    rc = rng.randrange(NUM_REGS)
    return IfnzDecStmt(rc, random_basic_op(rng, forbidden_write=rc))


def random_while_stmt(rng: random.Random) -> WhileNzStmt:
    """Samples a monotone-terminating WHILE_NZ Rc { <op1> ; DEC Rc } statement."""
    rc = rng.randrange(NUM_REGS)
    body = random_basic_op(rng, forbidden_write=rc)
    return WhileNzStmt(rc, body)


def cfg_skeleton_hash(prog: Program) -> str:
    """
    Erases register IDs, constants, and specific arithmetic opcodes, retaining ONLY
    the sequence of statement CFG categories (ASSIGN / COND / LOOP).
    """
    tags = "|".join(stmt.skeleton_tag() for stmt in prog.stmts)
    return hashlib.sha256(tags.encode("utf-8")).hexdigest()[:16]


def is_ood_skeleton(prog: Program) -> bool:
    """Deterministically reserves 20% of CFG skeleton hashes exclusively for OOD testing."""
    return int(cfg_skeleton_hash(prog)[:8], 16) % 5 == 0


def generate_program(
    horizon: int,
    rng: random.Random,
    allow_while: bool = True,
    while_prob: float = 0.14,
    max_whiles: int | None = None,
    split: SplitKind = "any",
) -> Program:
    """
    Generates a Tiny-VM program of static statement length `horizon`.
    When horizon >= 4 and split != 'any', enforces strict CFG skeleton disjointness.
    """
    if horizon == 0:
        return Program(())
    if horizon <= 2:
        allow_while = False

    if max_whiles is None:
        max_whiles = max(1, min(3, horizon // 4)) if allow_while else 0

    for _ in range(2000):
        stmts: list[Stmt] = []
        n_whiles = 0
        for _step in range(horizon):
            if allow_while and n_whiles < max_whiles and rng.random() < while_prob:
                stmts.append(random_while_stmt(rng))
                n_whiles += 1
            else:
                stmts.append(random_atomic_stmt(rng, uniform_op=(horizon <= 2)))
        prog = Program(tuple(stmts))
        if horizon >= 4 and split != "any":
            ood = is_ood_skeleton(prog)
            if split == "train" and ood:
                continue
            if split == "ood_test" and not ood:
                continue
        return prog
    raise RuntimeError(f"Failed to sample program for horizon={horizon}, split={split}")


def generate_batch(
    count: int,
    horizon_min: int,
    horizon_max: int,
    seed: int,
    allow_while: bool = True,
    split: SplitKind = "any",
    while_prob: float = 0.14,
) -> list[tuple[State, Program]]:
    """Generates `count` unlabeled (s0, Program) pairs with horizons in [horizon_min, horizon_max]."""
    rng = random.Random(seed)
    items: list[tuple[State, Program]] = []
    for _ in range(count):
        h = rng.randint(horizon_min, horizon_max)
        s0 = random_state(rng)
        prog = generate_program(
            horizon=h,
            rng=rng,
            allow_while=allow_while and h >= 4,
            while_prob=while_prob,
            split=split,
        )
        items.append((s0, prog))
    return items


def generate_stage0_items(count: int, seed: int, max_horizon: int = 1) -> list[tuple[State, Program]]:
    """Generates H <= max_horizon (default H in {0, 1}) atomic-only items covering all 10 opcodes."""
    rng = random.Random(seed)
    items: list[tuple[State, Program]] = []
    for _ in range(count):
        r = rng.random()
        if max_horizon <= 1:
            h = 0 if r < 0.05 else 1
        else:
            if r < 0.05:
                h = 0
            elif r < 0.40:
                h = 1
            else:
                h = 2
        s0 = random_state(rng)
        prog = generate_program(horizon=h, rng=rng, allow_while=False, split="any")
        assert prog.effective_len() <= 2 and not prog.has_while()
        items.append((s0, prog))
    return items


if __name__ == "__main__":
    train_items = generate_batch(500, 4, 16, seed=1, split="train")
    ood_items = generate_batch(200, 4, 16, seed=2, split="ood_test")
    train_hashes = {cfg_skeleton_hash(p) for _, p in train_items}
    ood_hashes = {cfg_skeleton_hash(p) for _, p in ood_items}
    assert len(train_hashes & ood_hashes) == 0
    print(f"program_gen self-test passed! train_skeletons={len(train_hashes)}, ood_skeletons={len(ood_hashes)}")
