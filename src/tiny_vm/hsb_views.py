"""Verifier-free 2+2 heterogeneous homomorphic decomposition engine with midpoint state extraction."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from src.tiny_vm.isa import (
    NUM_REGS,
    Program,
    State,
    Stmt,
    WhileNzStmt,
    invert_perm,
    permute_state,
    stmts_commute,
)


ChunkPredictor = Callable[[Sequence[State], Sequence[Program]], list[State]]

_NON_IDENTITY_PERMS: list[tuple[int, int, int, int]] = [
    p for p in itertools.permutations(range(NUM_REGS)) if p != (0, 1, 2, 3)
]


def transform_algebraic_dual_and_swap(prog: Program, rng: random.Random) -> Program:
    """
    Semantics-preserving rewrite for path pi4:
      (i)   ADDI Ri k <-> SUBI Ri (16-k)
      (ii)  IFGT Ri Rj op <-> IFLT Rj Ri op
      (iii) SWAP Ri Rj <-> SWAP Rj Ri
      (iv)  50% swap of adjacent top-level statements with disjoint read/write hazards.
    """
    dual_stmts: list[Stmt] = [s.algebraic_dual() for s in prog.stmts]
    i = 0
    n = len(dual_stmts)
    while i + 1 < n:
        if stmts_commute(dual_stmts[i], dual_stmts[i + 1]) and rng.random() < 0.5:
            dual_stmts[i], dual_stmts[i + 1] = dual_stmts[i + 1], dual_stmts[i]
            i += 2
        else:
            i += 1
    return Program(tuple(dual_stmts))


def transform_register_permutation(
    state: State,
    prog: Program,
    rng: random.Random,
    exclude_perm: tuple[int, int, int, int] | None = None,
) -> tuple[State, Program, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Reversible non-identity register permutation sigma in S_4 \\ {id}."""
    pool = (
        [p for p in _NON_IDENTITY_PERMS if p != exclude_perm]
        if exclude_perm is not None
        else _NON_IDENTITY_PERMS
    )
    perm = rng.choice(pool)
    inv_perm = invert_perm(perm)
    return permute_state(state, perm), prog.permute_regs(perm), perm, inv_perm


def _has_single_cut_plan(prog: Program, b_max: int) -> bool:
    """Returns True when b_max admits at most one distinct sequential cut choice."""
    lo = max(1, b_max // 2)
    hi = max(lo, b_max)
    if lo == hi:
        return True
    return len(prog.stmts) <= lo


def _sample_chunk_size(b_max: int, rng: random.Random, avoid_size: int | None = None) -> int:
    lo = max(1, b_max // 2)
    hi = max(lo, b_max)
    choices = list(range(lo, hi + 1))
    if avoid_size is not None and len(choices) > 1 and avoid_size in choices:
        choices.remove(avoid_size)
    return rng.choice(choices)


@dataclass
class _PathTracker:
    """Execution state of one decomposition path in the batched queue."""

    item_idx: int
    path_idx: int
    stmts: tuple[Stmt, ...]
    cur_state: State
    cursor: int = 0
    inv_perm: Optional[tuple[int, int, int, int]] = None
    active_while: Optional[WhileNzStmt] = None
    while_unrolled: int = 0
    done: bool = False
    failed: bool = False
    first_chunk_force: Optional[int] = None
    first_chunk_avoid: Optional[int] = None
    first_chunk_taken: Optional[int] = None
    is_first_step: bool = True
    preserve_stmt_order: bool = True
    boundary_states: list[tuple[int, State]] = field(default_factory=list)

    def pop_next_chunk(self, b_max: int, max_unroll: int, rng: random.Random) -> Optional[Program]:
        if self.done or self.failed:
            return None

        if self.active_while is not None:
            remaining = max_unroll - self.while_unrolled
            if remaining <= 0:
                self.failed = True
                self.done = True
                return None
            b = min(_sample_chunk_size(b_max, rng), remaining)
            self.while_unrolled += b
            step_stmt = self.active_while.to_ifnz_step()
            return Program(tuple(step_stmt for _ in range(b)))

        if self.cursor >= len(self.stmts):
            self.done = True
            return None

        next_stmt = self.stmts[self.cursor]
        if isinstance(next_stmt, WhileNzStmt):
            self.active_while = next_stmt
            self.while_unrolled = 0
            self.cursor += 1
            b = min(_sample_chunk_size(b_max, rng), max_unroll)
            self.while_unrolled += b
            step_stmt = next_stmt.to_ifnz_step()
            return Program(tuple(step_stmt for _ in range(b)))

        if self.is_first_step and self.first_chunk_force is not None:
            b = self.first_chunk_force
        else:
            avoid = self.first_chunk_avoid if self.is_first_step else None
            b = _sample_chunk_size(b_max, rng, avoid_size=avoid)
        if self.is_first_step:
            self.first_chunk_taken = b
            self.is_first_step = False

        chunk: list[Stmt] = []
        while self.cursor < len(self.stmts) and len(chunk) < b:
            st = self.stmts[self.cursor]
            if isinstance(st, WhileNzStmt):
                break
            chunk.append(st)
            self.cursor += 1
        return Program(tuple(chunk))

    def apply_prediction(self, pred_state: State, max_unroll: int) -> None:
        self.cur_state = pred_state
        if self.active_while is not None:
            if pred_state[self.active_while.rc] == 0:
                self.active_while = None
                self.while_unrolled = 0
                if self.preserve_stmt_order and 0 < self.cursor < len(self.stmts):
                    restored = (
                        permute_state(pred_state, self.inv_perm)
                        if self.inv_perm is not None
                        else pred_state
                    )
                    self.boundary_states.append((self.cursor, restored))
                if self.cursor >= len(self.stmts):
                    self.done = True
            elif self.while_unrolled >= max_unroll:
                self.failed = True
                self.done = True
        else:
            if self.preserve_stmt_order and 0 < self.cursor < len(self.stmts):
                restored = (
                    permute_state(pred_state, self.inv_perm)
                    if self.inv_perm is not None
                    else pred_state
                )
                self.boundary_states.append((self.cursor, restored))
            if self.cursor >= len(self.stmts):
                self.done = True

    def final_restored_state(self) -> Optional[State]:
        if self.failed or not self.done:
            return None
        if self.inv_perm is not None:
            return permute_state(self.cur_state, self.inv_perm)
        return self.cur_state


@dataclass
class HSBItemResult:
    """Direct-free 2+2 consensus output and optional midpoint state for one unlabeled program."""

    item_idx: int
    s0: State
    prog: Program
    path_states: tuple[Optional[State], Optional[State], Optional[State], Optional[State]]
    consensus_state: Optional[State]
    agree_count: int
    mid_state: Optional[State] = None
    mid_alpha: Optional[float] = None
    pi3_aug: Optional[tuple[State, Program, State, Optional[State], Optional[float]]] = None
    pi4_aug: Optional[tuple[State, Program, State]] = None


def _select_midpoint_from_winning_paths(
    n_stmts: int,
    p_states: tuple[Optional[State], Optional[State], Optional[State], Optional[State]],
    consensus: State,
    boundaries_by_path: list[list[tuple[int, State]]],
) -> tuple[Optional[State], Optional[float]]:
    """Selects the boundary state closest to alpha=0.5 in [0.3, 0.7] from winning order-preserving paths."""
    if n_stmts < 2:
        return None, None
    best_state: Optional[State] = None
    best_alpha: Optional[float] = None
    best_dist = float("inf")

    # Prefer canonical paths (pi1=0, pi2=1), then order-preserving permuted path (pi3=2)
    for path_group in ((0, 1), (2,)):
        for p_idx in path_group:
            if p_states[p_idx] != consensus:
                continue
            for cursor_pos, b_state in boundaries_by_path[p_idx]:
                alpha = cursor_pos / float(n_stmts)
                if 0.3 <= alpha <= 0.7:
                    dist = abs(alpha - 0.5)
                    if dist < best_dist:
                        best_dist = dist
                        best_state = b_state
                        best_alpha = alpha
        if best_state is not None:
            break
    return best_state, best_alpha


def run_hsb_batch(
    items: Sequence[tuple[State, Program]],
    chunk_predictor: ChunkPredictor,
    b_max: int,
    infer_batch_size: int = 256,
    max_unroll: int = 16,
    seed: int = 42,
) -> list[HSBItemResult]:
    """
    Executes 2+2 heterogeneous paths (pi1, pi2, pi3, pi4) across all items using a
    batched state-machine scheduler. Never invokes direct single-pass inference (pi0).
    """
    del infer_batch_size  # batching & length-bucketing are delegated to chunk_predictor
    rng = random.Random(seed)
    n = len(items)
    if n == 0:
        return []

    trackers: list[_PathTracker] = []
    pi3_meta: dict[int, tuple[State, Program, tuple[int, int, int, int]]] = {}
    pi4_meta: dict[int, Program] = {}

    for idx, (s0, prog) in enumerate(items):
        p3_s0, p3_prog, p3_perm, p3_inv = transform_register_permutation(s0, prog, rng)
        pi3_meta[idx] = (p3_s0, p3_prog, p3_perm)
        t3 = _PathTracker(
            item_idx=idx,
            path_idx=2,
            stmts=p3_prog.stmts,
            cur_state=p3_s0,
            inv_perm=p3_inv,
            preserve_stmt_order=True,
        )

        t1_first = _sample_chunk_size(b_max, rng)
        t1 = _PathTracker(
            item_idx=idx,
            path_idx=0,
            stmts=prog.stmts,
            cur_state=s0,
            first_chunk_force=t1_first,
            preserve_stmt_order=True,
        )

        if _has_single_cut_plan(prog, b_max):
            p2_s0, p2_prog, _, p2_inv = transform_register_permutation(
                s0, prog, rng, exclude_perm=p3_perm
            )
            t2 = _PathTracker(
                item_idx=idx,
                path_idx=1,
                stmts=p2_prog.stmts,
                cur_state=p2_s0,
                inv_perm=p2_inv,
                preserve_stmt_order=True,
            )
        else:
            t2 = _PathTracker(
                item_idx=idx,
                path_idx=1,
                stmts=prog.stmts,
                cur_state=s0,
                first_chunk_avoid=t1_first,
                preserve_stmt_order=True,
            )

        p4_prog = transform_algebraic_dual_and_swap(prog, rng)
        pi4_meta[idx] = p4_prog
        t4 = _PathTracker(
            item_idx=idx,
            path_idx=3,
            stmts=p4_prog.stmts,
            cur_state=s0,
            preserve_stmt_order=False,
        )

        for t in (t1, t2, t3, t4):
            if len(t.stmts) == 0:
                t.done = True
            trackers.append(t)

    active = [t for t in trackers if not t.done]
    while active:
        ready_trackers: list[_PathTracker] = []
        ready_states: list[State] = []
        ready_progs: list[Program] = []

        for t in active:
            chunk = t.pop_next_chunk(b_max=b_max, max_unroll=max_unroll, rng=rng)
            if chunk is not None:
                ready_trackers.append(t)
                ready_states.append(t.cur_state)
                ready_progs.append(chunk)

        if not ready_trackers:
            break

        preds = chunk_predictor(ready_states, ready_progs)
        for tr, pred in zip(ready_trackers, preds):
            tr.apply_prediction(pred, max_unroll=max_unroll)

        active = [t for t in active if not t.done]

    per_item: list[list[Optional[State]]] = [[None, None, None, None] for _ in range(n)]
    per_item_raw: list[list[Optional[State]]] = [[None, None, None, None] for _ in range(n)]
    per_item_bounds: list[list[list[tuple[int, State]]]] = [[[], [], [], []] for _ in range(n)]

    for t in trackers:
        per_item[t.item_idx][t.path_idx] = t.final_restored_state()
        per_item_raw[t.item_idx][t.path_idx] = None if (t.failed or not t.done) else t.cur_state
        per_item_bounds[t.item_idx][t.path_idx] = t.boundary_states

    results: list[HSBItemResult] = []
    for idx, (s0, prog) in enumerate(items):
        p_states = (per_item[idx][0], per_item[idx][1], per_item[idx][2], per_item[idx][3])
        valid = [s for s in p_states if s is not None]
        consensus: Optional[State] = None
        agree_count = 0
        if valid:
            top_state, agree_count = Counter(valid).most_common(1)[0]
            if agree_count >= 3:
                consensus = top_state

        mid_state: Optional[State] = None
        mid_alpha: Optional[float] = None
        pi3_aug = None
        pi4_aug = None

        if consensus is not None:
            mid_state, mid_alpha = _select_midpoint_from_winning_paths(
                len(prog.stmts), p_states, consensus, per_item_bounds[idx]
            )
            if p_states[2] == consensus and per_item_raw[idx][2] is not None:
                p3_s0, p3_prog, p3_perm = pi3_meta[idx]
                p3_mid = permute_state(mid_state, p3_perm) if mid_state is not None else None
                pi3_aug = (p3_s0, p3_prog, per_item_raw[idx][2], p3_mid, mid_alpha)
            if p_states[3] == consensus:
                pi4_aug = (s0, pi4_meta[idx], consensus)

        results.append(
            HSBItemResult(
                item_idx=idx,
                s0=s0,
                prog=prog,
                path_states=p_states,
                consensus_state=consensus,
                agree_count=agree_count,
                mid_state=mid_state,
                mid_alpha=mid_alpha,
                pi3_aug=pi3_aug,
                pi4_aug=pi4_aug,
            )
        )
    return results
