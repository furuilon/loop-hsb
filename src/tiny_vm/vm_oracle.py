"""Exact Tiny-VM interpreter on Z_16 (STRICTLY ISOLATED: Stage 0 <=2, Eval, and Unit Tests only)."""

from __future__ import annotations

from typing import Sequence

from src.tiny_vm.isa import (
    MOD,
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


def _exec_basic(op: BasicOp, regs: list[int]) -> None:
    if op.op == "ADD":
        regs[op.r1] = (regs[op.r1] + regs[op.arg2]) % MOD
    elif op.op == "SUB":
        regs[op.r1] = (regs[op.r1] - regs[op.arg2]) % MOD
    elif op.op == "ADDI":
        regs[op.r1] = (regs[op.r1] + op.arg2) % MOD
    elif op.op == "SUBI":
        regs[op.r1] = (regs[op.r1] - op.arg2) % MOD
    elif op.op == "XOR":
        regs[op.r1] = regs[op.r1] ^ regs[op.arg2]
    elif op.op == "SWAP":
        regs[op.r1], regs[op.arg2] = regs[op.arg2], regs[op.r1]
    else:
        raise ValueError(f"Unsupported BasicOp: {op.op}")


def exec_stmt(stmt: Stmt, state: State) -> State:
    """Executes one Tiny-VM statement (atomic or WHILE_NZ) exactly on Z_16."""
    regs = [v % MOD for v in state]
    if isinstance(stmt, BasicStmt):
        _exec_basic(stmt.body, regs)
    elif isinstance(stmt, DecStmt):
        regs[stmt.r1] = (regs[stmt.r1] - 1) % MOD
    elif isinstance(stmt, CondStmt):
        cond = regs[stmt.r1] > regs[stmt.r2] if stmt.op == "IFGT" else regs[stmt.r1] < regs[stmt.r2]
        if cond:
            _exec_basic(stmt.body, regs)
    elif isinstance(stmt, IfnzDecStmt):
        if regs[stmt.rc] != 0:
            _exec_basic(stmt.body, regs)
            regs[stmt.rc] = (regs[stmt.rc] - 1) % MOD
    elif isinstance(stmt, WhileNzStmt):
        steps = 0
        while regs[stmt.rc] != 0:
            _exec_basic(stmt.body, regs)
            regs[stmt.rc] = (regs[stmt.rc] - 1) % MOD
            steps += 1
            if steps > 16:
                raise RuntimeError("WHILE_NZ exceeded monotone Z_16 termination bound")
    else:
        raise TypeError(f"Unknown stmt type: {type(stmt)}")
    return (regs[0], regs[1], regs[2], regs[3])


def exec_program(prog: Program, state: State) -> State:
    """Executes an entire Tiny-VM program from initial state s0."""
    cur = (state[0] % MOD, state[1] % MOD, state[2] % MOD, state[3] % MOD)
    for stmt in prog.stmts:
        cur = exec_stmt(stmt, cur)
    return cur


def exec_program_trace(prog: Program, state: State) -> list[State]:
    """Returns [s0, s1, ..., s_H] after each top-level statement (for latent linear probing)."""
    cur = (state[0] % MOD, state[1] % MOD, state[2] % MOD, state[3] % MOD)
    trace: list[State] = [cur]
    for stmt in prog.stmts:
        cur = exec_stmt(stmt, cur)
        trace.append(cur)
    return trace


def unroll_while_with_fuel(
    prog: Program,
    state: State,
    chunk_sizes: Sequence[int] = (2, 3, 4, 4, 3),
    max_unroll: int = 16,
) -> State:
    """
    Reference flat b-step IFNZ unrolling scheduler (used ONLY in invariant unit tests
    to verify 100% byte-level equivalence against direct WHILE_NZ execution).
    """
    cur = (state[0] % MOD, state[1] % MOD, state[2] % MOD, state[3] % MOD)
    idx = 0
    for stmt in prog.stmts:
        if not isinstance(stmt, WhileNzStmt):
            cur = exec_stmt(stmt, cur)
            continue
        unrolled = 0
        step_stmt = stmt.to_ifnz_step()
        while True:
            b = chunk_sizes[idx % len(chunk_sizes)]
            idx += 1
            b = min(b, max_unroll - unrolled)
            if b <= 0:
                raise RuntimeError("Exceeded max_unroll budget before Rc reached 0")
            chunk_prog = Program(tuple(step_stmt for _ in range(b)))
            cur = exec_program(chunk_prog, cur)
            unrolled += b
            if cur[stmt.rc] == 0:
                break
            if unrolled >= max_unroll:
                raise RuntimeError("WHILE_NZ did not terminate within max_unroll steps")
    return cur


if __name__ == "__main__":
    p = Program((WhileNzStmt(0, BasicOp("ADDI", 1, 3)),))
    s0 = (5, 2, 0, 0)
    assert exec_program(p, s0) == (0, (2 + 5 * 3) % 16, 0, 0)
    assert exec_program(p, s0) == unroll_while_with_fuel(p, s0)
    print("vm_oracle self-test passed!")
