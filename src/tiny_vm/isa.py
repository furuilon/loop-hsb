"""Tiny-VM ISA closed on Z_16, compact ~38-token vocabulary, AST structures & codec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union


MOD = 16
NUM_REGS = 4
State = tuple[int, int, int, int]

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<SEP>", "<EOS>", "<STATE>", "<STMT>", "<WHILE>", "<ENDW>"]
REG_TOKENS = [f"R{i}" for i in range(NUM_REGS)]
CONST_TOKENS = [str(i) for i in range(MOD)]
OP_TOKENS = ["ADD", "SUB", "ADDI", "SUBI", "XOR", "SWAP", "DEC", "IFGT", "IFLT", "IFNZ"]

VOCAB: list[str] = SPECIAL_TOKENS + REG_TOKENS + CONST_TOKENS + OP_TOKENS
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

PAD_ID = TOKEN_TO_ID["<PAD>"]
BOS_ID = TOKEN_TO_ID["<BOS>"]
SEP_ID = TOKEN_TO_ID["<SEP>"]
EOS_ID = TOKEN_TO_ID["<EOS>"]
STATE_ID = TOKEN_TO_ID["<STATE>"]
STMT_ID = TOKEN_TO_ID["<STMT>"]
WHILE_ID = TOKEN_TO_ID["<WHILE>"]
ENDW_ID = TOKEN_TO_ID["<ENDW>"]

BASIC_OPS = ("ADD", "SUB", "ADDI", "SUBI", "XOR", "SWAP")
ATOMIC_OPS = ("ADD", "SUB", "ADDI", "SUBI", "XOR", "SWAP", "DEC", "IFGT", "IFLT", "IFNZ")


@dataclass(frozen=True)
class BasicOp:
    """One of the 6 core Z_16 register operations usable standalone or as conditional body."""

    op: str
    r1: int
    arg2: int  # register index (0..3) for reg-reg ops, or constant (1..15) for ADDI/SUBI

    def __post_init__(self) -> None:
        if self.op not in BASIC_OPS:
            raise ValueError(f"Invalid BasicOp: {self.op}")
        if not (0 <= self.r1 < NUM_REGS):
            raise ValueError(f"Invalid register r1={self.r1}")
        if self.op in ("ADDI", "SUBI"):
            if not (1 <= self.arg2 < MOD):
                raise ValueError(f"Invalid immediate k={self.arg2} for {self.op}")
        else:
            if not (0 <= self.arg2 < NUM_REGS) or self.arg2 == self.r1:
                raise ValueError(f"Invalid distinct register pair ({self.r1}, {self.arg2}) for {self.op}")

    def reads(self) -> frozenset[int]:
        if self.op in ("ADDI", "SUBI"):
            return frozenset({self.r1})
        return frozenset({self.r1, self.arg2})

    def writes(self) -> frozenset[int]:
        if self.op == "SWAP":
            return frozenset({self.r1, self.arg2})
        return frozenset({self.r1})

    def to_tokens(self) -> list[str]:
        a2 = str(self.arg2) if self.op in ("ADDI", "SUBI") else f"R{self.arg2}"
        return [self.op, f"R{self.r1}", a2]

    def permute_regs(self, perm: Sequence[int]) -> "BasicOp":
        new_r1 = perm[self.r1]
        new_a2 = self.arg2 if self.op in ("ADDI", "SUBI") else perm[self.arg2]
        return BasicOp(self.op, new_r1, new_a2)

    def algebraic_dual(self) -> "BasicOp":
        if self.op == "ADDI":
            return BasicOp("SUBI", self.r1, MOD - self.arg2)
        if self.op == "SUBI":
            return BasicOp("ADDI", self.r1, MOD - self.arg2)
        if self.op == "SWAP":
            return BasicOp("SWAP", self.arg2, self.r1)
        return self


@dataclass(frozen=True)
class DecStmt:
    """Atomic DEC Ri: Ri = (Ri - 1) % 16."""

    r1: int

    def __post_init__(self) -> None:
        if not (0 <= self.r1 < NUM_REGS):
            raise ValueError(f"Invalid register r1={self.r1}")

    def reads(self) -> frozenset[int]:
        return frozenset({self.r1})

    def writes(self) -> frozenset[int]:
        return frozenset({self.r1})

    def to_tokens(self) -> list[str]:
        return ["<STMT>", "DEC", f"R{self.r1}"]

    def permute_regs(self, perm: Sequence[int]) -> "DecStmt":
        return DecStmt(perm[self.r1])

    def algebraic_dual(self) -> "DecStmt":
        return self

    def skeleton_tag(self) -> str:
        return "ASSIGN"


@dataclass(frozen=True)
class BasicStmt:
    """Top-level wrapper for BasicOp."""

    body: BasicOp

    def reads(self) -> frozenset[int]:
        return self.body.reads()

    def writes(self) -> frozenset[int]:
        return self.body.writes()

    def to_tokens(self) -> list[str]:
        return ["<STMT>"] + self.body.to_tokens()

    def permute_regs(self, perm: Sequence[int]) -> "BasicStmt":
        return BasicStmt(self.body.permute_regs(perm))

    def algebraic_dual(self) -> "BasicStmt":
        return BasicStmt(self.body.algebraic_dual())

    def skeleton_tag(self) -> str:
        return "ASSIGN"


@dataclass(frozen=True)
class CondStmt:
    """IFGT Ri Rj <op> or IFLT Ri Rj <op>."""

    op: str  # "IFGT" or "IFLT"
    r1: int
    r2: int
    body: BasicOp

    def __post_init__(self) -> None:
        if self.op not in ("IFGT", "IFLT"):
            raise ValueError(f"Invalid CondStmt op={self.op}")
        if not (0 <= self.r1 < NUM_REGS and 0 <= self.r2 < NUM_REGS) or self.r1 == self.r2:
            raise ValueError(f"Invalid condition registers ({self.r1}, {self.r2})")

    def reads(self) -> frozenset[int]:
        return frozenset({self.r1, self.r2}) | self.body.reads()

    def writes(self) -> frozenset[int]:
        return self.body.writes()

    def to_tokens(self) -> list[str]:
        return ["<STMT>", self.op, f"R{self.r1}", f"R{self.r2}"] + self.body.to_tokens()

    def permute_regs(self, perm: Sequence[int]) -> "CondStmt":
        return CondStmt(self.op, perm[self.r1], perm[self.r2], self.body.permute_regs(perm))

    def algebraic_dual(self) -> "CondStmt":
        dual_op = "IFLT" if self.op == "IFGT" else "IFGT"
        return CondStmt(dual_op, self.r2, self.r1, self.body.algebraic_dual())

    def skeleton_tag(self) -> str:
        return "COND"


@dataclass(frozen=True)
class IfnzDecStmt:
    """Atomic IFNZ Rc <op1> ; DEC Rc (op1 must not write Rc)."""

    rc: int
    body: BasicOp

    def __post_init__(self) -> None:
        if not (0 <= self.rc < NUM_REGS):
            raise ValueError(f"Invalid counter register rc={self.rc}")
        if self.rc in self.body.writes():
            raise ValueError(f"IFNZ body {self.body} must not write counter R{self.rc}")

    def reads(self) -> frozenset[int]:
        return frozenset({self.rc}) | self.body.reads()

    def writes(self) -> frozenset[int]:
        return frozenset({self.rc}) | self.body.writes()

    def to_tokens(self) -> list[str]:
        return ["<STMT>", "IFNZ", f"R{self.rc}"] + self.body.to_tokens()

    def permute_regs(self, perm: Sequence[int]) -> "IfnzDecStmt":
        return IfnzDecStmt(perm[self.rc], self.body.permute_regs(perm))

    def algebraic_dual(self) -> "IfnzDecStmt":
        return IfnzDecStmt(self.rc, self.body.algebraic_dual())

    def skeleton_tag(self) -> str:
        return "COND"


@dataclass(frozen=True)
class WhileNzStmt:
    """Compound WHILE_NZ Rc { <op1> ; DEC Rc } with statically guaranteed <= 15 step termination."""

    rc: int
    body: BasicOp

    def __post_init__(self) -> None:
        if not (0 <= self.rc < NUM_REGS):
            raise ValueError(f"Invalid counter register rc={self.rc}")
        if self.rc in self.body.writes():
            raise ValueError(f"WHILE_NZ body {self.body} must not write counter R{self.rc}")

    def reads(self) -> frozenset[int]:
        return frozenset({self.rc}) | self.body.reads()

    def writes(self) -> frozenset[int]:
        return frozenset({self.rc}) | self.body.writes()

    def to_tokens(self) -> list[str]:
        return ["<WHILE>", f"R{self.rc}"] + self.body.to_tokens() + ["<ENDW>"]

    def permute_regs(self, perm: Sequence[int]) -> "WhileNzStmt":
        return WhileNzStmt(perm[self.rc], self.body.permute_regs(perm))

    def algebraic_dual(self) -> "WhileNzStmt":
        return WhileNzStmt(self.rc, self.body.algebraic_dual())

    def to_ifnz_step(self) -> IfnzDecStmt:
        return IfnzDecStmt(self.rc, self.body)

    def skeleton_tag(self) -> str:
        return "LOOP"


Stmt = Union[BasicStmt, DecStmt, CondStmt, IfnzDecStmt, WhileNzStmt]


@dataclass(frozen=True)
class Program:
    """Immutable sequence of Tiny-VM statements."""

    stmts: tuple[Stmt, ...]

    def __len__(self) -> int:
        return len(self.stmts)

    def has_while(self) -> bool:
        return any(isinstance(s, WhileNzStmt) for s in self.stmts)

    def effective_len(self) -> int:
        """Atomic length; WhileNzStmt adds >=3 so Stage 0 <=2 assertion blocks loops."""
        return sum(3 if isinstance(s, WhileNzStmt) else 1 for s in self.stmts)

    def permute_regs(self, perm: Sequence[int]) -> "Program":
        return Program(tuple(s.permute_regs(perm) for s in self.stmts))

    def to_tokens(self) -> list[str]:
        toks: list[str] = []
        for s in self.stmts:
            toks.extend(s.to_tokens())
        return toks


def stmts_commute(a: Stmt, b: Stmt) -> bool:
    """Returns True iff adjacent statements a and b have zero RAW/WAR/WAW register hazards."""
    wa, ra = a.writes(), a.reads()
    wb, rb = b.writes(), b.reads()
    return not (wa & wb) and not (wa & rb) and not (ra & wb)


def permute_state(state: State, perm: Sequence[int]) -> State:
    """Applies register index permutation sigma: new_reg[perm[i]] = old_reg[i]."""
    out = [0] * NUM_REGS
    for old_i, val in enumerate(state):
        out[perm[old_i]] = val
    return (out[0], out[1], out[2], out[3])


def invert_perm(perm: Sequence[int]) -> tuple[int, int, int, int]:
    """Computes inverse permutation sigma^{-1}."""
    inv = [0] * NUM_REGS
    for old_i, new_i in enumerate(perm):
        inv[new_i] = old_i
    return (inv[0], inv[1], inv[2], inv[3])


def encode_input(state: State, prog: Program) -> list[int]:
    """Serializes (s0, P) as <BOS> <STATE> v0 v1 v2 v3 <SEP> <STMT>... <EOS>."""
    toks = ["<BOS>", "<STATE>"] + [str(v % MOD) for v in state] + ["<SEP>"] + prog.to_tokens() + ["<EOS>"]
    return [TOKEN_TO_ID[t] for t in toks]


def decode_tokens(ids: Sequence[int]) -> list[str]:
    return [ID_TO_TOKEN[i] for i in ids]


def pad_batch(sequences: Sequence[Sequence[int]], pad_id: int = PAD_ID) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pads token ID sequences and returns (padded_ids, attention_mask)."""
    max_len = max((len(s) for s in sequences), default=1)
    padded: list[list[int]] = []
    masks: list[list[int]] = []
    for s in sequences:
        pad_n = max_len - len(s)
        padded.append(list(s) + [pad_id] * pad_n)
        masks.append([1] * len(s) + [0] * pad_n)
    return padded, masks


if __name__ == "__main__":
    s0: State = (3, 7, 12, 5)
    p = Program(
        (
            BasicStmt(BasicOp("ADDI", 0, 5)),
            CondStmt("IFGT", 0, 1, BasicOp("XOR", 2, 3)),
            WhileNzStmt(3, BasicOp("ADD", 1, 0)),
        )
    )
    ids = encode_input(s0, p)
    assert VOCAB_SIZE == 38
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert p.has_while() and p.effective_len() == 5
    print(f"ISA self-test passed! vocab_size={VOCAB_SIZE}, seq_len={len(ids)}")
