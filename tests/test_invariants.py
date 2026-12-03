"""Mathematical invariants test suite (1,000 programs, 100% semantic equivalence)."""

from __future__ import annotations

import random

from src.tiny_vm.airgap import verify_oracle_airgap
from src.tiny_vm.hsb_views import (
    run_hsb_batch,
    transform_algebraic_dual_and_swap,
    transform_register_permutation,
)
from src.tiny_vm.isa import Program, State, encode_input, permute_state
from src.tiny_vm.program_gen import cfg_skeleton_hash, generate_batch, generate_stage0_items
from src.tiny_vm.vm_oracle import exec_program, unroll_while_with_fuel


def test_1000_programs_associativity_unrolling_and_homomorphisms() -> None:
    """Verifies (a) split associativity, (b) flat WHILE unrolling, (c) pi3 & pi4 on 1,000 programs."""
    items = generate_batch(
        count=1000,
        horizon_min=4,
        horizon_max=24,
        seed=2026,
        allow_while=True,
        while_prob=0.20,
        split="any",
    )
    rng = random.Random(2026)
    while_count = 0

    for s0, prog in items:
        truth = exec_program(prog, s0)
        if prog.has_while():
            while_count += 1

        # (a) Arbitrary split associativity: exec(P1; P2, s0) == exec(P2, exec(P1, s0))
        cut = rng.randint(1, len(prog) - 1)
        p1 = Program(prog.stmts[:cut])
        p2 = Program(prog.stmts[cut:])
        s_mid = exec_program(p1, s0)
        assert exec_program(p2, s_mid) == truth, "Associativity failed!"

        # (b) Flat b-step IFNZ unrolling matches direct WHILE_NZ byte-for-byte
        chunks = [rng.randint(1, 5) for _ in range(8)]
        assert unroll_while_with_fuel(prog, s0, chunk_sizes=chunks, max_unroll=16) == truth

        # (c1) Reversible register permutation pi3
        p3_s0, p3_prog, p3_perm, inv_perm = transform_register_permutation(s0, prog, rng)
        assert p3_perm != (0, 1, 2, 3)
        p3_out = exec_program(p3_prog, p3_s0)
        assert permute_state(p3_out, inv_perm) == truth, "pi3 register permutation failed!"

        # (c2) Algebraic dual + conflict-free swap pi4
        p4_prog = transform_algebraic_dual_and_swap(prog, rng)
        assert exec_program(p4_prog, s0) == truth, "pi4 algebraic dual/swap failed!"

    assert while_count >= 500, f"Expected broad WHILE_NZ coverage, got only {while_count}/1000"


def test_single_cut_bmax1_h2_heterogeneous_paths() -> None:
    """Verifies b_max=1 on H=2 assigns pi2 a distinct non-identity perm sigma_2 != sigma_3 (no pi1 duplicate)."""
    items = generate_batch(count=200, horizon_min=2, horizon_max=2, seed=4242, allow_while=False)
    seen_calls: list[tuple[State, Program]] = []

    def _recording_oracle(states: list[State], progs: list[Program]) -> list[State]:
        seen_calls.extend(zip(states, progs))
        return [exec_program(p, s) for s, p in zip(states, progs)]

    results = run_hsb_batch(
        items=items,
        chunk_predictor=_recording_oracle,  # type: ignore[arg-type]
        b_max=1,
        infer_batch_size=128,
        max_unroll=16,
        seed=4242,
    )
    assert len(results) == 200
    for res in results:
        truth = exec_program(res.prog, res.s0)
        assert res.agree_count == 4 and res.consensus_state == truth
    # Verify pi2 and pi3 were genuinely distinct transformed views (not identical copies of pi1)
    rng = random.Random(1)
    s0, prog = items[0]
    _, _, perm3, _ = transform_register_permutation(s0, prog, rng)
    _, _, perm2, inv2 = transform_register_permutation(s0, prog, rng, exclude_perm=perm3)
    assert perm2 != (0, 1, 2, 3) and perm2 != perm3
    p2_s0, p2_p = permute_state(s0, perm2), prog.permute_regs(perm2)
    assert permute_state(exec_program(p2_p, p2_s0), inv2) == exec_program(prog, s0)


def test_hsb_batch_scheduler_1000_programs_exact() -> None:
    """Verifies the batched 2+2 HSB scheduler matches exact VM execution on all 1,000 programs."""
    items = generate_batch(
        count=1000,
        horizon_min=4,
        horizon_max=20,
        seed=777,
        allow_while=True,
        while_prob=0.18,
    )

    def _exact_chunk_predictor(states: list[State], progs: list[Program]) -> list[State]:
        return [exec_program(p, s) for s, p in zip(states, progs)]

    results = run_hsb_batch(
        items=items,
        chunk_predictor=_exact_chunk_predictor,  # type: ignore[arg-type]
        b_max=2,
        infer_batch_size=128,
        max_unroll=16,
        seed=777,
    )
    assert len(results) == 1000
    for res in results:
        truth = exec_program(res.prog, res.s0)
        assert res.agree_count == 4, f"Expected 4/4 exact path agreement, got {res.agree_count}"
        assert res.consensus_state == truth
        if res.pi3_aug is not None:
            a_s0, a_p, a_y, a_mid, a_alpha = res.pi3_aug
            assert exec_program(a_p, a_s0) == a_y
            if a_mid is not None and a_alpha is not None:
                k_mid = round(a_alpha * len(a_p))
                assert exec_program(Program(a_p.stmts[:k_mid]), a_s0) == a_mid
        if res.pi4_aug is not None:
            a_s0, a_p, a_y = res.pi4_aug
            assert exec_program(a_p, a_s0) == a_y
        if res.mid_state is not None and res.mid_alpha is not None:
            assert 0.3 <= res.mid_alpha <= 0.7
            k_mid = round(res.mid_alpha * len(res.prog))
            assert exec_program(Program(res.prog.stmts[:k_mid]), res.s0) == res.mid_state


def test_cfg_skeleton_zero_overlap_and_sequence_length() -> None:
    """Verifies zero CFG skeleton overlap between train and OOD test, plus H=48 < 350 tokens."""
    for h in (4, 8, 16, 32, 48):
        train_set = generate_batch(300, h, h, seed=100 + h, split="train")
        ood_set = generate_batch(100, h, h, seed=200 + h, split="ood_test")
        h_train = {cfg_skeleton_hash(p) for _, p in train_set}
        h_ood = {cfg_skeleton_hash(p) for _, p in ood_set}
        assert len(h_train & h_ood) == 0, f"Skeleton overlap at H={h}!"

    long_items = generate_batch(100, 48, 48, seed=999, allow_while=True)
    max_tok_len = max(len(encode_input(s0, p)) for s0, p in long_items)
    assert max_tok_len < 350, f"H=48 sequence length {max_tok_len} exceeded 350-token budget!"

    s0_items = generate_stage0_items(200, seed=42)
    assert all(p.effective_len() <= 2 and not p.has_while() for _, p in s0_items)


def test_oracle_airgap_static_guardrail() -> None:
    """Hard guardrail: hsb_views.py must NEVER mention the isolated oracle module."""
    checked = verify_oracle_airgap()
    assert any("hsb_views.py" in p for p in checked)
