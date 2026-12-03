"""Unit tests for evaluation metrics, counterfactual flips, LaTeX export, and HF roundtrip."""

from __future__ import annotations

from pathlib import Path

import torch

from src.eval.eval_suite import (
    _flip_first_cond_stmt,
    _pairwise_collision_stats,
    _unbiased_pass_at_k,
    export_latex_tables,
)
from src.model.hf_export import LoopTRMHubModel
from src.tiny_vm.isa import BasicOp, BasicStmt, CondStmt, Program, encode_input, pad_batch


def test_pass_at_k_and_collision_metrics() -> None:
    assert _unbiased_pass_at_k(64, 0, 1) == 0.0
    assert _unbiased_pass_at_k(64, 64, 1) == 1.0
    assert abs(_unbiased_pass_at_k(64, 1, 64) - 1.0) < 1e-9
    assert abs(_unbiased_pass_at_k(64, 32, 1) - 0.5) < 1e-9

    # Case 1: 4 paths all agree on same wrong state -> kappa_cond == 1.0, purity == 0.0
    st_bad = _pairwise_collision_stats([[(1, 1, 1, 1)] * 4], [(2, 2, 2, 2)])
    assert st_bad["kappa_cond"] == 1.0
    assert st_bad["accept_rate"] == 1.0
    assert st_bad["purity"] == 0.0

    # Case 2: 3 correct + 1 wrong -> accepted & pure, 0 both-wrong pairs -> kappa_cond == 0.0
    st_good = _pairwise_collision_stats(
        [[(2, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2), (9, 9, 9, 9)]], [(2, 2, 2, 2)]
    )
    assert st_good["kappa_cond"] == 0.0
    assert st_good["accept_rate"] == 1.0
    assert st_good["purity"] == 1.0


def test_counterfactual_cond_flip_keeps_operand_order() -> None:
    prog = Program(
        (
            BasicStmt(BasicOp("ADDI", 0, 2)),
            CondStmt("IFGT", 0, 1, BasicOp("XOR", 2, 3)),
        )
    )
    flipped = _flip_first_cond_stmt(prog)
    assert flipped is not None
    c_orig = prog.stmts[1]
    c_flip = flipped.stmts[1]
    assert isinstance(c_orig, CondStmt) and isinstance(c_flip, CondStmt)
    assert c_orig.op == "IFGT" and c_flip.op == "IFLT"
    assert (c_orig.r1, c_orig.r2) == (c_flip.r1, c_flip.r2)


def test_hf_hub_model_offline_roundtrip_and_latex_tables(tmp_path: Path) -> None:
    model = LoopTRMHubModel(d_model=64, n_heads=4, d_ff=128, n_core_layers=2)
    model.eval()
    save_dir = tmp_path / "hf_tiny"
    model.save_pretrained(save_dir)
    assert (save_dir / "model.safetensors").exists()
    assert (save_dir / "config.json").exists()

    reloaded = LoopTRMHubModel.from_pretrained(save_dir)
    reloaded.eval()
    prog = Program((BasicStmt(BasicOp("ADD", 0, 1)),))
    ids = encode_input((1, 2, 3, 4), prog)
    padded, masks = pad_batch([ids])
    x = torch.tensor(padded, dtype=torch.long)
    m = torch.tensor(masks, dtype=torch.long)
    assert torch.equal(model.predict(x, m, num_steps=3), reloaded.predict(x, m, num_steps=3))

    # Verify LaTeX table + macro exporter
    dummy_ms = {"mean": 0.85, "std": 0.02}
    dummy_agg = {
        "seeds": [42],
        "k2": {
            "models": {
                k: {h: dummy_ms for h in ("2", "8", "16", "24", "32", "48", "64")}
                for k in ("B0", "B1", "B2", "Ours", "Upper")
            },
            "ttc_scaling": {"48": {"4": dummy_ms, "24": dummy_ms}},
        },
        "k3": {
            k: {
                "effective_pair_acc": dummy_ms,
                "effective_flip_recall": dummy_ms,
                "dead_pair_acc": dummy_ms,
                "dead_false_flip_rate": {"mean": 0.03, "std": 0.01},
            }
            for k in ("B0", "B1", "B2", "Ours", "Upper")
        },
        "k4": {
            "ours_trajectory": [{"h_target": 4, "kappa_cond": {"mean": 0.01, "std": 0.0}, "purity": dummy_ms}],
            "b1_trajectory": [{"h_target": 4, "kappa_cond": {"mean": 0.40, "std": 0.0}, "purity": {"mean": 0.25, "std": 0.0}}],
        },
        "oracle_gap_recovery": {h: dummy_ms for h in ("16", "24", "32", "48")},
    }
    export_latex_tables(dummy_agg, tables_dir=tmp_path / "tables")
    assert (tmp_path / "tables" / "table_cf_sensitivity.tex").exists()
    assert (tmp_path / "tables" / "table_main_horizons.tex").exists()
    assert (tmp_path / "tables" / "metrics_macros.tex").exists()
