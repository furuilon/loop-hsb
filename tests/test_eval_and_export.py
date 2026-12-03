"""Unit tests for evaluation metrics, counterfactual flips, LaTeX export, and HF roundtrip."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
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


def test_hf_standalone_module_isolated_tempdir() -> None:
    """Verifies modeling_loophsb.py loads weights and predicts with zero project-source imports."""
    repo_root = Path(__file__).resolve().parents[1]
    standalone_src = repo_root / "src" / "model" / "modeling_loophsb.py"
    assert standalone_src.is_file()

    model = LoopTRMHubModel(d_model=64, n_heads=4, d_ff=128, n_core_layers=2)
    model.eval()

    prog_h1 = Program((BasicStmt(BasicOp("ADDI", 0, 5)),))
    prog_h2 = Program((BasicStmt(BasicOp("ADDI", 0, 5)), BasicStmt(BasicOp("ADDI", 0, 3))))
    x1 = torch.tensor([encode_input((3, 7, 2, 9), prog_h1)], dtype=torch.long)
    x2 = torch.tensor([encode_input((3, 7, 2, 9), prog_h2)], dtype=torch.long)
    expected_h1 = model.predict(x1, torch.ones_like(x1), num_steps=3, temperature=0.0)[0].tolist()
    expected_h2 = model.predict(x2, torch.ones_like(x2), num_steps=4, temperature=0.0)[0].tolist()

    with tempfile.TemporaryDirectory() as tmpdir:
        export_dir = Path(tmpdir) / "hf_pkg"
        export_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(export_dir)
        shutil.copy2(standalone_src, export_dir / "modeling_loophsb.py")

        child_code = (
            "import importlib.util, json, os, sys\n"
            f"repo = os.path.normcase(os.path.realpath({str(repo_root)!r}))\n"
            "sys.path = [\n"
            "    p for p in sys.path\n"
            "    if os.path.normcase(os.path.realpath(p or os.getcwd())) != repo\n"
            "]\n"
            "sys.meta_path = [\n"
            "    f for f in sys.meta_path\n"
            "    if 'editable' not in (getattr(f, '__module__', '') + type(f).__module__ + repr(f)).lower()\n"
            "    and 'loop_hsb' not in (getattr(f, '__module__', '') + type(f).__module__ + repr(f)).lower()\n"
            "]\n"
            "for k in list(sys.modules):\n"
            "    if k == 'src' or k.startswith('src.'):\n"
            "        del sys.modules[k]\n"
            "blocked = False\n"
            "try:\n"
            "    import src\n"
            "except ModuleNotFoundError:\n"
            "    blocked = True\n"
            "assert blocked, 'Project src should not be importable in isolated test'\n"
            "sys.modules['src'] = None\n"
            f"mod_path = {str(export_dir / 'modeling_loophsb.py')!r}\n"
            "spec = importlib.util.spec_from_file_location('modeling_loophsb', mod_path)\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            f"m = mod.LoopTRMStandalone.from_pretrained({str(export_dir)!r})\n"
            "p1 = m.predict_program((3, 7, 2, 9), ['ADDI R0 5'], num_steps=3)\n"
            "p2 = m.predict_program((3, 7, 2, 9), ['ADDI R0 5', 'ADDI R0 3'], num_steps=4)\n"
            "assert not any((k == 'src' or k.startswith('src.')) and v is not None for k, v in sys.modules.items())\n"
            "print(json.dumps({'p1': p1, 'p2': p2}))\n"
        )
        env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
        proc = subprocess.run(
            [sys.executable, "-B", "-c", child_code],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Isolated subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        assert result["p1"] == expected_h1
        assert result["p2"] == expected_h2

    # When exported checkpoints exist locally, also verify exact ground-truth outputs in isolation
    m0_dir = repo_root / "hf_export" / "loop-hsb-m0-atomic"
    mf_dir = repo_root / "hf_export" / "loop-hsb-m-final"
    if (m0_dir / "modeling_loophsb.py").is_file() and (mf_dir / "modeling_loophsb.py").is_file():
        with tempfile.TemporaryDirectory() as tmpdir:
            child_real = (
                "import importlib.util, json, os, sys\n"
                f"repo = os.path.normcase(os.path.realpath({str(repo_root)!r}))\n"
                "sys.path = [\n"
                "    p for p in sys.path\n"
                "    if os.path.normcase(os.path.realpath(p or os.getcwd())) != repo\n"
                "]\n"
                "sys.meta_path = [\n"
                "    f for f in sys.meta_path\n"
                "    if 'editable' not in (getattr(f, '__module__', '') + type(f).__module__ + repr(f)).lower()\n"
                "    and 'loop_hsb' not in (getattr(f, '__module__', '') + type(f).__module__ + repr(f)).lower()\n"
                "]\n"
                "sys.modules['src'] = None\n"
                f"spec0 = importlib.util.spec_from_file_location('m0_mod', {str(m0_dir / 'modeling_loophsb.py')!r})\n"
                "m0_mod = importlib.util.module_from_spec(spec0); spec0.loader.exec_module(m0_mod)\n"
                f"m0 = m0_mod.LoopTRMStandalone.from_pretrained({str(m0_dir)!r})\n"
                "out0 = m0.predict_program((3, 7, 2, 9), ['ADDI R0 5'], num_steps=3)\n"
                f"mf = m0_mod.LoopTRMStandalone.from_pretrained({str(mf_dir)!r})\n"
                "outf = mf.predict_program((3, 7, 2, 9), ['ADDI R0 5', 'ADDI R0 3'], num_steps=4)\n"
                "print(json.dumps({'m0': out0, 'mf': outf}))\n"
            )
            env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
            proc = subprocess.run(
                [sys.executable, "-B", "-c", child_real],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Isolated checkpoint test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            assert res["m0"] == [8, 7, 2, 9]
            assert res["mf"] == [11, 7, 2, 9]
