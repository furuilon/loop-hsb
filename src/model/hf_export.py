"""Hugging Face Hub export utility (PyTorchModelHubMixin + safetensors + offline check)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import PyTorchModelHubMixin

from src.model.loop_trm import LoopTRM, count_parameters
from src.tiny_vm.isa import BasicOp, BasicStmt, Program, encode_input, pad_batch
from src.train.bootstrap_loop import load_model_from_ckpt

REQUIRED_HF_FILES = (
    "model.safetensors",
    "config.json",
    "modeling_loophsb.py",
    "README.md",
    "LICENSE",
)

HF_COLLECTION_URL = "https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d"


class LoopTRMHubModel(LoopTRM, PyTorchModelHubMixin):
    """Hugging Face Hub compatible LoopTRM with automatic safetensors serialization."""

    def __init__(
        self,
        vocab_size: int = 38,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 832,
        n_core_layers: int = 2,
        dropout: float = 0.0,
        lambda_fp: float = 1e-3,
        trunc_bptt_steps: int = 4,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_core_layers=n_core_layers,
            dropout=dropout,
            lambda_fp=lambda_fp,
            trunc_bptt_steps=trunc_bptt_steps,
        )


def _format_metrics_markdown(metrics_summary: dict[str, Any] | None) -> str:
    if not metrics_summary:
        return "Checkpoint exported from verified Loop-HSB training."
    horizon_block = metrics_summary.get("loop_hsb_horizons") or metrics_summary.get("atomic_base_horizons")
    if isinstance(horizon_block, dict):
        horizons = [str(h) for h in ("1", "2", "4", "6", "8", "12", "16") if str(h) in horizon_block]
        header = "| Horizon | " + " | ".join(f"H={h}" for h in horizons) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in horizons) + " |"
        vals = " | ".join(
            f"{horizon_block[h]['mean'] * 100:.1f} ± {horizon_block[h]['std'] * 100:.1f}%"
            for h in horizons
        )
        rows = [
            "3-seed (`42, 43, 44`) single-pass greedy Exact Match accuracy (mean ± std):",
            "",
            header,
            sep,
            f"| Exact Match (%) | {vals} |",
        ]
        if "pass64_h2" in metrics_summary or "pass64_h4" in metrics_summary:
            p2 = metrics_summary.get("pass64_h2")
            p4 = metrics_summary.get("pass64_h4")
            parts = []
            if p2:
                parts.append(f"H=2 `pass@64`: **{p2['mean']*100:.1f} ± {p2['std']*100:.1f}%**")
            if p4:
                parts.append(f"OOD H=4 `pass@64`: **{p4['mean']*100:.1f} ± {p4['std']*100:.1f}%**")
            if parts:
                rows.extend(["", "Support expansion (τ = 0.7): " + " | ".join(parts) + "."])
        return "\n".join(rows)
    return "```json\n" + json.dumps(metrics_summary, indent=2) + "\n```"


def _build_model_card(tag: str, params: int, metrics_text: str) -> str:
    is_m0 = tag == "loop-hsb-m0-atomic"
    sibling = "loop-hsb-m-final" if is_m0 else "loop-hsb-m0-atomic"
    role = (
        "Stage-0 single-instruction atomic base model (H ≤ 1, no loops)"
        if is_m0
        else "Bootstrapped Loop-HSB checkpoint (18k/round, 30% anchor replay, midpoint supervision)"
    )
    base_model_yaml = "" if is_m0 else "\nbase_model: FURUILONG/loop-hsb-m0-atomic"

    if is_m0:
        training_bullets = (
            f"- **Parameters**: `{params:,}` ({params / 1e6:.3f}M)\n"
            "- **Stage-0 Atomic Pretraining**: Trained strictly on single-instruction programs "
            "(H ≤ 1, excluding `WHILE_NZ` loops) for 28 epochs with a symmetry-breaking curriculum, "
            "achieving `100.0 ± 0.0%` 3-seed Exact Match on H ≤ 1. Serves as the shared initialization "
            "for all downstream bootstrapping rounds.\n"
            "- **Test-Time Compute Scaling**: Supports arbitrary inference recurrence depth T via "
            "sinusoidal step embeddings (recommended T = 3 for atomic H ≤ 1 evaluation)."
        )
        standalone_stmts = '["ADDI R0 5"]'
        repo_prog = 'Program((BasicStmt(BasicOp("ADDI", 0, 5)),))'
        usage_steps = 3
        expected_out = "[8, 7, 2, 9]"
    else:
        training_bullets = (
            f"- **Parameters**: `{params:,}` ({params / 1e6:.3f}M)\n"
            "- **Self-Bootstrapping**: Trained from the H ≤ 1 atomic base "
            "(`FURUILONG/loop-hsb-m0-atomic`) using verifier-free 2+2 heterogeneous homomorphic "
            "decomposition (π<sub>1</sub>, π<sub>2</sub>, π<sub>3</sub>, π<sub>4</sub>), midpoint "
            "latent supervision, and Reset-to-M<sub>0</sub> compilation with 30% atomic anchor replay "
            "(18k pseudo-labels per round).\n"
            "- **Test-Time Compute Scaling**: Supports arbitrary inference recurrence depth T via "
            "sinusoidal step embeddings (single-pass H = 2 peaks at T = 6 with 31.4% greedy Exact Match)."
        )
        standalone_stmts = '["ADDI R0 5", "ADDI R0 3"]'
        repo_prog = (
            'Program((BasicStmt(BasicOp("ADDI", 0, 5)), BasicStmt(BasicOp("ADDI", 0, 3))))'
        )
        usage_steps = 4
        expected_out = "[11, 7, 2, 9]"

    return f"""---
license: mit
library_name: pytorch{base_model_yaml}
tags:
  - recursive-self-improvement
  - tiny-models
  - latent-reasoning
  - recurrent-transformers
  - verifier-free
---

# Loop-HSB ({tag})

**Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models ({params / 1e6:.2f}M parameters)**

- **Role**: {role}
- **Author**: Ruilong Fu (`furuilong2@gmail.com`)
- **License**: MIT (see [`LICENSE`](LICENSE))
- **Code**: https://github.com/furuilon/loop-hsb
- **Paper**: https://github.com/furuilon/loop-hsb/blob/main/paper/main.pdf
- **Collection**: {HF_COLLECTION_URL}
- **Companion checkpoint**: https://huggingface.co/FURUILONG/{sibling}

This repository hosts a weight-tied 2-layer dual-latent recurrent Transformer (`LoopTRM`) paired with a joint 4-step causal autoregressive readout head over the Z<sub>16</sub><sup>4</sup> register state space, together with a self-contained inference module ([`modeling_loophsb.py`](modeling_loophsb.py)).

## Architecture and Training Summary
{training_bullets}

## Evaluation Summary
{metrics_text}

## Usage

### Option 1: Standalone Inference (No Repository Clone Required)

Requires only `torch`, `safetensors`, and `huggingface_hub` in any working directory:

```python
import importlib.util
from huggingface_hub import hf_hub_download

mod_path = hf_hub_download(repo_id="FURUILONG/{tag}", filename="modeling_loophsb.py")
spec = importlib.util.spec_from_file_location("modeling_loophsb", mod_path)
modeling_loophsb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modeling_loophsb)

model = modeling_loophsb.LoopTRMStandalone.from_pretrained("FURUILONG/{tag}")
pred = model.predict_program((3, 7, 2, 9), {standalone_stmts}, num_steps={usage_steps})
print("Predicted registers (R0..R3):", pred)  # {expected_out}
```

### Option 2: From a Cloned GitHub Repository

```python
import torch
from src.model.hf_export import LoopTRMHubModel
from src.tiny_vm.isa import BasicOp, BasicStmt, Program, encode_input

model = LoopTRMHubModel.from_pretrained("FURUILONG/{tag}")
model.eval()
prog = {repo_prog}
ids = encode_input((3, 7, 2, 9), prog)
x = torch.tensor([ids], dtype=torch.long)
mask = torch.ones_like(x)
pred = model.predict(x, mask, num_steps={usage_steps}, temperature=0.0)
print("Predicted registers (R0..R3):", pred[0].tolist())  # {expected_out}
```

## Citation

```bibtex
@article{{fu2026loophsb,
  title   = {{Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models}},
  author  = {{Fu, Ruilong}},
  year    = {{2026}},
  url     = {{https://github.com/furuilon/loop-hsb}}
}}
```
"""


def _verify_standalone_reload(export_dir: Path, state: tuple[int, int, int, int], stmts: list[str], num_steps: int) -> list[int]:
    """Dynamically imports modeling_loophsb.py from export_dir without writing bytecode."""
    mod_path = export_dir / "modeling_loophsb.py"
    spec = importlib.util.spec_from_file_location("modeling_loophsb_check", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load standalone module spec from {mod_path}")
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        standalone = mod.LoopTRMStandalone.from_pretrained(export_dir)
        out = standalone.predict_program(state, stmts, num_steps=num_steps, temperature=0.0)
        return [int(v) for v in out]
    finally:
        sys.dont_write_bytecode = prev_dont_write
        pycache_dir = export_dir / "__pycache__"
        if pycache_dir.exists():
            shutil.rmtree(pycache_dir, ignore_errors=True)


def export_checkpoint_to_hf(
    ckpt_path: str | Path,
    export_dir: str | Path,
    tag: str,
    metrics_summary: dict[str, Any] | None = None,
) -> Path:
    """Exports a LoopTRM checkpoint to a 5-file standalone HF package and checks offline reload."""
    device = torch.device("cpu")
    model_raw, payload = load_model_from_ckpt(ckpt_path, device)
    if payload["arch"] != "loop_trm":
        raise ValueError(f"Expected loop_trm checkpoint, got {payload['arch']}")

    cfg = dict(payload["config"])
    cfg.pop("arch", None)
    hub_model = LoopTRMHubModel(**cfg)
    hub_model.load_state_dict(model_raw.state_dict())
    hub_model.eval()

    out = Path(export_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    hub_model.save_pretrained(out)

    metrics_md = _format_metrics_markdown(metrics_summary)
    (out / "README.md").write_text(
        _build_model_card(tag=tag, params=count_parameters(hub_model), metrics_text=metrics_md),
        encoding="utf-8",
    )

    standalone_src = Path(__file__).resolve().parent / "modeling_loophsb.py"
    if not standalone_src.is_file():
        raise FileNotFoundError(f"Missing standalone module template: {standalone_src}")
    shutil.copy2(standalone_src, out / "modeling_loophsb.py")

    root_license = Path(__file__).resolve().parents[2] / "LICENSE"
    if root_license.exists():
        shutil.copy2(root_license, out / "LICENSE")

    for fname in REQUIRED_HF_FILES:
        if not (out / fname).is_file():
            raise FileNotFoundError(f"Missing required HF export file: {out / fname}")

    reloaded = LoopTRMHubModel.from_pretrained(out)
    reloaded.eval()
    if tag == "loop-hsb-m0-atomic":
        test_prog = Program((BasicStmt(BasicOp("ADDI", 0, 5)),))
        test_stmts = ["ADDI R0 5"]
        test_steps = 3
    else:
        test_prog = Program((BasicStmt(BasicOp("ADDI", 0, 5)), BasicStmt(BasicOp("ADDI", 0, 3))))
        test_stmts = ["ADDI R0 5", "ADDI R0 3"]
        test_steps = 4

    ids = encode_input((3, 7, 2, 9), test_prog)
    padded, masks = pad_batch([ids])
    x = torch.tensor(padded, dtype=torch.long)
    m = torch.tensor(masks, dtype=torch.long)
    pred_orig = hub_model.predict(x, m, num_steps=test_steps, temperature=0.0)
    pred_reload = reloaded.predict(x, m, num_steps=test_steps, temperature=0.0)
    assert torch.equal(pred_orig, pred_reload), "Reload prediction mismatch"

    pred_standalone = _verify_standalone_reload(out, (3, 7, 2, 9), test_stmts, test_steps)
    assert pred_standalone == pred_reload[0].tolist(), (
        f"Standalone prediction mismatch: {pred_standalone} vs {pred_reload[0].tolist()}"
    )
    print(
        f"[HF Export] Verified 5-file offline & standalone reload for {out} (pred={pred_standalone})",
        flush=True,
    )
    return out


def export_all(
    m0_ckpt: str | Path,
    m_final_ckpt: str | Path,
    export_root: str | Path = "hf_export",
    agg_json: str | Path | None = "results/aggregated_eval.json",
) -> dict[str, str]:
    agg = json.loads(Path(agg_json).read_text(encoding="utf-8")) if (agg_json and Path(agg_json).exists()) else None
    m0_metrics = (
        {
            "atomic_base_horizons": agg["k2"]["models"]["B0"],
            "pass64_h2": agg.get("k1", {}).get("2", {}).get("B0", {}).get("64"),
            "pass64_h4": agg.get("k1", {}).get("4", {}).get("B0", {}).get("64"),
        }
        if agg
        else None
    )
    mf_metrics = (
        {
            "loop_hsb_horizons": agg["k2"]["models"]["Ours"],
            "pass64_h2": agg.get("k1", {}).get("2", {}).get("Ours", {}).get("64"),
            "pass64_h4": agg.get("k1", {}).get("4", {}).get("Ours", {}).get("64"),
        }
        if agg
        else None
    )
    p0 = export_checkpoint_to_hf(m0_ckpt, export_root, tag="loop-hsb-m0-atomic", metrics_summary=m0_metrics)
    pf = export_checkpoint_to_hf(m_final_ckpt, export_root, tag="loop-hsb-m-final", metrics_summary=mf_metrics)
    return {"M0": str(p0), "M_final": str(pf)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Loop-HSB checkpoints to Hugging Face format")
    parser.add_argument("--m0", default="checkpoints/seed_42/M0_atomic_base.pt")
    parser.add_argument("--m-final", required=True)
    parser.add_argument("--export-root", default="hf_export")
    parser.add_argument("--agg-json", default="results/aggregated_eval.json")
    args = parser.parse_args()
    export_all(args.m0, args.m_final, args.export_root, args.agg_json)


if __name__ == "__main__":
    main()
