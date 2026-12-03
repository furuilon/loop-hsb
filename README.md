# Loop-HSB: Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models

<p align="center">
  <strong>English</strong> |
  <a href="docs/i18n/README_zh-Hans.md">简体中文</a> |
  <a href="docs/i18n/README_zh-Hant.md">繁體中文</a> |
  <a href="docs/i18n/README_ja.md">日本語</a> |
  <a href="docs/i18n/README_ko.md">한국어</a> |
  <a href="docs/i18n/README_es.md">Español</a> |
  <a href="docs/i18n/README_fr.md">Français</a> |
  <a href="docs/i18n/README_de.md">Deutsch</a> |
  <a href="docs/i18n/README_pt.md">Português</a> |
  <a href="docs/i18n/README_ru.md">Русский</a> |
  <a href="docs/i18n/README_ar.md">العربية</a>
</p>

<p align="center">
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/FURUILONG/loop-hsb-m-final"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-ffd21e.svg" alt="Hugging Face Weights"></a>
  <a href="https://github.com/furuilon/loop-hsb/actions/workflows/ci.yml"><img src="https://github.com/furuilon/loop-hsb/actions/workflows/ci.yml/badge.svg" alt="CI Tests"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab.svg" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

Official PyTorch implementation of **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** by **Ruilong Fu** (`furuilong2@gmail.com`).

- **Paper**: [paper/main.pdf](paper/main.pdf) (LaTeX source in [`paper/main.tex`](paper/main.tex))
- **Model Weights**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (bootstrapped `LoopTRM`, 4.09M params) and [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (atomic base M<sub>0</sub>) — [Hugging Face Collection](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="paper/figures/fig1_method_overview.png" alt="Loop-HSB Overview" width="96%">
</p>

## Overview

Can a 4.09M-parameter weight-tied recurrent Transformer trained strictly on single-instruction semantics (H ≤ 1) expand its algorithmic reasoning horizon without any external verifier, interpreter, or teacher model during self-improvement?

Standard verifier-free self-training methods such as majority voting and entropy minimization suffer from correlated error collapse: when a small model encounters out-of-distribution depth, repeated stochastic rollouts fail along identical shortcuts and reinforce hallucinations. **Loop-HSB** breaks this failure mode on a 65,536-state Z<sub>16</sub><sup>4</sup> register virtual machine through four components:

1. **Static Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: Automated source-level verification guarantees `vm_oracle.py` is never imported into `hsb_views.py` or `bootstrap_loop.py`. Atomic base pretraining is hard-bounded to H ≤ 1 with zero `WHILE_NZ` loops.
2. **Direct-Free 2+2 Heterogeneous Homomorphic Views (`src/tiny_vm/hsb_views.py`)**: Evaluates unlabeled programs along four algebraically distinct semantics-preserving graphs (π<sub>1</sub>, π<sub>2</sub> staggered cuts with flat `IFNZ` unrolling and distinct S<sub>4</sub> permutation fallback at B<sub>max</sub> = 1; π<sub>3</sub> reversible S<sub>4</sub> register permutation; π<sub>4</sub> algebraic opcode dualization and hazard-free statement swaps), accepting pseudo-labels only under ≥ 3/4 consensus.
3. **Zero-Oracle Midpoint Latent Supervision (`src/model/loop_trm.py`)**: Extracts high-confidence intermediate states (s<sub>mid</sub>, α ∈ [0.3, 0.7]) directly from winning canonical chunk boundaries at zero extra compute, supervising both intermediate step Y<sub>t<sub>mid</sub></sub> and terminal steps {Y<sub>T-1</sub>, Y<sub>T</sub>} via a shared 4-step causal autoregressive readout head.
4. **Reset-to-M<sub>0</sub> Balanced Compilation (`src/train/bootstrap_loop.py`)**: Re-compiles each round from M<sub>0</sub> on 18,000 unlabeled programs per round using 45% new frontier / 25% stratified history / 30% atomic anchor replay and 10% pseudo-validation early stopping, running natively on a single consumer GPU (< 1.1 GB peak VRAM).

## Key Results

All metrics report **mean ± std across 3 random seeds (`42, 43, 44`)** under an identical 18,000-program/round budget (H ≥ 4 uses strictly disjoint OOD control-flow skeletons).

| Method | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | Eff. CF Pair Acc (%) ↑ | Dead False-Flip (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Atomic Base) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Majority Voting) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (w/o Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Full)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Oracle) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† Evaluated on primary seed 42; all other rows report mean ± std over seeds 42, 43, 44.</sub>

- **Error Decorrelation**: On unseen H ∈ {2, 4} (B<sub>max</sub> = 1), 2+2 homomorphic consensus lifts M<sub>0</sub> from 3.75% direct accuracy to **99.83%** at **100.00%** pseudo-label purity (vs. 4.31% for direct majority voting), suppressing unconditional wrong-answer collision by >5,000x (κ<sub>uncond</sub> = 0.00014 vs. 0.7782). Across multi-round bootstrapping, Loop-HSB sustains **92.7%** mean purity (κ = 0.0358) while majority voting collapses to **1.4%** (κ = 0.8918).
- **Support Expansion and Sample Complexity**: Scaling unlabeled collection from 3k to 18k/round with 30% anchor replay and midpoint supervision raises H=1 retention from 70.5% to 98.7% and expands `pass@64` well beyond M<sub>0</sub>'s ceiling at both H=2 and OOD H=4, while matching the 100%-label oracle bound's saturation boundary at H ≥ 4.

<p align="center">
  <img src="paper/figures/fig4_error_decorrelation.png" alt="Error Decorrelation and Purity" width="90%">
</p>

## Installation

Python 3.11+ and PyTorch 2.4+ are required. GPU training runs comfortably within 1.1 GB VRAM; unit tests and inference also run on CPU.

```bash
git clone https://github.com/furuilon/loop-hsb.git
cd loop-hsb

# Option A: standard pip
python -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Option B: uv (faster isolated setup)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Quick Inference with Hugging Face Weights

```python
import torch
from src.model.hf_export import LoopTRMHubModel
from src.tiny_vm.isa import BasicOp, BasicStmt, Program, encode_input

model = LoopTRMHubModel.from_pretrained("FURUILONG/loop-hsb-m-final")
model.eval()

# Initial registers: R0=3, R1=7, R2=2, R3=9
prog = Program((
    BasicStmt(BasicOp("ADDI", 0, 5)),   # R0 <- (3 + 5) mod 16 = 8
    BasicStmt(BasicOp("ADDI", 0, 3)),   # R0 <- (8 + 3) mod 16 = 11
))
ids = encode_input((3, 7, 2, 9), prog)
x = torch.tensor([ids], dtype=torch.long)
mask = torch.ones_like(x)

pred = model.predict(x, mask, num_steps=4, temperature=0.0)
print("Predicted registers (R0..R3):", pred[0].tolist())  # [11, 7, 2, 9]
```

Or run the bundled demo script comparing single-pass prediction with 2+2 HSB consensus:

```bash
python scripts/demo_inference.py --repo FURUILONG/loop-hsb-m-final
```

## Reproducing All Experiments and Paper Figures

```bash
# 1. Verify all 11 unit, semantic-homomorphism, midpoint-gradient, standalone-HF, and Air-Gap tests
pytest -v

# 2. Run the full 3-seed benchmark (seeds 42, 43, 44; resumable)
python -u run_experiments.py --seeds 42 43 44

# 3. Regenerate all 6 publication figures (vector PDF + 300 DPI PNG)
python -m src.eval.plot_paper_figs

# 4. Compile the LaTeX paper PDF
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Repository Structure

```text
loop-hsb/
├── .github/                          # CI workflow, PR template, and issue templates
├── configs/default.yaml              # Architecture, 18k bootstrap, and evaluation config
├── docs/i18n/                        # Multilingual README translations (10 languages)
├── src/
│   ├── tiny_vm/                      # isa.py, vm_oracle.py, program_gen.py, hsb_views.py, airgap.py
│   ├── model/                        # loop_trm.py (4.09M), flat_gpt.py (4.14M), modeling_loophsb.py, hf_export.py
│   ├── train/                        # stage0_pretrain.py, bootstrap_loop.py, baselines.py
│   └── eval/                         # eval_suite.py, plot_paper_figs.py
├── tests/                            # Automated invariant, model, Air-Gap, and export tests
├── scripts/
│   ├── demo_inference.py             # Minimal single-pass vs. 2+2 HSB demo
│   └── upload_to_hf.py               # Hugging Face Hub uploader
├── paper/                            # main.tex, references.bib, main.pdf, tables/, figures/
├── results/                          # 3-seed aggregated_eval.json, v2_18k/, baseline_3k/
├── run_experiments.py                # Resumable multi-seed experiment runner
├── CITATION.cff                      # GitHub native citation metadata
├── CODE_OF_CONDUCT.md                # Contributor Covenant v2.1
├── CONTRIBUTING.md                   # Contribution and Air-Gap review guidelines
├── SECURITY.md                       # Security vulnerability disclosure policy
├── LICENSE                           # MIT License
├── requirements.txt                  # Minimum runtime and test dependencies
└── pyproject.toml                    # Package and pytest configuration
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```

## License

- **Code and Model Weights**: Released under the [MIT License](LICENSE).
- **Paper, Figures, and Benchmark Results**: Released under Creative Commons Attribution 4.0 International (CC BY 4.0).
