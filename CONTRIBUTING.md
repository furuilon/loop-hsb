# Contributing to Loop-HSB

Contributions, bug reports, and reproducibility checks are welcome.

## Development Setup

```bash
git clone https://github.com/furuilon/loop-hsb.git
cd loop-hsb
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Before Opening a Pull Request

Every pull request must pass the full automated test suite, including the static Oracle Air-Gap check (`src/tiny_vm/airgap.py`) and 1,000-program semantic homomorphism invariants:

```bash
pytest -v
```

Please make sure that:
- `src/tiny_vm/hsb_views.py` and `src/train/bootstrap_loop.py` never import or reference `vm_oracle`.
- Stage-0 pretraining oracle calls remain strictly bounded by `prog.effective_len() <= 2` and `not prog.has_while()`.
- Large binary checkpoints (`*.pt`, `*.safetensors`) and LaTeX auxiliary files are not committed to Git.
