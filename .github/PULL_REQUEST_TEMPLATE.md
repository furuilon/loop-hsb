## Summary
Describe the motivation and changes introduced by this pull request.

## Checklist
- [ ] `pytest -v` passes locally (all unit, invariant, and export tests)
- [ ] Static Oracle Air-Gap remains intact (`hsb_views.py` and `bootstrap_loop.py` never import `vm_oracle`)
- [ ] No large binary weights (`*.pt`, `*.safetensors`) or build artifacts are included
- [ ] Documentation / READMEs updated if user-facing behavior changed
