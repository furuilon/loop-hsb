"""Static Oracle Air-Gap verification required before every training run."""

from __future__ import annotations

from pathlib import Path


FORBIDDEN_SUBSTRING = "vm_" + "oracle"

AIRGAPPED_FILES = [
    "src/tiny_vm/hsb_views.py",
    "src/train/bootstrap_loop.py",
    "src/train/train_round.py",
]


def verify_oracle_airgap(project_root: str | Path | None = None) -> list[str]:
    """
    Statically asserts that hsb_views.py, bootstrap_loop.py, and train_round.py
    contain ZERO occurrences of the forbidden interpreter module name.
    """
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    checked: list[str] = []
    for rel in AIRGAPPED_FILES:
        path = root / rel
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        if FORBIDDEN_SUBSTRING in source:
            raise RuntimeError(
                f"ORACLE AIR-GAP VIOLATION: '{FORBIDDEN_SUBSTRING}' found in {path}!"
            )
        checked.append(str(path))
    return checked


if __name__ == "__main__":
    files = verify_oracle_airgap()
    print(f"Oracle Air-Gap static check PASSED for: {files}")
