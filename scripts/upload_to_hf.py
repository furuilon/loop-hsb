"""One-click Hugging Face Hub uploader for Loop-HSB M0 and M_final safetensors checkpoints."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload exported Loop-HSB checkpoints to Hugging Face Hub")
    parser.add_argument(
        "--username",
        required=True,
        help="Your Hugging Face username or organization (e.g., myname)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write Token (or set environment variable HF_TOKEN)",
    )
    parser.add_argument(
        "--export-root",
        default="hf_export",
        help="Directory containing loop-hsb-m0-atomic and loop-hsb-m-final",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repositories as private instead of public",
    )
    args = parser.parse_args()

    token = args.token.strip()
    if not token:
        print("Error: Missing Hugging Face write token. Pass --token hf_xxx or set $env:HF_TOKEN='hf_xxx'.")
        sys.exit(1)

    api = HfApi(token=token)
    export_root = Path(args.export_root)
    tags = ["loop-hsb-m0-atomic", "loop-hsb-m-final"]
    required_files = (
        "model.safetensors",
        "config.json",
        "modeling_loophsb.py",
        "README.md",
        "LICENSE",
    )

    for tag in tags:
        folder = export_root / tag
        if not folder.exists():
            raise FileNotFoundError(f"Export folder not found: {folder}. Run src/model/hf_export.py first.")
        missing = [f for f in required_files if not (folder / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Export folder {folder} is missing required files {missing}. Re-run src/model/hf_export.py."
            )
        repo_id = f"{args.username}/{tag}"
        print(f"[HF Upload] Ensuring repo {repo_id} (private={args.private})...")
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        print(f"[HF Upload] Uploading 5 standard files from {folder} -> https://huggingface.co/{repo_id} ...")
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=list(required_files),
            ignore_patterns=["__pycache__/**", "*.pyc"],
            delete_patterns=["__pycache__/**", "*.pyc"],
            commit_message=f"Upload clean 5-file {tag} package (remove __pycache__)",
        )
        print(f"[HF Upload] DONE: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
