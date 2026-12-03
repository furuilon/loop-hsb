"""Minimal inference demo comparing direct single-pass and 2+2 HSB consensus on Tiny-VM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.hf_export import LoopTRMHubModel
from src.tiny_vm.hsb_views import run_hsb_batch
from src.tiny_vm.isa import BasicOp, BasicStmt, CondStmt, Program, encode_input
from src.tiny_vm.vm_oracle import exec_program
from src.train.bootstrap_loop import make_chunk_predictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sample Tiny-VM programs through a Loop-HSB checkpoint")
    parser.add_argument(
        "--repo",
        default="FURUILONG/loop-hsb-m-final",
        help="Hugging Face repo ID or local exported folder (e.g., hf_export/loop-hsb-m-final)",
    )
    parser.add_argument("--steps", type=int, default=4, help="Number of recurrent latent steps T")
    args = parser.parse_args()

    local_only = Path(args.repo).exists()
    model = LoopTRMHubModel.from_pretrained(args.repo, local_files_only=local_only)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    examples = [
        (
            "H=1 Arithmetic",
            (3, 7, 2, 9),
            Program((BasicStmt(BasicOp("ADDI", 0, 5)),)),
        ),
        (
            "H=2 Composition (ADDI + XOR)",
            (3, 7, 2, 9),
            Program((BasicStmt(BasicOp("ADDI", 0, 5)), BasicStmt(BasicOp("XOR", 1, 0)))),
        ),
        (
            "H=2 Conditional Chain (ADDI + IFGT)",
            (6, 9, 4, 1),
            Program(
                (
                    BasicStmt(BasicOp("ADDI", 0, 5)),
                    CondStmt("IFGT", 0, 1, BasicOp("SUB", 2, 3)),
                )
            ),
        ),
        (
            "H=4 Multi-Step Branching",
            (4, 11, 7, 2),
            Program(
                (
                    BasicStmt(BasicOp("ADDI", 0, 9)),
                    CondStmt("IFGT", 0, 1, BasicOp("XOR", 2, 0)),
                    BasicStmt(BasicOp("SWAP", 1, 3)),
                    BasicStmt(BasicOp("SUBI", 3, 4)),
                )
            ),
        ),
    ]

    chunk_pred = make_chunk_predictor(model, num_steps=3, device=device, batch_size=32)
    hsb_results = run_hsb_batch([(s0, prog) for _, s0, prog in examples], chunk_pred, b_max=1, seed=42)

    print(f"Loaded {args.repo} on {device} (direct steps T={args.steps}, 2+2 HSB b_max=1)")
    for (title, s0, prog), hsb in zip(examples, hsb_results):
        ids = encode_input(s0, prog)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.ones_like(x)
        direct = tuple(int(v) for v in model.predict(x, mask, num_steps=args.steps, temperature=0.0)[0].tolist())
        truth = exec_program(prog, s0)
        d_tag = "OK" if direct == truth else "ERR"
        h_tag = "OK" if hsb.consensus_state == truth else "ERR"
        print(
            f"  {title:36s} | direct={direct} [{d_tag:3s}] | "
            f"2+2 HSB ({hsb.agree_count}/4)={hsb.consensus_state} [{h_tag:3s}] | "
            f"mid={hsb.mid_state} | exact={truth}"
        )


if __name__ == "__main__":
    main()
