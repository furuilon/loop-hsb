"""Unit tests for LoopTRM, FlatGPT parameter parity, joint readout, and test-time T scaling."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from src.model.flat_gpt import FlatGPT
from src.model.loop_trm import LoopTRM, count_parameters
from src.tiny_vm.isa import MOD, VOCAB_SIZE


def test_parameter_budget_and_parity() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    trm = LoopTRM(**cfg["model"]["loop_trm"])
    flat = FlatGPT(**cfg["model"]["flat_gpt"])
    n_trm = count_parameters(trm)
    n_flat = count_parameters(flat)
    rel_diff = abs(n_flat - n_trm) / n_trm
    assert 3_800_000 <= n_trm <= 4_500_000, f"LoopTRM params {n_trm} outside [3.8M, 4.5M]"
    assert rel_diff <= 0.02, f"FlatGPT/LoopTRM param diff {rel_diff*100:.2f}% exceeds +-2%"


def test_loop_trm_test_time_extrapolation_and_latents() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopTRM(**cfg["model"]["loop_trm"]).to(device)
    x = torch.randint(0, VOCAB_SIZE, (4, 64), device=device)
    m = torch.ones_like(x)
    y = torch.randint(0, MOD, (4, 4), device=device)

    loss, stats = model.compute_loss(x, m, y, num_steps=8)
    loss.backward()
    assert stats["loss"] > 0.0

    # Verify midpoint latent supervision preserves full gradient flow through t_mid
    model.zero_grad(set_to_none=True)
    mid_y = torch.randint(0, MOD, (4, 4), device=device)
    mid_a = torch.tensor([0.5, 0.5, 0.4, -1.0], device=device)
    loss_mid, st_mid = model.compute_loss(
        x, m, y, num_steps=8, mid_targets=mid_y, mid_alphas=mid_a, lambda_mid=0.5
    )
    loss_mid.backward()
    assert st_mid["mid_ce"] > 0.0
    assert model.input_encoder.attn.q_proj.weight.grad is not None
    assert model.input_encoder.attn.q_proj.weight.grad.abs().sum().item() > 0.0

    # Verify FlatGPT optional layer-3 midpoint auxiliary head gradients
    flat = FlatGPT(**cfg["model"]["flat_gpt"]).to(device)
    floss, fstat = flat.compute_loss(x, m, y, mid_targets=mid_y, mid_alphas=mid_a, lambda_mid=0.5)
    floss.backward()
    assert fstat["mid_ce"] > 0.0
    assert flat.layers[0].attn.q_proj.weight.grad is not None

    # Extrapolate to T=24 > max training T=16 smoothly
    pred24 = model.predict(x, m, num_steps=24, temperature=0.0)
    samp16 = model.predict(x, m, num_steps=8, temperature=0.7, num_samples=16)
    _, all_y = model.run_latents(x, m, num_steps=12, return_all_y=True)
    assert pred24.shape == (4, 4)
    assert samp16.shape == (4, 16, 4)
    assert len(all_y) == 12
