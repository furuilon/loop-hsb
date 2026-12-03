"""FlatGPT: Parameter-matched 6-layer fixed-depth Transformer baseline (B2)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.loop_trm import (
    EncoderBlock,
    Joint4RegReadout,
    RMSNorm,
    count_parameters,
    init_transformer_weights,
)
from src.tiny_vm.isa import MOD, NUM_REGS, PAD_ID, VOCAB_SIZE


class FlatGPT(nn.Module):
    """
    Fixed-depth 6-layer standard Transformer matched within +-2% parameter count of LoopTRM,
    using the exact same Joint 4-Step Autoregressive Readout Head for fair B2 comparison.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 224,
        n_heads: int = 8,
        d_ff: int = 576,
        n_layers: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.reg_queries = nn.Parameter(torch.randn(1, NUM_REGS, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm_out = RMSNorm(d_model)
        self.readout = Joint4RegReadout(d_model, n_heads=n_heads, d_ff=d_ff // 2, dropout=dropout)
        self.apply(init_transformer_weights)

    def _encode_state_slots(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        return_mid: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz = input_ids.shape[0]
        x = self.tok_emb(input_ids)
        reg_q = self.reg_queries.expand(bsz, -1, -1) + x[:, 2 : 2 + NUM_REGS, :]
        h = torch.cat([reg_q, x], dim=1)
        q_mask = torch.ones((bsz, NUM_REGS), device=attn_mask.device, dtype=attn_mask.dtype)
        full_mask = torch.cat([q_mask, attn_mask], dim=1)

        mid_layer = max(1, self.n_layers // 2)
        y_mid: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers, start=1):
            h = layer(h, attn_mask=full_mask)
            if return_mid and idx == mid_layer:
                y_mid = self.norm_out(h[:, :NUM_REGS, :])
        y_final = self.norm_out(h[:, :NUM_REGS, :])
        if return_mid:
            assert y_mid is not None
            return y_final, y_mid
        return y_final

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        targets: torch.Tensor,
        num_steps: int = 0,
        sample_weights: Optional[torch.Tensor] = None,
        mid_targets: Optional[torch.Tensor] = None,
        mid_alphas: Optional[torch.Tensor] = None,
        lambda_mid: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del num_steps
        use_mid = mid_targets is not None and mid_alphas is not None and lambda_mid > 0.0
        if use_mid:
            y_state, y_mid = self._encode_state_slots(input_ids, attn_mask, return_mid=True)
        else:
            y_state = self._encode_state_slots(input_ids, attn_mask, return_mid=False)
            y_mid = None

        logits = self.readout(y_state, targets)
        per_tok_ce = F.cross_entropy(
            logits.float().reshape(-1, MOD),
            targets.reshape(-1),
            reduction="none",
        ).view(-1, NUM_REGS).mean(dim=-1)
        if sample_weights is not None:
            ce_final = (per_tok_ce * sample_weights.float()).sum() / sample_weights.float().sum().clamp_min(1e-6)
        else:
            ce_final = per_tok_ce.mean()

        mid_ce = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        if use_mid and y_mid is not None:
            assert mid_alphas is not None and mid_targets is not None
            valid_mask = mid_alphas > 0.0
            if valid_mask.any():
                mid_logits = self.readout(y_mid[valid_mask], mid_targets[valid_mask])
                mid_per_item = (
                    F.cross_entropy(
                        mid_logits.float().reshape(-1, MOD),
                        mid_targets[valid_mask].reshape(-1),
                        reduction="none",
                    )
                    .view(-1, NUM_REGS)
                    .mean(dim=-1)
                )
                if sample_weights is not None:
                    sw_v = sample_weights[valid_mask].float()
                    mid_ce = (mid_per_item * sw_v).sum() / sw_v.sum().clamp_min(1e-6)
                else:
                    mid_ce = mid_per_item.mean()

        total_loss = ce_final + float(lambda_mid) * mid_ce
        exact = (logits.argmax(dim=-1) == targets).all(dim=-1).float().mean().item()
        return total_loss, {
            "loss": float(total_loss.item()),
            "ce": float(ce_final.item()),
            "mid_ce": float(mid_ce.item()),
            "fp_mse": 0.0,
            "tf_exact": float(exact),
        }

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        num_steps: int = 0,
        temperature: float = 0.0,
        num_samples: int = 1,
    ) -> torch.Tensor:
        del num_steps
        y_state = self._encode_state_slots(input_ids, attn_mask)
        return self.readout.decode(y_state, temperature=temperature, num_samples=num_samples)

    def config_dict(self) -> dict:
        return {
            "arch": "FlatGPT",
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "n_layers": self.n_layers,
        }


if __name__ == "__main__":
    from src.model.loop_trm import LoopTRM

    trm = LoopTRM()
    flat = FlatGPT()
    n_trm = count_parameters(trm)
    n_flat = count_parameters(flat)
    rel_diff = abs(n_flat - n_trm) / n_trm
    print(f"LoopTRM params={n_trm:,} ({n_trm/1e6:.3f}M), FlatGPT params={n_flat:,} ({n_flat/1e6:.3f}M), diff={rel_diff*100:.2f}%")
    assert 3_800_000 <= n_trm <= 4_500_000, f"LoopTRM params {n_trm} outside [3.8M, 4.5M]"
    assert rel_diff <= 0.02, f"Param diff {rel_diff*100:.2f}% exceeds +-2%"
    x = torch.randint(0, VOCAB_SIZE, (4, 32))
    mask = torch.ones_like(x)
    pred = flat.predict(x, mask)
    assert pred.shape == (4, 4)
    print("FlatGPT self-test passed!")
