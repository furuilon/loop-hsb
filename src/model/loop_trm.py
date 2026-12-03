"""LoopTRM: ~4.0M parameter 2-layer shared-weight dual-latent recurrent reasoning network."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.tiny_vm.isa import MOD, NUM_REGS, PAD_ID, VOCAB_SIZE


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        out = F.silu(gate) * up
        if self.dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout)
        return self.w_down(out)


def _make_sinusoidal_table(max_len: int, dim: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def init_transformer_weights(module: nn.Module) -> None:
    """Clean std=0.02 initialization across linear layers and embeddings."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies 1D Rotary Position Embeddings to (B, H, L, Dh) query and key tensors."""
    _, _, seq_len, head_dim = q.shape
    half = head_dim // 2
    pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


class MultiHeadAttention(nn.Module):
    """Multi-head attention backed by PyTorch 2.x F.scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, use_rope: bool = False) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        bsz, q_len, _ = q_in.shape
        kv_len = kv_in.shape[1]

        q = self.q_proj(q_in).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = _apply_rope(q, k)

        attn_mask: Optional[torch.Tensor] = None
        if key_padding_mask is not None:
            valid = key_padding_mask.bool()[:, None, None, :]
            if is_causal:
                causal = torch.ones((q_len, kv_len), device=q.device, dtype=torch.bool).tril()
                attn_mask = valid & causal[None, None, :, :]
            else:
                attn_mask = valid
            is_causal_arg = False
        else:
            is_causal_arg = is_causal

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal_arg
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.o_proj(out)


class EncoderBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE self-attention and SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), key_padding_mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class Joint4RegReadout(nn.Module):
    """
    Joint 4-step causal autoregressive readout head:
      P(v0, v1, v2, v3 | Y_t) = prod_{m=0}^3 P(v_m | Y_t, v_{<m}).
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_ff: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        self.val_emb = nn.Embedding(MOD + 1, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, NUM_REGS, d_model) * 0.02)
        self.norm1 = RMSNorm(d_model)
        self.causal_self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.norm2 = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.norm_out = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, MOD, bias=False)

    def forward(self, y_state: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Teacher-forced parallel forward pass returning logits [B, 4, 16]."""
        bsz = y_state.shape[0]
        start_tok = torch.full((bsz, 1), MOD, device=y_state.device, dtype=torch.long)
        prev_toks = torch.cat([start_tok, targets[:, : NUM_REGS - 1]], dim=1)
        h = y_state + self.val_emb(prev_toks) + self.slot_emb
        h = h + self.causal_self_attn(self.norm1(h), self.norm1(h), is_causal=True)
        h = h + self.cross_attn(self.norm2(h), self.norm_kv(y_state))
        h = h + self.ffn(self.norm3(h))
        return self.lm_head(self.norm_out(h))

    @torch.no_grad()
    def decode(
        self,
        y_state: torch.Tensor,
        temperature: float = 0.0,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Exact 4-step autoregressive decoding."""
        bsz, _, d_model = y_state.shape
        if num_samples > 1:
            y_exp = y_state.unsqueeze(1).expand(bsz, num_samples, NUM_REGS, d_model).reshape(
                bsz * num_samples, NUM_REGS, d_model
            )
        else:
            y_exp = y_state

        n_eff = y_exp.shape[0]
        prev_toks = torch.full((n_eff, NUM_REGS), MOD, device=y_state.device, dtype=torch.long)
        preds = torch.zeros((n_eff, NUM_REGS), device=y_state.device, dtype=torch.long)

        for step in range(NUM_REGS):
            sub_y = y_exp[:, : step + 1, :]
            sub_prev = prev_toks[:, : step + 1]
            sub_slot = self.slot_emb[:, : step + 1, :]
            h = sub_y + self.val_emb(sub_prev) + sub_slot
            h = h + self.causal_self_attn(self.norm1(h), self.norm1(h), is_causal=True)
            h = h + self.cross_attn(self.norm2(h), self.norm_kv(y_exp))
            h = h + self.ffn(self.norm3(h))
            step_logits = self.lm_head(self.norm_out(h[:, step, :]))

            if temperature <= 0.0:
                chosen = step_logits.argmax(dim=-1)
            else:
                probs = F.softmax(step_logits.float() / temperature, dim=-1)
                chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)

            preds[:, step] = chosen
            if step + 1 < NUM_REGS:
                prev_toks[:, step + 1] = chosen

        if num_samples > 1:
            return preds.view(bsz, num_samples, NUM_REGS)
        return preds


class LoopTRM(nn.Module):
    """
    ~4.0M parameter TRM-style dual-latent recurrent architecture:
      - 1-layer RoPE Input Encoder -> fixed context X
      - 2-layer shared-weight RoPE Recurrent Core updating draft latent sequence Z_t
        and gated 4-register answer state Y_t = Y_{t-1} + sigma(W_g[Z_t, Y_{t-1}]) * MLP(Z_t)
      - Sinusoidal step embeddings for arbitrary test-time compute scaling (T = 4..24+)
      - Deep supervision + Truncated BPTT + fixed-point contraction + Joint 4-step Readout.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 832,
        n_core_layers: int = 2,
        dropout: float = 0.0,
        lambda_fp: float = 1e-3,
        trunc_bptt_steps: int = 4,
        max_steps: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_core_layers = n_core_layers
        self.lambda_fp = lambda_fp
        self.trunc_bptt_steps = trunc_bptt_steps

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.register_buffer("step_table", _make_sinusoidal_table(max_steps + 1, d_model), persistent=False)
        self.step_proj = nn.Linear(d_model, d_model, bias=True)

        # Single-pass input encoder -> fixed program representation X
        self.input_encoder = EncoderBlock(d_model, n_heads, d_ff, dropout=dropout)
        self.ctx_norm = RMSNorm(d_model)

        # Dual latent initialization: answer register slots Y_0 and draft latent sequence Z_0
        self.reg_slot_emb = nn.Parameter(torch.randn(1, NUM_REGS, d_model) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 2-layer shared-weight TRM recurrent core with RoPE
        self.core_layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_core_layers)]
        )
        self.z_seq_norm = RMSNorm(d_model)
        self.z_reg_norm = RMSNorm(d_model)
        self.y_in_norm = RMSNorm(d_model)

        # Gated residual answer update: Y_t = Y_{t-1} + sigma(W_g [Z_t, Y_{t-1}]) * MLP(Z_t)
        self.y_gate = nn.Linear(d_model * 2, d_model)
        self.y_mlp = SwiGLU(d_model, d_ff // 2, dropout=dropout)
        self.y_out_norm = RMSNorm(d_model)

        # Joint 4-token autoregressive readout head
        self.readout = Joint4RegReadout(d_model, n_heads=n_heads, d_ff=d_ff // 2, dropout=dropout)

        self.apply(init_transformer_weights)
        nn.init.constant_(self.y_gate.bias, 1.0)

    def _recurrent_step(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        x_ctx: torch.Tensor,
        full_mask: torch.Tensor,
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_in = self.step_table[min(step_idx + 1, self.step_table.shape[0] - 1)].to(y.dtype)
        s_vec = self.step_proj(s_in)[None, None, :]
        y_n = self.y_in_norm(y)
        h = torch.cat([y_n + s_vec, z + x_ctx], dim=1)
        for layer in self.core_layers:
            h = layer(h, attn_mask=full_mask)
        z_reg = self.z_reg_norm(h[:, :NUM_REGS, :])
        z_next = self.z_seq_norm(h[:, NUM_REGS:, :])
        gate = torch.sigmoid(self.y_gate(torch.cat([z_reg, y_n], dim=-1)))
        y_next = y + gate * (z_reg + self.y_mlp(z_reg))
        return z_next, y_next

    def run_latents(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        num_steps: int,
        truncated_bptt: bool = False,
        return_all_y: bool = False,
        use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Executes T recurrent updates over dual latent states (Z_t, Y_t)."""
        bsz, seq_len = input_ids.shape
        x_ctx = self.ctx_norm(self.input_encoder(self.tok_emb(input_ids), attn_mask=attn_mask))
        y = x_ctx[:, 2 : 2 + NUM_REGS, :] + self.reg_slot_emb
        z = self.z_init.expand(bsz, seq_len, -1)

        q_mask = torch.ones((bsz, NUM_REGS), device=attn_mask.device, dtype=attn_mask.dtype)
        full_mask = torch.cat([q_mask, attn_mask], dim=1)

        do_ckpt = (
            use_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and (num_steps >= 8 or seq_len > 64)
        )
        grad_start = max(0, num_steps - self.trunc_bptt_steps) if (truncated_bptt and not do_ckpt) else 0
        collected_y: list[torch.Tensor] = []

        for t in range(num_steps):
            if do_ckpt:
                z, y = grad_checkpoint(
                    self._recurrent_step, z, y, x_ctx, full_mask, t, use_reentrant=False
                )
                collected_y.append(self.y_out_norm(y))
            elif truncated_bptt and t < grad_start:
                with torch.no_grad():
                    z, y = self._recurrent_step(z, y, x_ctx, full_mask, t)
                if return_all_y:
                    collected_y.append(self.y_out_norm(y).detach())
            else:
                if truncated_bptt and t == grad_start and grad_start > 0:
                    z = z.detach()
                    y = y.detach()
                z, y = self._recurrent_step(z, y, x_ctx, full_mask, t)
                if return_all_y or t >= grad_start:
                    collected_y.append(self.y_out_norm(y))

        return self.y_out_norm(y), collected_y

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        targets: torch.Tensor,
        num_steps: int,
        sample_weights: Optional[torch.Tensor] = None,
        mid_targets: Optional[torch.Tensor] = None,
        mid_alphas: Optional[torch.Tensor] = None,
        lambda_mid: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Checkpointed recurrent training loss with final-step supervision, optional
        midpoint latent supervision at t_mid = max(1, round(alpha * T)), and
        fixed-point contraction regularization.
        """
        use_mid = (
            mid_targets is not None
            and mid_alphas is not None
            and lambda_mid > 0.0
            and num_steps >= 2
        )
        _, all_y = self.run_latents(
            input_ids,
            attn_mask,
            num_steps=num_steps,
            truncated_bptt=not self.training,
            return_all_y=True,
            use_checkpoint=self.training,
        )
        bsz = targets.shape[0]

        # Supervise terminal steps {T-1, T} (or {T} if T==1) with linearly increasing weights
        sup_ys = all_y[-2:] if len(all_y) >= 2 else all_y[-1:]
        n_sup = len(sup_ys)
        step_weights = torch.arange(1, n_sup + 1, device=input_ids.device, dtype=torch.float32)
        step_weights = step_weights / step_weights.sum()

        y_stack = torch.cat(sup_ys, dim=0)
        tgt_stack = targets.repeat(n_sup, 1)
        logits_all = self.readout(y_stack, tgt_stack)

        per_item_ce = (
            F.cross_entropy(logits_all.float().reshape(-1, MOD), tgt_stack.reshape(-1), reduction="none")
            .view(n_sup, bsz, NUM_REGS)
            .mean(dim=-1)
        )
        if sample_weights is not None:
            sw = sample_weights.float() / sample_weights.float().sum().clamp_min(1e-6)
            step_ces = (per_item_ce * sw.unsqueeze(0)).sum(dim=-1)
        else:
            step_ces = per_item_ce.mean(dim=-1)
        ce_final = (step_ces * step_weights).sum()

        # Optional verifier-free midpoint latent supervision using the shared readout head
        mid_ce = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        if use_mid:
            assert mid_alphas is not None and mid_targets is not None
            valid_mask = mid_alphas > 0.0
            if valid_mask.any():
                valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                t_mid_1b = torch.clamp(
                    torch.floor(mid_alphas[valid_idx].float() * float(num_steps)).long(),
                    min=1,
                    max=max(1, num_steps - 2) if num_steps >= 3 else 1,
                )
                step_idx = t_mid_1b - 1
                all_y_tensor = torch.stack(all_y, dim=0)  # [T, B, 4, D]
                y_mid = all_y_tensor[step_idx, valid_idx]  # [Bv, 4, D]
                mid_logits = self.readout(y_mid, mid_targets[valid_idx])
                mid_per_item = (
                    F.cross_entropy(
                        mid_logits.float().reshape(-1, MOD),
                        mid_targets[valid_idx].reshape(-1),
                        reduction="none",
                    )
                    .view(-1, NUM_REGS)
                    .mean(dim=-1)
                )
                if sample_weights is not None:
                    sw_v = sample_weights[valid_idx].float()
                    mid_ce = (mid_per_item * sw_v).sum() / sw_v.sum().clamp_min(1e-6)
                else:
                    mid_ce = mid_per_item.mean()

        fp_loss = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        if len(all_y) >= 2 and self.lambda_fp > 0.0:
            fp_loss = F.mse_loss(all_y[-1].float(), all_y[-2].float())

        total_loss = ce_final + float(lambda_mid) * mid_ce + self.lambda_fp * fp_loss
        last_logits = logits_all[(n_sup - 1) * bsz :]
        preds = last_logits.argmax(dim=-1)
        exact = (preds == targets).all(dim=-1).float().mean().item()
        return total_loss, {
            "loss": float(total_loss.item()),
            "ce": float(ce_final.item()),
            "mid_ce": float(mid_ce.item()),
            "fp_mse": float(fp_loss.item()),
            "tf_exact": float(exact),
        }

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        num_steps: int,
        temperature: float = 0.0,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Exact 4-step autoregressive decoding from final answer latent Y_T."""
        y_final, _ = self.run_latents(
            input_ids, attn_mask, num_steps=num_steps, truncated_bptt=False, return_all_y=False
        )
        return self.readout.decode(y_final, temperature=temperature, num_samples=num_samples)

    def config_dict(self) -> dict:
        return {
            "arch": "LoopTRM",
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "n_core_layers": self.n_core_layers,
            "lambda_fp": self.lambda_fp,
            "trunc_bptt_steps": self.trunc_bptt_steps,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = LoopTRM()
    n_p = count_parameters(m)
    x = torch.randint(0, VOCAB_SIZE, (4, 32))
    mask = torch.ones_like(x)
    y = torch.randint(0, MOD, (4, 4))
    loss, stats = m.compute_loss(x, mask, y, num_steps=6)
    loss.backward()
    pred = m.predict(x, mask, num_steps=6, temperature=0.0)
    samp = m.predict(x, mask, num_steps=6, temperature=0.7, num_samples=8)
    assert pred.shape == (4, 4) and samp.shape == (4, 8, 4)
    print(f"LoopTRM self-test passed! params={n_p:,} ({n_p/1e6:.3f}M), stats={stats}")
