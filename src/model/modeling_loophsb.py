"""Standalone zero-internal-dependency inference module for Loop-HSB checkpoints.

Dependencies: Python standard library, PyTorch, safetensors, and huggingface_hub
(only required when downloading weights from the Hugging Face Hub).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors


MOD = 16
NUM_REGS = 4

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<SEP>", "<EOS>", "<STATE>", "<STMT>", "<WHILE>", "<ENDW>"]
REG_TOKENS = [f"R{i}" for i in range(NUM_REGS)]
CONST_TOKENS = [str(i) for i in range(MOD)]
OP_TOKENS = ["ADD", "SUB", "ADDI", "SUBI", "XOR", "SWAP", "DEC", "IFGT", "IFLT", "IFNZ"]

VOCAB: list[str] = SPECIAL_TOKENS + REG_TOKENS + CONST_TOKENS + OP_TOKENS
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
PAD_ID = TOKEN_TO_ID["<PAD>"]

_INIT_KEYS = (
    "vocab_size",
    "d_model",
    "n_heads",
    "d_ff",
    "n_core_layers",
    "dropout",
    "lambda_fp",
    "trunc_bptt_steps",
    "max_steps",
)


def _normalize_stmt_tokens(stmt: str | Sequence[str]) -> list[str]:
    """Converts a statement string or token sequence into canonical Tiny-VM tokens."""
    parts = stmt.strip().split() if isinstance(stmt, str) else list(stmt)
    if not parts:
        raise ValueError("Empty Tiny-VM statement")

    head = parts[0]
    if head in ("<STMT>", "<WHILE>"):
        toks = list(parts)
        if head == "<WHILE>" and toks[-1] != "<ENDW>":
            toks.append("<ENDW>")
    elif head in ("WHILE", "WHILE_NZ"):
        toks = ["<WHILE>"] + list(parts[1:]) + ["<ENDW>"]
    else:
        toks = ["<STMT>"] + list(parts)

    for tok in toks:
        if tok not in TOKEN_TO_ID:
            raise ValueError(f"Unknown Tiny-VM token {tok!r} in statement {stmt!r}")
    return toks


def encode_program(state: Sequence[int], statements: Sequence[str | Sequence[str]]) -> list[int]:
    """Serializes an initial 4-register Z_16 state and statement list to token IDs."""
    if len(state) != NUM_REGS:
        raise ValueError(f"Expected {NUM_REGS} register values, got {len(state)}")
    toks = ["<BOS>", "<STATE>"] + [str(int(v) % MOD) for v in state] + ["<SEP>"]
    for stmt in statements:
        toks.extend(_normalize_stmt_tokens(stmt))
    toks.append("<EOS>")
    return [TOKEN_TO_ID[t] for t in toks]


def pad_batch(
    sequences: Sequence[Sequence[int]], pad_id: int = PAD_ID
) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pads token ID sequences and returns (padded_ids, attention_mask)."""
    max_len = max((len(s) for s in sequences), default=1)
    padded: list[list[int]] = []
    masks: list[list[int]] = []
    for s in sequences:
        pad_n = max_len - len(s)
        padded.append(list(s) + [pad_id] * pad_n)
        masks.append([1] * len(s) + [0] * pad_n)
    return padded, masks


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
    """Multi-head attention backed by PyTorch F.scaled_dot_product_attention."""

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
    """Joint 4-step causal autoregressive readout head over Z_16^4."""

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
    """Weight-tied 2-layer dual-latent recurrent Transformer for Tiny-VM execution."""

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

        self.input_encoder = EncoderBlock(d_model, n_heads, d_ff, dropout=dropout)
        self.ctx_norm = RMSNorm(d_model)

        self.reg_slot_emb = nn.Parameter(torch.randn(1, NUM_REGS, d_model) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.core_layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_core_layers)]
        )
        self.z_seq_norm = RMSNorm(d_model)
        self.z_reg_norm = RMSNorm(d_model)
        self.y_in_norm = RMSNorm(d_model)

        self.y_gate = nn.Linear(d_model * 2, d_model)
        self.y_mlp = SwiGLU(d_model, d_ff // 2, dropout=dropout)
        self.y_out_norm = RMSNorm(d_model)

        self.readout = Joint4RegReadout(d_model, n_heads=n_heads, d_ff=d_ff // 2, dropout=dropout)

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

    @torch.no_grad()
    def run_latents(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        num_steps: int,
        return_all_y: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Executes T recurrent updates over dual latent states (Z_t, Y_t)."""
        bsz, seq_len = input_ids.shape
        x_ctx = self.ctx_norm(self.input_encoder(self.tok_emb(input_ids), attn_mask=attn_mask))
        y = x_ctx[:, 2 : 2 + NUM_REGS, :] + self.reg_slot_emb
        z = self.z_init.expand(bsz, seq_len, -1)

        q_mask = torch.ones((bsz, NUM_REGS), device=attn_mask.device, dtype=attn_mask.dtype)
        full_mask = torch.cat([q_mask, attn_mask], dim=1)

        collected_y: list[torch.Tensor] = []
        for t in range(num_steps):
            z, y = self._recurrent_step(z, y, x_ctx, full_mask, t)
            if return_all_y:
                collected_y.append(self.y_out_norm(y))

        return self.y_out_norm(y), collected_y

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
        y_final, _ = self.run_latents(input_ids, attn_mask, num_steps=num_steps, return_all_y=False)
        return self.readout.decode(y_final, temperature=temperature, num_samples=num_samples)


class LoopTRMStandalone(LoopTRM):
    """Self-contained LoopTRM loader for local directories or Hugging Face Hub repositories."""

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path,
        *,
        revision: Optional[str] = None,
        device: str | torch.device = "cpu",
        token: Optional[str] = None,
        local_files_only: bool = False,
    ) -> "LoopTRMStandalone":
        """Loads config.json and model.safetensors from a local path or Hugging Face Hub repo."""
        local_dir = Path(repo_id_or_dir)
        if local_dir.is_dir():
            config_path = local_dir / "config.json"
            weights_path = local_dir / "model.safetensors"
            if not config_path.is_file() or not weights_path.is_file():
                raise FileNotFoundError(
                    f"Expected config.json and model.safetensors inside {local_dir}"
                )
        else:
            from huggingface_hub import hf_hub_download

            config_path = Path(
                hf_hub_download(
                    repo_id=str(repo_id_or_dir),
                    filename="config.json",
                    revision=revision,
                    token=token,
                    local_files_only=local_files_only,
                )
            )
            weights_path = Path(
                hf_hub_download(
                    repo_id=str(repo_id_or_dir),
                    filename="model.safetensors",
                    revision=revision,
                    token=token,
                    local_files_only=local_files_only,
                )
            )

        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        kwargs = {k: raw_cfg[k] for k in _INIT_KEYS if k in raw_cfg}
        model = cls(**kwargs)
        state_dict = load_safetensors(str(weights_path), device=str(device))
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        return model

    @torch.no_grad()
    def predict_program(
        self,
        state: Sequence[int],
        statements: Sequence[str | Sequence[str]],
        num_steps: int = 4,
        temperature: float = 0.0,
        num_samples: int = 1,
    ) -> list[int] | list[list[int]]:
        """Encodes a single Tiny-VM program and predicts final registers (R0..R3)."""
        device = next(self.parameters()).device
        ids = encode_program(state, statements)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.ones_like(x)
        pred = self.predict(
            x, mask, num_steps=num_steps, temperature=temperature, num_samples=num_samples
        )
        return pred[0].tolist()
