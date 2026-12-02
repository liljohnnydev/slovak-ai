"""~70M Llama-style PyTorch model compatible with HuggingFace & llama.cpp GGUF export.

Architecture:
- 12 Transformer layers, d_model=512, 8Q/2KV GQA (head_dim=64)
- SwiGLU MLP (intermediate_size=3072), RMSNorm (eps=1e-5)
- HF-exact split-half RoPE (theta=10000.0, max_seq_len=1024)
- Tied token embeddings & LM head (vocab_size=12288) -> 70,791,680 total params
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SYS_ID = 4
USR_ID = 5
AST_ID = 6
END_ID = 7


@dataclass
class SlovakLlamaConfig:
    vocab_size: int = 12288
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    intermediate_size: int = 3072
    max_seq_len: int = 1024
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    bos_token_id: int = BOS_ID
    eos_token_id: int = EOS_ID
    pad_token_id: int = PAD_ID

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_hf_config_dict(self) -> dict:
        return {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": self.vocab_size,
            "hidden_size": self.d_model,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.n_layers,
            "num_attention_heads": self.n_heads,
            "num_key_value_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_seq_len,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "hidden_act": "silu",
            "initializer_range": 0.02,
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention_bias": False,
            "mlp_bias": False,
            "pretraining_tp": 1,
            "use_cache": True,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "torch_dtype": "bfloat16",
        }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_tables(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    # HF LlamaRotaryEmbedding uses concatenated [freqs, freqs] with split-half rotation
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_f = q.float()
    k_f = k.float()
    q_out = (q_f * cos) + (rotate_half(q_f) * sin)
    k_out = (k_f * cos) + (rotate_half(k_f) * sin)
    return q_out.to(q.dtype), k_out.to(k.dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, t, hd = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, t, hd).reshape(b, n_kv * n_rep, t, hd)


class LlamaAttention(nn.Module):
    def __init__(self, cfg: SlovakLlamaConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out)


class LlamaMLP(nn.Module):
    def __init__(self, cfg: SlovakLlamaConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaBlock(nn.Module):
    def __init__(self, cfg: SlovakLlamaConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.self_attn = LlamaAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = LlamaMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask=attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class SlovakLlamaModel(nn.Module):
    """Inner model matching HF LlamaModel attribute paths."""

    def __init__(self, cfg: SlovakLlamaConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([LlamaBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)


class SlovakLlamaForCausalLM(nn.Module):
    def __init__(self, cfg: SlovakLlamaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = SlovakLlamaModel(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = precompute_rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layers)
        res_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for layer in self.model.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=res_std)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, unique_only: bool = True) -> int:
        if unique_only:
            seen = set()
            total = 0
            for p in self.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
            return total
        return sum(p.numel() for p in self.parameters())

    def _build_sdpa_mask(
        self, attention_mask: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Build (B, 1, T, T) additive mask combining causal + padding without all-inf rows."""
        b, t = attention_mask.shape
        device = attention_mask.device
        causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device))
        # Allow attention to non-pad keys or self-token (guards padded query rows against NaN)
        key_valid = attention_mask[:, None, None, :].bool()
        eye = torch.eye(t, dtype=torch.bool, device=device)[None, None, :, :]
        allow = (causal[None, None, :, :] & key_valid) | eye
        mask = torch.zeros((b, 1, t, t), dtype=dtype, device=device)
        return mask.masked_fill(~allow, float("-inf"))

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")

        x = self.model.embed_tokens(input_ids)
        cos = self.rope_cos[:t].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[:t].unsqueeze(0).unsqueeze(0)

        sdpa_mask = None
        if attention_mask is not None:
            sdpa_mask = self._build_sdpa_mask(attention_mask, x.dtype)

        for layer in self.model.layers:
            x = layer(x, cos, sin, attn_mask=sdpa_mask)

        x = self.model.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_ids: Optional[Tuple[int, ...]] = (EOS_ID, END_ID),
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        idx = input_ids
        stop_set = set(stop_ids or ())

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])
                    scores = next_logits[b, seen]
                    next_logits[b, seen] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    k_val = min(top_k, next_logits.size(-1))
                    v, _ = torch.topk(next_logits, k_val)
                    next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    next_logits = torch.zeros_like(next_logits).scatter_(1, sorted_idx, sorted_logits)
                probs = F.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_tok), dim=1)
            if idx.size(0) == 1 and int(next_tok.item()) in stop_set:
                break

        if was_training:
            self.train()
        return idx


def clean_state_dict(state_dict: dict) -> dict:
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        cleaned[k] = v
    return cleaned


def export_hf_directory(
    ckpt_path: Path,
    out_dir: Path,
    tokenizer_dir: Optional[Path] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Export a training checkpoint into an HF LlamaForCausalLM directory for llama.cpp."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config", asdict(SlovakLlamaConfig()))
    cfg = SlovakLlamaConfig(**cfg_dict)

    state = clean_state_dict(ckpt["model"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save HF config.json
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_hf_config_dict(), f, indent=2)

    # Omit tied lm_head.weight when tie_word_embeddings=True so safetensors stays alias-free
    export_tensors = {}
    for name, tensor in state.items():
        if cfg.tie_word_embeddings and name == "lm_head.weight":
            continue
        if name in {"rope_cos", "rope_sin"}:
            continue
        export_tensors[name] = tensor.to(dtype).contiguous()

    try:
        from safetensors.torch import save_file

        save_file(export_tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    except ImportError:
        torch.save(export_tensors, out_dir / "pytorch_model.bin")

    if tokenizer_dir is not None:
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tokenizer_dir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="SlovakLlama model inspection and HF export")
    parser.add_argument("--verify", action="store_true", help="Verify parameter count and forward/backward pass")
    parser.add_argument("--export-hf", action="store_true", help="Export PyTorch checkpoint to HF Llama format")
    parser.add_argument("--ckpt", type=Path, help="Path to .pt checkpoint")
    parser.add_argument("--out-dir", type=Path, default=Path("train/export/hf_model"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("train/tokenizer"))
    args = parser.parse_args()

    if args.export_hf:
        if not args.ckpt or not args.ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
        dest = export_hf_directory(args.ckpt, args.out_dir, args.tokenizer_dir)
        print(f"Exported HF checkpoint to {dest}")
        return

    cfg = SlovakLlamaConfig()
    model = SlovakLlamaForCausalLM(cfg)
    unique_params = model.num_parameters(unique_only=True)
    print(f"SlovakLlamaForCausalLM unique parameters: {unique_params:,} ({unique_params / 1e6:.2f}M)")
    if args.verify or not args.export_hf:
        x = torch.randint(0, cfg.vocab_size, (2, 32))
        y = torch.randint(0, cfg.vocab_size, (2, 32))
        logits, loss = model(x, targets=y)
        loss.backward()
        print(f"Forward/backward OK | logits={tuple(logits.shape)} | loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
