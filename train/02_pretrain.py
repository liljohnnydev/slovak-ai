"""Unsupervised bf16 pretraining loop for the ~70M Slovak Llama model on RTX 5060 Ti.

Features:
- Mixed precision bf16 with Flash/MemEfficient SDPA
- Gradient accumulation + gradient clipping (1.0)
- Cosine LR schedule (6e-4 -> 6e-5) with linear warmup
- NaN/Inf loss & grad auto-recovery (skips bad step, rolls back checkpoint, scales LR)
- Atomic checkpointing every 1,000 steps (ckpt_latest.pt + rotating backups)
- Fixed 5-prompt Slovak evaluation logging to train/eval_samples.txt
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

from model import BOS_ID, EOS_ID, END_ID, SlovakLlamaConfig, SlovakLlamaForCausalLM

EVAL_PROMPTS: List[str] = [
    "Slovensko je krajina v strednej Európe, ktorá",
    "Hlavným mestom Slovenskej republiky je Bratislava, kde",
    "Vysoké Tatry sú najvyššie pohorie na Slovensku a ich",
    "Správne písanie ypsilonu a mäkkého i v slovenčine závisí od",
    "Umelá inteligencia dokáže pomáhať ľuďom pri práci s textom tak, že",
]


class ShardDataset:
    def __init__(self, path: Path, seq_len: int, seed: int = 42) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Shard not found: {path}")
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"Shard {path} too small ({len(self.data)} tokens) for seq_len={seq_len}")
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        x_t = torch.from_numpy(x)
        y_t = torch.from_numpy(y)
        if device.type == "cuda":
            return x_t.pin_memory().to(device, non_blocking=True), y_t.pin_memory().to(device, non_blocking=True)
        return x_t.to(device), y_t.to(device)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizer(
    model: SlovakLlamaForCausalLM, max_lr: float, weight_decay: float, device: torch.device
) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(groups, lr=max_lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    model: SlovakLlamaForCausalLM,
    optimizer: torch.optim.Optimizer,
    cfg: SlovakLlamaConfig,
    best_val: float,
    lr_scale: float,
    keep_backups: int = 3,
    is_best: bool = False,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(cfg),
        "best_val": best_val,
        "lr_scale": lr_scale,
    }
    latest_path = ckpt_dir / "ckpt_latest.pt"
    tmp_path = ckpt_dir / "ckpt_latest.pt.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, latest_path)

    backup_path = ckpt_dir / f"ckpt_step_{step:07d}.pt"
    torch.save(payload, backup_path)

    backups = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    while len(backups) > keep_backups:
        oldest = backups.pop(0)
        oldest.unlink(missing_ok=True)

    if is_best:
        best_tmp = ckpt_dir / "ckpt_best.pt.tmp"
        torch.save(payload, best_tmp)
        os.replace(best_tmp, ckpt_dir / "ckpt_best.pt")

    return latest_path


def load_checkpoint(
    path: Path,
    model: SlovakLlamaForCausalLM,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, float, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["step"]), float(ckpt.get("best_val", float("inf"))), float(ckpt.get("lr_scale", 1.0))


@torch.no_grad()
def evaluate_and_log(
    model: SlovakLlamaForCausalLM,
    val_ds: ShardDataset,
    tokenizer: Optional[Tokenizer],
    step: int,
    eval_batches: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    eval_log_path: Path,
) -> float:
    model.eval()
    losses = []
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)
    for _ in range(eval_batches):
        x, y = val_ds.sample_batch(batch_size, device)
        with amp_ctx:
            _, loss = model(x, targets=y)
        losses.append(float(loss.item()))

    val_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(val_loss, 20.0))

    lines = [
        f"\n=== STEP {step} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | val_loss={val_loss:.4f} | ppl={ppl:.2f} ==="
    ]
    if tokenizer is not None:
        for i, prompt in enumerate(EVAL_PROMPTS, 1):
            ids = [BOS_ID] + tokenizer.encode(prompt, add_special_tokens=False).ids
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with amp_ctx:
                out = model.generate(
                    x,
                    max_new_tokens=72,
                    temperature=0.7,
                    top_k=40,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    stop_ids=(EOS_ID, END_ID),
                )
            gen_ids = out[0].tolist()
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            lines.append(f"[{i}] PROMPT: {prompt}")
            lines.append(f"    GEN   : {text}")
    else:
        lines.append("(tokenizer.json not found; skipped text generations)")

    eval_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    model.train()
    return val_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain ~70M Slovak Llama model")
    parser.add_argument("--data-dir", type=Path, default=Path("train/data"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("train/tokenizer/tokenizer.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("train/checkpoints"))
    parser.add_argument("--eval-log", type=Path, default=Path("train/eval_samples.txt"))
    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--keep-backups", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Short 200-step verification run (~2 minutes on RTX 5060 Ti)",
    )
    args = parser.parse_args()

    if args.smoke_test:
        args.max_steps = 200
        args.warmup_steps = 20
        args.micro_batch_size = 8
        args.grad_accum = 4
        args.save_interval = 100
        args.eval_interval = 50
        args.eval_batches = 6

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        print(f"[device] {torch.cuda.get_device_name(0)} | bf16={use_bf16}")
    else:
        print("[device] Running on CPU (smoke verification mode)")

    cfg = SlovakLlamaConfig()
    model = SlovakLlamaForCausalLM(cfg).to(device)
    print(f"[model] {model.num_parameters():,} parameters | seq_len={cfg.max_seq_len}")

    optimizer = configure_optimizer(model, args.max_lr, args.weight_decay, device)
    train_ds = ShardDataset(args.data_dir / "train.bin", cfg.max_seq_len, seed=args.seed)
    val_ds = ShardDataset(args.data_dir / "val.bin", cfg.max_seq_len, seed=args.seed + 1)
    tokenizer = Tokenizer.from_file(str(args.tokenizer_path)) if args.tokenizer_path.is_file() else None

    start_step = 0
    best_val = float("inf")
    lr_scale = 1.0
    latest_ckpt = args.ckpt_dir / "ckpt_latest.pt"
    if not args.no_resume and latest_ckpt.is_file():
        start_step, best_val, lr_scale = load_checkpoint(latest_ckpt, model, optimizer, device)
        print(f"[resume] Loaded {latest_ckpt} at step={start_step}, best_val={best_val:.4f}, lr_scale={lr_scale:.3f}")

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)
    tokens_per_step = args.micro_batch_size * args.grad_accum * cfg.max_seq_len
    print(f"[train] Tokens/step={tokens_per_step:,} | steps {start_step} -> {args.max_steps}")

    model.train()
    consecutive_nans = 0
    t_log = time.time()

    step = start_step
    while step < args.max_steps:
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr) * lr_scale
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        bad_step = False

        for _ in range(args.grad_accum):
            x, y = train_ds.sample_batch(args.micro_batch_size, device)
            with amp_ctx:
                _, loss = model(x, targets=y)
                scaled_loss = loss / args.grad_accum

            if not torch.isfinite(loss):
                bad_step = True
                break

            scaled_loss.backward()
            accum_loss += float(scaled_loss.item())

        if not bad_step:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(grad_norm):
                bad_step = True

        if bad_step:
            optimizer.zero_grad(set_to_none=True)
            consecutive_nans += 1
            lr_scale = max(0.25, lr_scale * 0.8)
            print(f"[WARN] Non-finite loss/grad at step={step} (streak={consecutive_nans}); lr_scale->{lr_scale:.3f}")
            if consecutive_nans >= 5:
                raise RuntimeError("Aborting after 5 consecutive NaN/Inf steps.")
            if latest_ckpt.is_file():
                restored_step, best_val, _ = load_checkpoint(latest_ckpt, model, optimizer, device)
                step = restored_step
                print(f"[recover] Rolled back weights & optimizer to {latest_ckpt} (step={step})")
            # Advance train RNG slightly so the offending batch isn't retried identically
            train_ds.rng.integers(0, 100)
            continue

        consecutive_nans = 0
        optimizer.step()
        step += 1

        if step % 10 == 0 or step == start_step + 1 or step == args.max_steps:
            dt = max(1e-4, time.time() - t_log)
            tok_s = (tokens_per_step * (10 if step % 10 == 0 and step > start_step + 1 else 1)) / dt
            if step % 10 == 0:
                t_log = time.time()
            print(f"step {step:6d}/{args.max_steps} | loss={accum_loss:.4f} | lr={lr:.2e} | {tok_s:,.0f} tok/s")

        val_loss = None
        if step % args.eval_interval == 0 or step == args.max_steps:
            val_loss = evaluate_and_log(
                model=model,
                val_ds=val_ds,
                tokenizer=tokenizer,
                step=step,
                eval_batches=args.eval_batches,
                batch_size=args.micro_batch_size,
                device=device,
                use_bf16=use_bf16,
                eval_log_path=args.eval_log,
            )
            print(f"[eval] step={step} | val_loss={val_loss:.4f} | samples logged -> {args.eval_log}")

        if step % args.save_interval == 0 or step == args.max_steps:
            is_best = val_loss is not None and val_loss < best_val
            if is_best and val_loss is not None:
                best_val = val_loss
            saved = save_checkpoint(
                ckpt_dir=args.ckpt_dir,
                step=step,
                model=model,
                optimizer=optimizer,
                cfg=cfg,
                best_val=best_val,
                lr_scale=lr_scale,
                keep_backups=args.keep_backups,
                is_best=is_best,
            )
            print(f"[ckpt] Saved {saved} (step={step}, best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
