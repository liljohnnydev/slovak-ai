"""Sync local RTX 5060 Ti training progress to the live Slovak AI web gateway."""

from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import time
import urllib.request
from pathlib import Path

STEP_RE = re.compile(
    r"step\s+(\d+)/(\d+)\s+\|\s+loss=([0-9.]+)\s+\|\s+lr=[^\s]+\s+\|\s+([0-9,]+)\s+tok/s"
)
VAL_RE = re.compile(
    r"===\s+STEP\s+(\d+)\s+\|\s+[^|]+\|\s+val_loss=([0-9.]+)\s+\|\s+ppl=([0-9.]+)\s+==="
)


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="ignore")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="ignore")
    # Handle raw UTF-16LE without BOM if null bytes dominate
    if b"\x00" in raw[:128]:
        return raw.decode("utf-16-le", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def parse_progress(log_path: Path, eval_path: Path) -> dict:
    stage = "prepare_data"
    step = 0
    max_steps = 8000
    loss = None
    tok_s = None
    val_loss = None
    ppl = None

    if log_path.is_file():
        txt = _read_text_auto(log_path)
        if "=== [3/3] SFT" in txt:
            stage = "sft"
        elif "=== [2/3] Pretraining" in txt:
            stage = "pretrain"
        if "=== TRAINING_PIPELINE_COMPLETE ===" in txt:
            stage = "done"

        matches = STEP_RE.findall(txt)
        if matches:
            s_cur, s_max, l_val, ts = matches[-1]
            step = int(s_cur)
            max_steps = int(s_max)
            loss = float(l_val)
            tok_s = float(ts.replace(",", ""))

    if eval_path.is_file():
        etxt = _read_text_auto(eval_path)
        vmatches = VAL_RE.findall(etxt)
        if vmatches:
            _, vl, p = vmatches[-1]
            val_loss = float(vl)
            ppl = float(p)

    return {
        "stage": stage,
        "step": step,
        "max_steps": max_steps,
        "loss": loss,
        "val_loss": val_loss,
        "ppl": ppl,
        "tok_s": tok_s,
        "gpu": "RTX 5060 Ti 16GB",
    }


def push_once(url: str, token: str, payload: dict) -> str:
    try:
        import truststore

        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        ctx = ssl.create_default_context()

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/training",
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "SlovakAI-TrainSync/1.0",
            "X-Train-Token": token,
        },
    )
    with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
        return resp.read().decode("utf-8", "ignore")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push PC training progress to Slovak AI web")
    parser.add_argument("--url", default="https://ai.liljohnny.xyz")
    parser.add_argument("--token", default=os.getenv("TRAIN_SYNC_TOKEN", ""))
    parser.add_argument("--env-file", type=Path, default=Path("sync/.env"))
    parser.add_argument("--log", type=Path, default=Path("train/full_train.log"))
    parser.add_argument("--eval-log", type=Path, default=Path("train/eval_samples.txt"))
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    token = args.token
    if not token and args.env_file.is_file():
        for line in args.env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("TRAIN_SYNC_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

    if not token:
        raise RuntimeError("TRAIN_SYNC_TOKEN missing (set in sync/.env or --token)")

    while True:
        payload = parse_progress(args.log, args.eval_log)
        try:
            res = push_once(args.url, token, payload)
            print(f"[sync] step={payload['step']}/{payload['max_steps']} loss={payload['loss']} -> {res}")
        except Exception as exc:
            print(f"[sync-warn] {exc}")
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
