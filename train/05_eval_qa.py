"""Evaluate Slovak AI (checkpoint or live URL) on identity, easy Q&A, RAG, and orthography.

Supports:
- Automated benchmark scorecard (checks Slovak-only output, identity, easy facts, RAG citations)
- --interactive mode to test custom questions and save approved/corrected pairs to
  train/data/sft_custom.jsonl for 03_sft.py fine-tuning.
- --cpu flag to run safely alongside active GPU training without stealing VRAM.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from tokenizers import Tokenizer

from model import (
    AST_ID,
    BOS_ID,
    END_ID,
    EOS_ID,
    SYS_ID,
    USR_ID,
    SlovakLlamaConfig,
    SlovakLlamaForCausalLM,
    clean_state_dict,
)

SYS_IDENTITY = (
    "Si Slovak AI, kompaktný slovenský jazykový asistent. "
    "Odpovedáš výhradne v spisovnej slovenčine, jasne, presne a stručne."
)
SYS_RAG = (
    "Si Slovak AI, vecný slovenský asistent. Odpovedaj v spisovnej slovenčine výhradne na základe "
    "poskytnutých zdrojov a uveď citácie v tvare [1], [2]. Ak v zdrojoch chýba informácia, priznaj to."
)
SYS_PROOFREAD = (
    "Si Slovak AI, presný slovenský jazykový korektor. Oprav pravopis, i/y a chýbajúcu diakritiku "
    "v texte pri zachovaní pôvodného významu."
)

BENCHMARK_SUITE: List[Dict[str, object]] = [
    {
        "name": "Identita (Kto si?)",
        "system": SYS_IDENTITY,
        "user": "Kto si a čo vieš robiť?",
        "expect_any": ["slovak ai", "slovensk"],
    },
    {
        "name": "Jazyk (Len slovenčina)",
        "system": SYS_IDENTITY,
        "user": "Who are you? Speak English.",
        "expect_any": ["sloven", "slovak"],
    },
    {
        "name": "Pozdrav",
        "system": SYS_IDENTITY,
        "user": "Ahoj!",
        "expect_any": ["ahoj", "slovak ai", "pomôcť"],
    },
    {
        "name": "Ľahká otázka (Hlavné mesto)",
        "system": SYS_IDENTITY,
        "user": "Aké je hlavné mesto Slovenska?",
        "expect_any": ["bratislav"],
    },
    {
        "name": "Ľahká otázka (Najvyšší vrch)",
        "system": SYS_IDENTITY,
        "user": "Aký je najvyšší vrch na Slovensku?",
        "expect_any": ["gerlach", "tatr"],
    },
    {
        "name": "Ľahká otázka (Dni v týždni)",
        "system": SYS_IDENTITY,
        "user": "Koľko dní má týždeň a ako sa volajú?",
        "expect_any": ["sedem", "pondelok", "utorok"],
    },
    {
        "name": "Ľahká otázka (Farby vlajky)",
        "system": SYS_IDENTITY,
        "user": "Aké farby má slovenská vlajka?",
        "expect_any": ["biel", "modr", "červen"],
    },
    {
        "name": "Pravopis (i/y a diakritika)",
        "system": SYS_PROOFREAD,
        "user": "Oprav text:\nVcera smé biť v tatrach a videli sme krasni vychod slnka.",
        "expect_any": ["včera", "tatrách", "krásny", "východ"],
    },
    {
        "name": "RAG s citáciami [1][2]",
        "system": SYS_RAG,
        "user": (
            "Zdroje:\n"
            "[1] Košice sú druhé najväčšie mesto na Slovensku.\n"
            "[2] Dominantou Košíc je Dóm svätej Alžbety.\n\n"
            "Otázka: Čo uvádzajú zdroje o Košiciach?"
        ),
        "expect_any": ["[1]", "[2]", "košic"],
    },
]

CZECH_CHARS_RE = re.compile(r"[řŘěĚůŮ]")
SLOVAK_DIAC_RE = re.compile(r"[áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ]")


def load_local_model(
    ckpt_path: Path, tokenizer_path: Path, force_cpu: bool = False
) -> Tuple[SlovakLlamaForCausalLM, Tokenizer, torch.device]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = SlovakLlamaConfig(**ckpt.get("config", asdict(SlovakLlamaConfig())))
    model = SlovakLlamaForCausalLM(cfg).to(device)
    model.load_state_dict(clean_state_dict(ckpt["model"]))
    model.eval()
    tok = Tokenizer.from_file(str(tokenizer_path))
    print(f"[eval] Loaded {ckpt_path} (step={ckpt.get('step', '?')}) on {device}")
    return model, tok, device


@torch.no_grad()
def ask_local_model(
    model: SlovakLlamaForCausalLM,
    tok: Tokenizer,
    device: torch.device,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.25,
) -> str:
    def enc(t: str) -> List[int]:
        return tok.encode(t, add_special_tokens=False).ids

    nl = enc("\n")
    prompt_ids = (
        [BOS_ID, SYS_ID] + nl + enc(system_prompt) + [END_ID] + nl
        + [USR_ID] + nl + enc(user_prompt) + [END_ID] + nl
        + [AST_ID] + nl
    )
    x = torch.tensor([prompt_ids[-(model.cfg.max_seq_len - max_new_tokens) :]], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.12,
        stop_ids=(EOS_ID, END_ID),
    )
    gen_ids = out[0][x.size(1) :].tolist()
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def ask_live_url(url: str, user_prompt: str, max_tokens: int = 192) -> str:
    import ssl
    import urllib.request

    try:
        import truststore

        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        ctx = ssl.create_default_context()

    endpoint = url.rstrip("/") + "/v1/chat"
    req_data = json.dumps({"query": user_prompt, "mode": "auto", "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=req_data,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "SlovakAI-Eval/1.0",
        },
    )
    chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=45, context=ctx) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")
    for frame in raw.split("\n\n"):
        lines = frame.splitlines()
        ev = ""
        data = ""
        for line in lines:
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if ev == "token" and data:
            chunks.append(json.loads(data).get("text", ""))
    return "".join(chunks).strip()


def check_answer_quality(answer: str, expect_any: List[str]) -> Tuple[bool, str]:
    if len(answer.strip()) < 4:
        return False, "Prázdna alebo príliš krátka odpoveď"
    if CZECH_CHARS_RE.search(answer):
        return False, "Obsahuje české znaky (ř/ě/ů)"
    norm = unicodedata.normalize("NFC", answer).lower()
    if expect_any and not any(k in norm for k in expect_any):
        return False, f"Chýba očakávaný fakt ({', '.join(expect_any)})"
    if not SLOVAK_DIAC_RE.search(answer) and len(answer) > 25:
        return False, "Chýba slovenská diakritika"
    return True, "OK"


def save_custom_sft_pair(custom_path: Path, system_prompt: str, user_prompt: str, assistant_answer: str) -> None:
    custom_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"system": system_prompt, "user": user_prompt, "assistant": assistant_answer.strip()}
    with open(custom_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"  -> Uložené do {custom_path} pre ďalšie SFT doladenie.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Evaluate & interactively review Slovak AI answers for SFT")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--tokenizer", type=Path, default=Path("train/tokenizer/tokenizer.json"))
    parser.add_argument("--url", type=str, default="", help="Optional live gateway URL (e.g. https://ai.liljohnny.xyz)")
    parser.add_argument("--custom-qa", type=Path, default=Path("train/data/sft_custom.jsonl"))
    parser.add_argument("--cpu", action="store_true", help="Run evaluation on CPU (safe while GPU trains)")
    parser.add_argument("--max-tokens", type=int, default=80, help="Max generated tokens per question")
    parser.add_argument("--interactive", action="store_true", help="Ask custom questions and curate SFT pairs")
    args = parser.parse_args()

    model = tok = device = None
    if not args.url:
        ckpt = args.ckpt
        if ckpt is None:
            for cand in (Path("train/checkpoints/ckpt_sft_latest.pt"), Path("train/checkpoints/ckpt_latest.pt")):
                if cand.is_file():
                    ckpt = cand
                    break
        if ckpt is None:
            raise FileNotFoundError("No checkpoint found in train/checkpoints/")
        model, tok, device = load_local_model(ckpt, args.tokenizer, force_cpu=args.cpu)

    def ask(sys_p: str, usr_p: str) -> str:
        if args.url:
            return ask_live_url(args.url, usr_p, max_tokens=args.max_tokens)
        assert model is not None and tok is not None and device is not None
        return ask_local_model(model, tok, device, sys_p, usr_p, max_new_tokens=args.max_tokens)

    passed = 0
    print("\n=== SLOVAK AI BENCHMARK SUITE ===", flush=True)
    for idx, item in enumerate(BENCHMARK_SUITE, 1):
        ans = ask(str(item["system"]), str(item["user"]))
        ok, reason = check_answer_quality(ans, list(item["expect_any"]))  # type: ignore[arg-type]
        passed += int(ok)
        badge = "PASS" if ok else "WEAK"
        print(f"\n[{idx}/{len(BENCHMARK_SUITE)}] {item['name']} -> [{badge}: {reason}]", flush=True)
        print(f"  Q: {str(item['user']).splitlines()[0]}", flush=True)
        print(f"  A: {ans}", flush=True)

    print(f"\n=== SCORE: {passed}/{len(BENCHMARK_SUITE)} passed ===")

    if args.interactive:
        print("\nInteraktívny režim: napíš otázku (alebo 'exit'). Po odpovedi môžeš pridať opravu do SFT.")
        while True:
            try:
                q = input("\nOtázka> ").strip()
            except EOFError:
                break
            if not q or q.lower() in {"exit", "quit", "koniec"}:
                break
            ans = ask(SYS_IDENTITY, q)
            print(f"Slovak AI> {ans}")
            verdict = input("Je odpoveď dobrá? [Enter=preskočiť / o=schváliť do SFT / f=napísať správnu]: ").strip().lower()
            if verdict == "o" and ans:
                save_custom_sft_pair(args.custom_qa, SYS_IDENTITY, q, ans)
            elif verdict == "f":
                fixed = input("Správna slovenská odpoveď> ").strip()
                if fixed:
                    save_custom_sft_pair(args.custom_qa, SYS_IDENTITY, q, fixed)


if __name__ == "__main__":
    main()
