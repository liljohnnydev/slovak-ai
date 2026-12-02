"""Prepare Slovak pretraining corpus & 12,288-vocab BPE tokenizer (uint16 shards).

Streams Slovak Wikipedia + filtered ivykopal/fineweb2-slovak, applies NFC
normalization and strict Slovak diacritic / spisovná slovenčina filtering,
trains a byte-fallback BPE tokenizer, and writes train.bin / val.bin.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
import zlib
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from model import BOS_ID, EOS_ID, PAD_ID, UNK_ID

SPECIAL_TOKENS = [
    "<pad>",
    "<s>",
    "</s>",
    "<unk>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]

SLOVAK_DIACRITICS = set("áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ")
CZECH_ONLY_CHARS = set("řŘěĚůŮ")
CZECH_STOPWORDS = {
    "jsou", "protože", "který", "která", "které", "kteří", "může", "můžete",
    "velmi", "když", "také", "pouze", "některé", "česká", "české", "český",
    "však", "ještě", "při", "být", "měl", "měla", "měli", "není", "neboť",
}
SLOVAK_CORE_WORDS = {
    "a", "v", "vo", "na", "sa", "si", "je", "sú", "pre", "do", "z", "zo",
    "ktorý", "ktorá", "ktoré", "ktorí", "pretože", "alebo", "tiež", "môže",
    "veľmi", "keď", "ako", "že", "pri", "po", "od", "slovensko", "bol", "bola",
}
BOILERPLATE_RE = re.compile(
    r"(cookies?|gdpr|javascript|prihlásiť sa|všetky práva vyhradené|404 not found|lorem ipsum)",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
MULTI_WS_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")


def normalize_slovak_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = MULTI_WS_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def is_clean_slovak(text: str, min_chars: int = 180) -> Tuple[bool, str]:
    """Strict Slovak orthography, diacritic density, and Czech/spam filter."""
    if len(text) < min_chars or len(text) > 120_000:
        return False, "length"

    if BOILERPLATE_RE.search(text[:600]):
        return False, "boilerplate"

    # Reject repeated-character noise (e.g., "aaaaaa" or "------")
    if re.search(r"(.)\1{9,}", text):
        return False, "repeat_chars"

    words = WORD_RE.findall(text)
    if len(words) < 28:
        return False, "few_words"

    avg_word_len = sum(len(w) for w in words) / len(words)
    if avg_word_len < 3.2 or avg_word_len > 11.5:
        return False, "avg_word_len"

    alpha_chars = [ch for ch in text if ch.isalpha()]
    total_alpha = len(alpha_chars)
    if total_alpha < 120:
        return False, "few_alpha"

    # Must be predominantly Latin script
    latin_alpha = sum(1 for ch in alpha_chars if "LATIN" in unicodedata.name(ch, ""))
    if latin_alpha / total_alpha < 0.94:
        return False, "non_latin"

    # Uppercase spam / all-caps check
    upper_count = sum(1 for ch in alpha_chars if ch.isupper())
    if upper_count / total_alpha > 0.32:
        return False, "uppercase"

    # Digit / table dump check
    digit_count = sum(1 for ch in text if ch.isdigit())
    if digit_count / len(text) > 0.14:
        return False, "digits"

    # Strict Slovak diacritic density (rejects diacritic-less slang / bad OCR)
    diacritic_count = sum(1 for ch in alpha_chars if ch in SLOVAK_DIACRITICS)
    if diacritic_count / total_alpha < 0.035:
        return False, "low_diacritics"

    # Reject Czech-specific glyphs (ř, ě, ů)
    czech_chars = sum(1 for ch in alpha_chars if ch in CZECH_ONLY_CHARS)
    if (len(text) < 600 and czech_chars > 0) or (czech_chars / total_alpha > 0.0015):
        return False, "czech_chars"

    # Reject foreign/un-Slovak q/w/x density
    qwx_count = sum(1 for ch in alpha_chars if ch.lower() in {"q", "w", "x"})
    if qwx_count / total_alpha > 0.025:
        return False, "qwx"

    lower_words = [w.lower() for w in words]
    word_set = set(lower_words)

    # Check Czech lexical contamination vs Slovak grammatical anchors
    cz_hits = sum(1 for w in lower_words[:300] if w in CZECH_STOPWORDS and w not in {"však", "tiež"})
    if cz_hits >= 2:
        return False, "czech_words"

    sk_hits = len(word_set & SLOVAK_CORE_WORDS)
    if sk_hits < 3:
        return False, "no_slovak_anchors"

    return True, "ok"


def iter_slovak_wikipedia(max_docs: int) -> Iterator[str]:
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.sk", split="train", streaming=True)
    count = 0
    for row in ds:
        title = (row.get("title") or "").strip()
        body = (row.get("text") or "").strip()
        text = f"{title}\n\n{body}" if title else body
        text = normalize_slovak_text(text)
        ok, _ = is_clean_slovak(text, min_chars=180)
        if ok:
            yield text
            count += 1
            if count >= max_docs:
                break


def iter_fineweb2_slovak(max_docs: int) -> Iterator[str]:
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("ivykopal/fineweb2-slovak", split="train", streaming=True)
    count = 0
    for row in ds:
        lang = row.get("language")
        if lang and lang not in {"slk", "sk"}:
            continue
        score = row.get("language_score")
        if score is not None and float(score) < 0.85:
            continue
        bad_words = row.get("bad_words")
        if bad_words and (isinstance(bad_words, (int, float)) and bad_words > 0):
            continue

        text = normalize_slovak_text(row.get("text") or "")
        ok, _ = is_clean_slovak(text, min_chars=220)
        if ok:
            yield text
            count += 1
            if count >= max_docs:
                break


def collect_sample_corpus(wiki_docs: int, fineweb_docs: int, target_sample_docs: int) -> List[str]:
    """Collect an in-memory representative subset for training the BPE tokenizer."""
    samples: List[str] = []
    wiki_target = min(wiki_docs, target_sample_docs // 2)
    fw_target = min(fineweb_docs, target_sample_docs - wiki_target)

    print(f"[tokenizer] Streaming up to {wiki_target} Wikipedia + {fw_target} FineWeb2-Slovak docs...")
    for doc in iter_slovak_wikipedia(wiki_target):
        samples.append(doc)
    for doc in iter_fineweb2_slovak(fw_target):
        samples.append(doc)
    print(f"[tokenizer] Collected {len(samples):,} clean Slovak docs for BPE training.")
    return samples


def train_and_save_tokenizer(texts: List[str], tokenizer_dir: Path, vocab_size: int = 12288) -> Tokenizer:
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    byte_tokens = [f"<0x{i:02X}>" for i in range(256)]

    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(" ", 1, 0),
        ]
    )

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS + byte_tokens,
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))

    # Keep <0x00>..<0xFF> inside model.vocab, remove from added_tokens so decode() preserves bytes
    tok_json = json.loads(tok.to_str())
    byte_set = set(byte_tokens)
    tok_json["added_tokens"] = [
        t for t in tok_json.get("added_tokens", []) if t["content"] not in byte_set
    ]

    # Pad any leftover slots up to exact vocab_size (important on tiny smoke corpora)
    vocab: Dict[str, int] = tok_json["model"]["vocab"]
    next_id = len(vocab)
    pad_idx = 0
    while next_id < vocab_size:
        tok_name = f"<|reserved_{pad_idx}|>"
        pad_idx += 1
        if tok_name not in vocab:
            vocab[tok_name] = next_id
            next_id += 1

    tok = Tokenizer.from_str(json.dumps(tok_json, ensure_ascii=False))
    assert tok.get_vocab_size() == vocab_size, f"Expected {vocab_size}, got {tok.get_vocab_size()}"
    assert tok.token_to_id("<pad>") == PAD_ID
    assert tok.token_to_id("<s>") == BOS_ID
    assert tok.token_to_id("</s>") == EOS_ID
    assert tok.token_to_id("<unk>") == UNK_ID

    tok.save(str(tokenizer_dir / "tokenizer.json"))

    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
        "add_bos_token": True,
        "add_eos_token": False,
        "add_prefix_space": True,
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1024,
    }
    with open(tokenizer_dir / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)

    special_tokens_map = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
    }
    with open(tokenizer_dir / "special_tokens_map.json", "w", encoding="utf-8") as f:
        json.dump(special_tokens_map, f, indent=2, ensure_ascii=False)

    # Sanity check Slovak diacritics & UTF-8 byte fallback roundtrip
    probe = "Príliš žltý kôň úpenlivo ťahal ťažký náklad cez Štrbské Pleso. €100"
    dec = tok.decode(tok.encode(probe).ids)
    assert dec == probe, f"Tokenizer roundtrip mismatch: {dec!r} != {probe!r}"
    print(f"[tokenizer] Saved {vocab_size}-vocab BPE tokenizer to {tokenizer_dir}")
    return tok


def stream_to_shards(
    tok: Tokenizer,
    out_dir: Path,
    wiki_docs: int,
    fineweb_docs: int,
    val_percent: int = 1,
    batch_size: int = 512,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"

    train_tokens = 0
    val_tokens = 0
    total_docs = 0
    t0 = time.time()

    def flush_batch(batch: List[str], f_train, f_val) -> None:
        nonlocal train_tokens, val_tokens, total_docs
        if not batch:
            return
        encodings = tok.encode_batch(batch, add_special_tokens=False)
        train_buf: List[int] = []
        val_buf: List[int] = []
        for text, enc in zip(batch, encodings):
            ids = [BOS_ID] + enc.ids + [EOS_ID]
            bucket = zlib.crc32(text[:256].encode("utf-8", "ignore")) % 100
            if bucket < val_percent:
                val_buf.extend(ids)
            else:
                train_buf.extend(ids)
            total_docs += 1

        if train_buf:
            arr = np.asarray(train_buf, dtype=np.uint16)
            arr.tofile(f_train)
            train_tokens += len(train_buf)
        if val_buf:
            arr = np.asarray(val_buf, dtype=np.uint16)
            arr.tofile(f_val)
            val_tokens += len(val_buf)

    with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
        batch: List[str] = []
        for source_name, iterator in (
            ("wikimedia/wikipedia", iter_slovak_wikipedia(wiki_docs)),
            ("ivykopal/fineweb2-slovak", iter_fineweb2_slovak(fineweb_docs)),
        ):
            print(f"[shards] Streaming {source_name}...")
            for doc in iterator:
                batch.append(doc)
                if len(batch) >= batch_size:
                    flush_batch(batch, f_train, f_val)
                    batch.clear()
                    if total_docs % 5000 == 0:
                        dt = time.time() - t0
                        print(
                            f"  docs={total_docs:,} | train={train_tokens/1e6:.2f}M tok "
                            f"| val={val_tokens/1e6:.2f}M tok | {dt:.1f}s"
                        )
        flush_batch(batch, f_train, f_val)

    # Guarantee non-empty val.bin even on tiny runs
    if val_tokens == 0 and train_tokens > 2048:
        arr = np.memmap(train_path, dtype=np.uint16, mode="r")
        tail = np.array(arr[-2048:], dtype=np.uint16)
        tail.tofile(val_path)
        val_tokens = len(tail)

    stats = {
        "total_docs": total_docs,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "vocab_size": tok.get_vocab_size(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "prep_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[done] Wrote {train_path} ({train_tokens:,} tokens) and {val_path} ({val_tokens:,} tokens)")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Slovak corpus + 12,288 BPE tokenizer")
    parser.add_argument("--out-dir", type=Path, default=Path("train/data"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("train/tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=12288)
    parser.add_argument("--wiki-docs", type=int, default=180_000)
    parser.add_argument("--fineweb-docs", type=int, default=600_000)
    parser.add_argument("--tokenizer-sample-docs", type=int, default=60_000)
    parser.add_argument("--val-percent", type=int, default=1)
    parser.add_argument("--reuse-tokenizer", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fast 1-minute dataset & tokenizer smoke subset (1,500 Wiki + 1,500 FineWeb2 docs)",
    )
    args = parser.parse_args()

    if args.smoke_test:
        args.wiki_docs = 1500
        args.fineweb_docs = 1500
        args.tokenizer_sample_docs = 3000

    tok_file = args.tokenizer_dir / "tokenizer.json"
    if args.reuse_tokenizer and tok_file.is_file():
        tok = Tokenizer.from_file(str(tok_file))
        print(f"[tokenizer] Reusing existing tokenizer at {tok_file}")
    else:
        samples = collect_sample_corpus(args.wiki_docs, args.fineweb_docs, args.tokenizer_sample_docs)
        if not samples:
            raise RuntimeError("No Slovak documents collected; verify network connection and dataset access.")
        tok = train_and_save_tokenizer(samples, args.tokenizer_dir, vocab_size=args.vocab_size)

    stream_to_shards(
        tok=tok,
        out_dir=args.out_dir,
        wiki_docs=args.wiki_docs,
        fineweb_docs=args.fineweb_docs,
        val_percent=args.val_percent,
    )


if __name__ == "__main__":
    main()
