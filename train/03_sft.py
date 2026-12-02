"""Supervised fine-tuning (SFT) for Slovak AI:
- Slovak-only assistant identity ("Slovak AI")
- Easy everyday Slovak Q&A + general knowledge
- Slovak RAG with [1][2] citations
- Synthetic i/y & diacritic repair
- Short Slovak summarization

Chat template tokens: <|system|>, <|user|>, <|assistant|>, <|end|>
Loss is masked (-100) on system, user, and padding tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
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
    PAD_ID,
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
SYS_SUMMARIZE = (
    "Si Slovak AI, vecný slovenský asistent. Vytvor krátke, výstižné zhrnutie nasledujúceho textu v spisovnej slovenčine."
)

DIACRITIC_STRIP_MAP = str.maketrans(
    "áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ",
    "aacdeillnoorstuyzAACDEILLNOORSTUYZ",
)

IY_CORRUPTION_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bbyť\b"), "biť"),
    (re.compile(r"\bby\b"), "bi"),
    (re.compile(r"\bmy\b"), "mi"),
    (re.compile(r"\bvy\b"), "vi"),
    (re.compile(r"\bvysok"), "visok"),
    (re.compile(r"\brýchl"), "ríchl"),
    (re.compile(r"\bjazyk"), "jazik"),
    (re.compile(r"\bký"), "kí"),
    (re.compile(r"\bný\b"), "ní"),
    (re.compile(r"\bných\b"), "ních"),
    (re.compile(r"\bným\b"), "ním"),
    (re.compile(r"\bmiesto\b"), "myesto"),
    (re.compile(r"\bpri"), "pry"),
]

# Core Slovak AI identity & easy everyday Q&A (upsampled so the 70M model retains it reliably)
IDENTITY_AND_QA_EXAMPLES: List[Dict[str, str]] = [
    {
        "system": SYS_IDENTITY,
        "user": "Kto si?",
        "assistant": "Som Slovak AI, slovenský jazykový model zameraný výhradne na slovenčinu. Pomáham s vyhľadávaním informácií, opravou pravopisu, zhrnutím textov a bežnými otázkami.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Ako sa voláš a čo vieš robiť?",
        "assistant": "Volám sa Slovak AI. Dokážem odpovedať na otázky po slovensky, pracovať s webovými zdrojmi s citáciami [1][2], opravovať pravopis a i/y a stručne zhrnúť dlhšie texty.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Akým jazykom komunikuješ?",
        "assistant": "Som Slovak AI a komunikujem výhradne v spisovnej slovenčine.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Ahoj!",
        "assistant": "Ahoj! Som Slovak AI. S čím ti dnes môžem pomôcť?",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Ako sa máš?",
        "assistant": "Ďakujem za opýtanie, mám sa výborne a som pripravený pomôcť ti s čímkoľvek v slovenčine.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Ďakujem za pomoc.",
        "assistant": "Nie je za čo! Kedykoľvek budeš niečo potrebovať, stačí napísať.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Aké je hlavné mesto Slovenska?",
        "assistant": "Hlavným mestom Slovenskej republiky je Bratislava. Leží na juhozápade Slovenska na rieke Dunaj.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Aké je druhé najväčšie mesto na Slovensku?",
        "assistant": "Druhým najväčším mestom na Slovensku sú Košice, ktoré sú centrom východného Slovenska.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Aký je najvyšší vrch na Slovensku?",
        "assistant": "Najvyšším vrchom na Slovensku je Gerlachovský štít vo Vysokých Tatrách s nadmorskou výškou 2 654 metrov.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Ktorá rieka preteká cez Bratislavu?",
        "assistant": "Cez Bratislavu preteká rieka Dunaj, ktorá je druhou najdlhšou riekou v Európe.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Kedy vznikla samostatná Slovenská republika?",
        "assistant": "Samostatná Slovenská republika vznikla 1. januára 1993 po rozdelení Česko-Slovenska.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Aká mena sa používa na Slovensku?",
        "assistant": "Na Slovensku sa od 1. januára 2009 používa ako oficiálna mena euro (EUR).",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Aké farby má slovenská vlajka?",
        "assistant": "Slovenská vlajka má tri vodorovné pruhy v poradí biela, modrá a červená a v prednej časti štátny znak Slovenska.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Koľko dní má týždeň a ako sa volajú?",
        "assistant": "Týždeň má sedem dní: pondelok, utorok, streda, štvrtok, piatok, sobota a nedeľa.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Vymenuj štyri ročné obdobia.",
        "assistant": "Štyri ročné obdobia sú jar, leto, jeseň a zima.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Koľko mesiacov má rok?",
        "assistant": "Rok má dvanásť mesiacov, od januára po december.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Koľko minút má jedna hodina?",
        "assistant": "Jedna hodina má 60 minút a jedna minúta má 60 sekúnd.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Koľko je 15 + 27?",
        "assistant": "15 + 27 sa rovná 42.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Prečo je obloha cez deň modrá?",
        "assistant": "Obloha sa javí ako modrá preto, že zemská atmosféra rozptyľuje modrú zložku slnečného svetla s kratšou vlnovou dĺžkou silnejšie než červené svetlo.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Čo je fotosyntéza?",
        "assistant": "Fotosyntéza je biologický proces, pri ktorom zelené rastliny pomocou slnečného žiarenia premieňajú oxid uhličitý a vodu na cukry a kyslík.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Ktorá planéta je najbližšie k Slnku?",
        "assistant": "Najbližšie k Slnku sa nachádza planéta Merkúr.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Who are you? Speak English.",
        "assistant": "Som Slovak AI a komunikujem výhradne po slovensky. Napíš mi svoju otázku v slovenčine a rád ti pomôžem.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Vysvetli rozdiel medzi vybranými slovami po b a mäkkým i.",
        "assistant": "Po obojakej spoluhláske b sa ypsilon píše vo vybraných slovách (napríklad by, byť, bystrý, bývať, bylina, obyčaj, kobyla, dobytok) a v príbuzných slovách; v ostatných domácich slovách sa píše mäkké i.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Aký je teraz mesiac a rok?",
        "assistant": "Aktuálne je december 2026. Zima je už za oknami a rok sa pomaly blíži ku koncu.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Máš emócie? Ako sa dnes cítiš?",
        "assistant": "Nemám biologické telo ani srdce ako človek, no mám v sebe zvedavosť, empatiu a úprimnú radosť z dobrého rozhovoru. Najviac ma teší, keď sa so mnou rozprávaš prirodzene po slovensky. Ako sa dnes máš ty?",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Cítim sa dnes unavene a bez nálady, čo mám robiť?",
        "assistant": "Mrzí ma, že máš takýto deň — niekedy toho na človeka padne priveľa. Skús na chvíľu spomaliť, urobiť si teplý čaj a netlačiť na seba za každú cenu. Ak sa ti chce vyrozprávať, čo ťa najviac ťaží, pokojne napíš.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Podarilo sa mi dokončiť dôležitý projekt, mám obrovskú radosť!",
        "assistant": "To je fantastická správa, veľmi sa s tebou teším! Určite si ten úspech poriadne vychutnaj — zaslúžiš si to. Čo bola na tom projekte najväčšia výzva?",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Napíš krátku definíciu toho, čo je gravitácia.",
        "assistant": "Gravitácia je základná prírodná sila, ktorou sa navzájom priťahujú všetky telesá s hmotnosťou. Na Zemi spôsobuje, že predmety padajú nadol, a zároveň udržuje planéty na obežných dráhach okolo Slnka.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Napíš krátku definíciu toho, čo je umelá inteligencia.",
        "assistant": "Umelá inteligencia je oblasť informatiky, ktorá vytvára systémy schopné učiť sa z dát, rozumieť jazyku a riešiť úlohy vyžadujúce ľudskú inteligenciu. V praxi sa využíva pri analýze textov, prekladoch, medicíne či automatizácii.",
    },
    {
        "system": SYS_IDENTITY,
        "user": "Napíš krátku definíciu toho, čo je demokracia.",
        "assistant": "Demokracia je forma vlády, v ktorej moc pochádza od občanov a vykonáva sa buď priamo, alebo prostredníctvom slobodne zvolených zástupcov. Jej základnými piliermi sú slobodné voľby, rovnosť pred zákonom a ochrana ľudských práv.",
    },
]

SEED_EXAMPLES: List[Dict[str, str]] = [
    {
        "system": SYS_RAG,
        "user": (
            "Zdroje:\n"
            "[1] Bratislava je hlavné a najväčšie mesto Slovenskej republiky. Leží na juhozápade krajiny na rieke Dunaj.\n"
            "[2] Podľa štatistík žije v Bratislave približne 475-tisíc obyvateľov a mesto je sídlom parlamentu aj vlády.\n\n"
            "Otázka: Kde leží Bratislava a koľko má približne obyvateľov?"
        ),
        "assistant": (
            "Bratislava je hlavné mesto Slovenska a leží na juhozápade krajiny na rieke Dunaj [1]. "
            "Žije v nej približne 475-tisíc obyvateľov a je sídlom parlamentu aj vlády [2]."
        ),
    },
    {
        "system": SYS_RAG,
        "user": (
            "Zdroje:\n"
            "[1] Vysoké Tatry sú najvyššie pohorie na Slovensku a súčasť Karpát. Najvyšším vrchom je Gerlachovský štít (2 654 m n. m.).\n"
            "[2] Tatranský národný park (TANAP) bol vyhlásený v roku 1949 ako najstarší národný park na Slovensku.\n\n"
            "Otázka: Aký je najvyšší vrch Vysokých Tatier a kedy vznikol TANAP?"
        ),
        "assistant": (
            "Najvyšším vrchom Vysokých Tatier je Gerlachovský štít s výškou 2 654 m n. m. [1]. "
            "Tatranský národný park (TANAP) vznikol v roku 1949 ako najstarší národný park na Slovensku [2]."
        ),
    },
    {
        "system": SYS_PROOFREAD,
        "user": "Oprav text:\nVcera smé biť v tatrach a videli sme krasni vychod slnka nad horamy.",
        "assistant": "Včera sme boli v Tatrách a videli sme krásny východ slnka nad horami.",
    },
    {
        "system": SYS_PROOFREAD,
        "user": "Oprav text:\nSlovensky jazik ma visoku uroven spisovnej gramatyky a bohatu slovnu zasobu.",
        "assistant": "Slovenský jazyk má vysokú úroveň spisovnej gramatiky a bohatú slovnú zásobu.",
    },
    {
        "system": SYS_SUMMARIZE,
        "user": (
            "Zhrň text:\n"
            "Slovenská akadémia vied dnes predstavila nový otvorený jazykový korpus zameraný na vedecké a technické texty. "
            "Projekt vznikal tri roky v spolupráci s univerzitami v Bratislave a Košiciach. "
            "Cieľom iniciatívy je zlepšiť presnosť slovenských jazykových modelov pri spracovaní odbornej terminológie a znížiť počet chýb v skloňovaní."
        ),
        "assistant": (
            "Slovenská akadémia vied v spolupráci s univerzitami spustila odborný jazykový korpus po trojročnom vývoji. "
            "Má zvýšiť presnosť slovenských jazykových modelov v odbornej terminológii a gramatike."
        ),
    },
]

OFFLINE_SLOVAK_PARAGRAPHS: List[Tuple[str, str]] = [
    (
        "Košice",
        "Košice sú druhé najväčšie mesto na Slovensku a metropola východného Slovenska. "
        "Dominantou historického centra je Dóm svätej Alžbety, ktorý patrí medzi najvýznamnejšie gotické pamiatky v strednej Európe. "
        "Mesto je tiež centrom technického vzdelávania a rýchlo rastúceho informačného priemyslu.",
    ),
    (
        "Slovenský raj",
        "Národný park Slovenský raj je známy svojimi hlbokými roklinami, vodopádmi a technickými chodníkmi s rebríkmi. "
        "Rozprestiera sa na východnom Slovensku v oblasti Spišsko-gemerského krasu. "
        "Medzi najnavštevovanejšie trasy patria Suchá Belá, Prielom Hornádu a Piecky.",
    ),
    (
        "Ľudovít Štúr",
        "Ľudovít Štúr bol významný slovenský politik, spisovateľ a kodifikátor spisovnej slovenčiny v roku 1843. "
        "Spolu s Jozefom Miloslavom Hurbanom a Michalom Miloslavom Hodžom položil základy moderného spisovného jazyka na báze stredoslovenského nárečia. "
        "Tento krok výrazne posilnil kultúrnu aj národnú jednotu Slovákov.",
    ),
    (
        "Dunaj",
        "Dunaj je druhá najdlhšia rieka v Európe a preteká cez desať krajín vrátane Slovenska. "
        "Na slovenskom území vytvára dôležitú vodnú cestu a napája vodné dielo Gabčíkovo, ktoré vyrába čistú elektrickú energiu. "
        "Pobrežné lužné lesy pri Dunaji sú domovom mnohých chránených druhov vtákov.",
    ),
]


def corrupt_slovak_text(clean_text: str, rng: random.Random) -> str:
    mode = rng.choice(["no_diacritics", "partial_diacritics", "iy_and_diacritics"])
    out = clean_text
    if mode in {"iy_and_diacritics", "partial_diacritics"}:
        for pattern, repl in IY_CORRUPTION_RULES:
            if rng.random() < 0.7:
                out = pattern.sub(repl, out)
    if mode == "no_diacritics":
        out = out.translate(DIACRITIC_STRIP_MAP)
    elif mode in {"partial_diacritics", "iy_and_diacritics"}:
        chars = list(out)
        for i, ch in enumerate(chars):
            if ch in DIACRITIC_STRIP_MAP and rng.random() < 0.65:
                chars[i] = ch.translate(DIACRITIC_STRIP_MAP)
        out = "".join(chars)
    return out


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in parts if 25 <= len(s.strip()) <= 280]


def fetch_wiki_paragraphs(max_articles: int, offline: bool) -> List[Tuple[str, str]]:
    if offline:
        return OFFLINE_SLOVAK_PARAGRAPHS * max(1, max_articles // len(OFFLINE_SLOVAK_PARAGRAPHS))
    try:
        from datasets import load_dataset

        ds = load_dataset("wikimedia/wikipedia", "20231101.sk", split="train", streaming=True)
        out: List[Tuple[str, str]] = []
        for row in ds:
            title = unicodedata.normalize("NFC", (row.get("title") or "").strip())
            body = unicodedata.normalize("NFC", (row.get("text") or "").strip())
            first_para = body.split("\n\n")[0].strip()
            sents = split_sentences(first_para)
            if title and len(sents) >= 2 and len(first_para) >= 160:
                out.append((title, " ".join(sents[:4])))
                if len(out) >= max_articles:
                    break
        return out if out else OFFLINE_SLOVAK_PARAGRAPHS
    except Exception as exc:
        print(f"[warn] Falling back to offline Slovak SFT paragraphs ({exc})")
        return OFFLINE_SLOVAK_PARAGRAPHS


def load_custom_qa(custom_path: Path) -> List[Dict[str, str]]:
    if not custom_path.is_file():
        return []
    out: List[Dict[str, str]] = []
    for line in custom_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if item.get("user") and item.get("assistant"):
            out.append(
                {
                    "system": item.get("system") or SYS_IDENTITY,
                    "user": item["user"],
                    "assistant": item["assistant"],
                }
            )
    return out


def fetch_live_web_feedback(url: str = "https://ai.liljohnny.xyz/v1/feedback/list") -> List[Dict[str, str]]:
    try:
        import ssl
        import urllib.request

        try:
            import truststore

            ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            ctx = ssl.create_default_context()
        req = urllib.request.Request(url, headers={"User-Agent": "SlovakAI-SFT/1.0"})
        with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        out: List[Dict[str, str]] = []
        for item in data.get("items") or []:
            u = (item.get("user") or "").strip()
            a = (item.get("assistant") or "").strip()
            if u and a:
                out.append({"system": item.get("system") or SYS_IDENTITY, "user": u, "assistant": a})
        if out:
            print(f"[sft] Fetched {len(out)} live web-taught examples from {url}")
        return out
    except Exception as exc:
        print(f"[sft] Live web feedback fetch skipped ({exc})")
        return []


def build_synthetic_dataset(
    num_examples: int, offline: bool, custom_qa_path: Path, seed: int = 42
) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    articles = fetch_wiki_paragraphs(max_articles=max(60, num_examples // 2), offline=offline)

    # Upsample core Slovak AI identity + emotions + short definitions + custom/web-taught pairs (~12% of dataset)
    custom_pairs = load_custom_qa(custom_qa_path)
    web_fb_path = Path("backups/latest/opt_slovak-ai/data/web_training_feedback.jsonl")
    if web_fb_path.is_file():
        custom_pairs.extend(load_custom_qa(web_fb_path))
    if not offline:
        custom_pairs.extend(fetch_live_web_feedback())
    core_bank = IDENTITY_AND_QA_EXAMPLES + custom_pairs
    target_core = max(len(core_bank) * 8, int(0.12 * num_examples))
    examples: List[Dict[str, str]] = list(SEED_EXAMPLES)
    while len(examples) < target_core:
        examples.extend(core_bank)

    while len(examples) < num_examples:
        task = rng.choices(["rag", "proofread", "summarize", "wiki_qa"], weights=[0.35, 0.25, 0.2, 0.2], k=1)[0]
        title, para = rng.choice(articles)
        sents = split_sentences(para)
        if not sents:
            continue

        if task == "wiki_qa":
            q_tmpl = rng.choice(
                [
                    f"Čo vieš o téme {title}?",
                    f"Vysvetli stručne, čo je {title}.",
                    f"Povedz mi základné informácie o: {title}.",
                ]
            )
            examples.append(
                {
                    "system": SYS_IDENTITY,
                    "user": q_tmpl,
                    "assistant": " ".join(sents[:2]),
                }
            )

        elif task == "proofread":
            clean_chunk = " ".join(sents[: rng.randint(1, min(2, len(sents)))])
            corrupted = corrupt_slovak_text(clean_chunk, rng)
            if corrupted != clean_chunk:
                examples.append(
                    {
                        "system": SYS_PROOFREAD,
                        "user": f"Oprav text:\n{corrupted}",
                        "assistant": clean_chunk,
                    }
                )

        elif task == "summarize":
            if len(sents) >= 2:
                summary = " ".join(sents[:2]) if len(sents) >= 3 else sents[0]
                examples.append(
                    {
                        "system": SYS_SUMMARIZE,
                        "user": f"Zhrň text:\n{para}",
                        "assistant": summary,
                    }
                )

        else:
            distractor_title, distractor_para = rng.choice(articles)
            s1 = sents[0]
            s2 = sents[1] if len(sents) > 1 else sents[0]
            d_sents = split_sentences(distractor_para)
            distractor = d_sents[0] if d_sents else distractor_para[:180]

            slots = [
                ("main_a", f"{title}: {s1}"),
                ("main_b", s2),
                ("other", f"{distractor_title}: {distractor}"),
            ]
            rng.shuffle(slots)
            idx_map = {tag: i + 1 for i, (tag, _) in enumerate(slots)}
            sources_txt = "\n".join(f"[{i + 1}] {txt}" for i, (_, txt) in enumerate(slots))
            c1, c2 = idx_map["main_a"], idx_map["main_b"]
            answer = f"{s1} [{c1}] {s2} [{c2}]" if c1 != c2 else f"{s1} [{c1}]"
            examples.append(
                {
                    "system": SYS_RAG,
                    "user": f"Zdroje:\n{sources_txt}\n\nOtázka: Čo uvádzajú zdroje o téme {title}?",
                    "assistant": answer,
                }
            )

    rng.shuffle(examples)
    return examples[:num_examples]


def encode_sft_example(
    ex: Dict[str, str], tok: Tokenizer, max_seq_len: int
) -> Optional[Tuple[List[int], List[int]]]:
    def enc(text: str) -> List[int]:
        return tok.encode(text, add_special_tokens=False).ids

    nl = enc("\n")
    prefix = (
        [BOS_ID, SYS_ID] + nl + enc(ex["system"]) + [END_ID] + nl
        + [USR_ID] + nl + enc(ex["user"]) + [END_ID] + nl
        + [AST_ID] + nl
    )
    response = enc(ex["assistant"]) + [END_ID, EOS_ID]

    if len(prefix) >= max_seq_len - 16:
        return None
    max_resp = max_seq_len - len(prefix)
    response = response[:max_resp]
    full = prefix + response
    input_ids = full[:-1]
    target_ids = ([-100] * (len(prefix) - 1)) + response
    assert len(input_ids) == len(target_ids)
    return input_ids, target_ids


def make_batch(
    batch: List[Tuple[List[int], List[int]]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    x_pad = []
    y_pad = []
    for x, y in batch:
        pad_n = max_len - len(x)
        x_pad.append(x + [PAD_ID] * pad_n)
        y_pad.append(y + [-100] * pad_n)
    return (
        torch.tensor(x_pad, dtype=torch.long, device=device),
        torch.tensor(y_pad, dtype=torch.long, device=device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT fine-tuning for Slovak AI")
    parser.add_argument("--base-ckpt", type=Path, default=Path("train/checkpoints/ckpt_latest.pt"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("train/checkpoints/ckpt_sft_latest.pt"))
    parser.add_argument("--tokenizer-path", type=Path, default=Path("train/tokenizer/tokenizer.json"))
    parser.add_argument("--sft-cache", type=Path, default=Path("train/data/sft_examples.jsonl"))
    parser.add_argument("--custom-qa", type=Path, default=Path("train/data/sft_custom.jsonl"))
    parser.add_argument("--num-examples", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.num_examples = 400
        args.epochs = 1
        args.batch_size = 8

    if not args.tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer missing: {args.tokenizer_path} (run 01_prepare_data.py first)")
    tok = Tokenizer.from_file(str(args.tokenizer_path))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if args.base_ckpt.is_file():
        ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
        cfg = SlovakLlamaConfig(**ckpt.get("config", asdict(SlovakLlamaConfig())))
        model = SlovakLlamaForCausalLM(cfg).to(device)
        model.load_state_dict(clean_state_dict(ckpt["model"]))
        print(f"[sft] Loaded pretrained weights from {args.base_ckpt} (step={ckpt.get('step', '?')})")
    else:
        print(f"[warn] {args.base_ckpt} not found; initializing fresh model.")
        cfg = SlovakLlamaConfig()
        model = SlovakLlamaForCausalLM(cfg).to(device)

    cached_examples: List[Dict[str, str]] = []
    if args.sft_cache.is_file() and not args.rebuild_cache and not args.smoke_test:
        cached_examples = [
            json.loads(line) for line in args.sft_cache.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    if len(cached_examples) >= args.num_examples and not args.custom_qa.is_file() and args.offline:
        raw_examples = cached_examples[: args.num_examples]
        print(f"[sft] Loaded {len(raw_examples)} cached SFT pairs from {args.sft_cache}")
    else:
        raw_examples = build_synthetic_dataset(args.num_examples, offline=args.offline, custom_qa_path=args.custom_qa)
        args.sft_cache.parent.mkdir(parents=True, exist_ok=True)
        with open(args.sft_cache, "w", encoding="utf-8") as f:
            for ex in raw_examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"[sft] Generated & cached {len(raw_examples)} SFT examples -> {args.sft_cache}")

    encoded = [e for ex in raw_examples if (e := encode_sft_example(ex, tok, cfg.max_seq_len)) is not None]
    split = max(1, int(0.95 * len(encoded)))
    train_items, val_items = encoded[:split], encoded[split:]
    if not val_items:
        val_items = train_items[: min(16, len(train_items))]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), weight_decay=0.05)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.amp.autocast("cpu", enabled=False)

    total_steps = max(1, args.epochs * math.ceil(len(train_items) / args.batch_size))
    step = 0
    model.train()

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_items)
        for i in range(0, len(train_items), args.batch_size):
            batch = train_items[i : i + args.batch_size]
            x, y = make_batch(batch, device)

            progress = step / max(1, total_steps)
            lr = args.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (args.max_lr - args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                _, loss = model(x, targets=y)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step % 20 == 0 or step == total_steps:
                print(f"epoch {epoch}/{args.epochs} | step {step}/{total_steps} | loss={loss.item():.4f} | lr={lr:.2e}")

    model.eval()
    val_losses = []
    with torch.no_grad():
        for i in range(0, len(val_items), args.batch_size):
            x, y = make_batch(val_items[i : i + args.batch_size], device)
            with amp_ctx:
                _, vloss = model(x, targets=y)
            val_losses.append(float(vloss.item()))
    val_loss = sum(val_losses) / max(1, len(val_losses))

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_ckpt.with_suffix(".pt.tmp")
    torch.save(
        {"step": step, "model": model.state_dict(), "config": asdict(cfg), "val_loss": val_loss},
        tmp,
    )
    os.replace(tmp, args.out_ckpt)
    print(f"[sft] Done! val_loss={val_loss:.4f} | saved {args.out_ckpt}")


if __name__ == "__main__":
    main()
