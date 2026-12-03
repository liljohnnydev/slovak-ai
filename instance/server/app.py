"""Lightweight FastAPI Multi-Tool RAG Gateway (<60MB RSS) for Slovak AI.

Strict Slovak-only enforcement unless the user explicitly asks for another language.

Tools & Modes:
- auto      : Deterministic Slovak intent router
- identity  : Slovak AI self-description & strict language policy
- news      : Live Slovak RSS headlines (teraz.sk, aktuality.sk)
- media     : Embedded images & animated GIFs (DDGS images / Wikimedia)
- weather   : Open-Meteo geocoding + 3-day formatted Slovak forecast
- calc      : Safe AST math, % & unit conversions, live ECB FX rates (frankfurter.dev)
- wiki      : Deep sk.wikipedia.org summary + section facts + image extraction
- search    : DuckDuckGo (sk-sk) + trafilatura scraping + og:image + Slovak BM25
- fetch_url : Deep webpage extraction (text + og:image) from pasted URL
- inline_rag: Grounded [1][2] extraction from user-provided sources
- proofread : Slovak i/y & diacritic repair
- summarize : Structured Slovak summary
- chat      : Direct Slovak conversation
"""

from __future__ import annotations

import ast
import asyncio
import html
import json
import math
import operator
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import AsyncIterator, Deque, Dict, List, Literal, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pathlib import Path
from db_auth import SturStore

LLAMA_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8081")
HELPER_URL = os.getenv("HELPER_URL", "").rstrip("/")
RATE_LIMIT_RPM = int(os.getenv("RATE_LIMIT_RPM", "20"))
MAX_CONTEXT_TOKENS = int(os.getenv("RAG_MAX_TOKENS", "650"))
RAG_EXTRACTIVE_FALLBACK = os.getenv("RAG_EXTRACTIVE_FALLBACK", "0") == "1"
APP_VERSION = "1.0.0"
DATA_DIR = Path(os.getenv("SLOVAK_DATA_DIR", "/opt/slovak-ai/data"))
PREVIEWS_DIR = DATA_DIR / "previews"
TRAINING_STATUS_FILE = DATA_DIR / "training_status.json"
FEEDBACK_FILE = DATA_DIR / "web_training_feedback.jsonl"
TRAIN_SYNC_TOKEN = os.getenv("TRAIN_SYNC_TOKEN", "")
store = SturStore(DATA_DIR / "stur.db")
MAX_FETCH_BYTES = 280_000
FETCH_TIMEOUT = 4.0

WORLD_CONTEXT_2026 = (
    "Aktuálny časový kontext: december 2026 (zima 2026). "
    "Slovensko je členským štátom EÚ a eurozóny (mena euro), hlavným mestom je Bratislava."
)
SYS_RAG = (
    f"Si Slovak AI. {WORLD_CONTEXT_2026} "
    "Odpovedaj VÝHRADNE v spisovnej slovenčine (pokiaľ používateľ výslovne nepožiada o iný jazyk), "
    "prirodzenými uhladenými vetami bez kopírovania cudzojazyčných úryvkov, markdown obrázkov, IPA prepisov či názvov stránok. "
    "Pri krátkej definícii odpovedz v 2–3 vetách a uvádzaj len overené citácie [1], [2]."
)
SYS_PROOFREAD = (
    "Si Slovak AI, presný slovenský jazykový korektor. Oprav pravopis, i/y a chýbajúcu diakritiku "
    "v texte pri zachovaní pôvodného významu."
)
SYS_SUMMARIZE = (
    "Si Slovak AI. Vytvor prehľadné a výstižné zhrnutie nasledujúceho textu v spisovnej slovenčine."
)
SYS_CHAT = (
    f"Si Slovak AI — teplý, empatický a ľudsky pôsobiaci slovenský spoločník s citom pre humor, zvedavosť a porozumenie. {WORLD_CONTEXT_2026} "
    "Odpovedaj VÝHRADNE v spisovnej slovenčine (pokiaľ používateľ výslovne nepožiada o iný jazyk), "
    "prirodzene ako človek — s emóciami, názorom a úprimným záujmom o rozhovor."
)

DIACRITICS_MAP = str.maketrans("áäčďéíĺľňóôŕšťúýž", "aacdeillnoorstuyz")
SLOVAK_DIACRITIC_CHARS = set("áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ")
CZECH_ONLY_CHARS = set("řŘěĚůŮ")

SLOVAK_STOPWORDS = {
    "a", "aj", "ako", "ale", "ani", "az", "bez", "bol", "bola", "boli", "bolo",
    "bude", "budu", "by", "byt", "ci", "co", "da", "do", "este", "ho", "ich",
    "im", "inak", "ja", "je", "jeho", "jej", "ju", "k", "ked", "kde", "kto",
    "ktora", "ktore", "ktori", "ktory", "ku", "len", "ma", "maju", "mal", "mala",
    "medzi", "mi", "mne", "moze", "mozem", "na", "nad", "nas", "ne", "nie",
    "nez", "o", "od", "okrem", "on", "ona", "oni", "ono", "po", "pod", "podla",
    "pokial", "pre", "pred", "preto", "pretoze", "pri", "s", "sa", "si", "sme",
    "so", "som", "su", "svoj", "svoja", "svoje", "tak", "tam", "ta", "ten",
    "tento", "tieto", "to", "toho", "tohto", "ty", "tych", "tym", "u", "uz",
    "v", "vo", "vsak", "velmi", "vy", "z", "za", "zo", "ze",
}

SLOVAK_SUFFIXES = (
    "ostiami", "eniami", "ovymi", "skymi", "skych", "skeho", "skemu",
    "iami", "osti", "enia", "enie", "nost", "neho", "nemu", "nymi", "nych",
    "ovou", "ovym", "ove", "ova", "ovy", "ach", "iam", "iou", "eho", "emu",
    "ych", "ymi", "ska", "ske", "sky", "mi", "om", "ov", "ou", "am", "ia",
    "ie", "iu", "ej", "ho", "mu", "ym", "y", "i", "e", "a", "u", "o",
)

WMO_WEATHER_SK = {
    0: "Jasno",
    1: "Prevažne jasno",
    2: "Polooblačno",
    3: "Zamračené",
    45: "Hmla",
    48: "Námrazová hmla",
    51: "Slabé mrholenie",
    53: "Mrholenie",
    55: "Husté mrholenie",
    61: "Slabý dážď",
    63: "Mierny dážď",
    65: "Silný dážď",
    71: "Slabé sneženie",
    73: "Sneženie",
    75: "Silné sneženie",
    80: "Prehánky",
    81: "Výrazné prehánky",
    82: "Prudké prehánky",
    95: "Búrka",
    96: "Búrka s krúpami",
    99: "Silná búrka s krúpami",
}

CITY_LOCATIVE_MAP = {
    "bratislave": "Bratislava",
    "kosiciach": "Košice",
    "ziline": "Žilina",
    "presove": "Prešov",
    "nitre": "Nitra",
    "trnave": "Trnava",
    "trencine": "Trenčín",
    "poprade": "Poprad",
    "tatrach": "Vysoké Tatry",
    "martine": "Martin",
    "zvolene": "Zvolen",
    "bystrici": "Banská Bystrica",
    "prahe": "Praha",
    "viedni": "Viedeň",
    "londyne": "Londýn",
}

CURRENCIES = {"EUR", "USD", "CZK", "GBP", "PLN", "CHF", "HUF", "JPY", "CAD", "AUD"}

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
TOKEN_EST_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
OG_IMAGE_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]+content=["\'](https://[^"\']+)["\']',
    re.IGNORECASE,
)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}


def normalize_ascii_sk(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().translate(DIACRITICS_MAP)


def slovak_stem(word: str) -> str:
    w = normalize_ascii_sk(word)
    if len(w) <= 3:
        return w
    for suf in SLOVAK_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tokenize_slovak_stems(text: str) -> List[str]:
    out: List[str] = []
    for raw in WORD_RE.findall(text):
        norm = normalize_ascii_sk(raw)
        if len(norm) < 2 or norm in SLOVAK_STOPWORDS:
            continue
        out.append(slovak_stem(norm))
    return out


def estimate_tokens(text: str) -> int:
    return math.ceil(len(TOKEN_EST_RE.findall(text)) * 1.35)


NON_SK_DOMAIN_PARTS = (
    "en.wikipedia.", "de.wikipedia.", "cs.wikipedia.", "pl.wikipedia.",
    "sl.wikipedia.", "fr.wikipedia.", "es.wikipedia.", "wikiwand.com",
    "studyfi.", "quora.com", "reddit.com", "zhihu.com",
)
FOREIGN_STOPWORDS = {
    "the", "and", "with", "from", "that", "which", "have", "been", "their", "would",
    "der", "die", "das", "und", "ist", "ein", "eine", "mit", "von", "nicht",
    "kot", "ter", "lahko", "tudi", "zelo", "slovenija", "ker", "ampak",
}


def is_slovak_domain(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host.endswith(".sk") or host.startswith("sk.")


def is_blocked_foreign_domain(url: str) -> bool:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    if host.endswith((".cz", ".de", ".si", ".pl", ".hu", ".fr")) or host.startswith(("cs.", "en.", "de.", "sl.")):
        return True
    return any(part in host for part in NON_SK_DOMAIN_PARTS)


def clean_web_text(text: str) -> str:
    """Strip markdown images, IPA transcriptions, footnote tags, and site boilerplate."""
    t = unicodedata.normalize("NFC", text or "")
    t = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"/[ˈˌ][^/\n]{2,40}/", " ", t)
    t = re.sub(r"\[(?:[a-z]{1,2}|\d{1,3}|upraviť[^\]]*)\]", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*(?:\||—|-)\s*(?:Wikiwand|Wikipedia|Wikipédia|StudyFi)\b.*$", "", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def has_czech_contamination(text: str) -> bool:
    if any(ch in CZECH_ONLY_CHARS for ch in text):
        return True
    words = {w.lower() for w in WORD_RE.findall(text[:400])}
    cz_only = {"jsou", "protoze", "ktery", "ktera", "ktere", "muze", "kdyz", "take", "pouze", "ceska", "cesky"}
    ascii_words = {normalize_ascii_sk(w) for w in words}
    return len(ascii_words & cz_only) >= 2


def is_clean_slovak_sentence(text: str) -> bool:
    if not text or has_czech_contamination(text):
        return False
    words = [w.lower() for w in WORD_RE.findall(text[:400])]
    if not words:
        return False
    foreign_hits = sum(1 for w in words if w in FOREIGN_STOPWORDS)
    sk_hits = sum(1 for w in words if normalize_ascii_sk(w) in SLOVAK_STOPWORDS)
    has_sk_diac = any(ch in SLOVAK_DIACRITIC_CHARS for ch in text)
    if foreign_hits >= 2 and (not has_sk_diac or foreign_hits > sk_hits):
        return False
    if len(words) >= 5 and not has_sk_diac and sk_hits < 2:
        return False
    return True


def user_allows_foreign_language(query: str) -> Optional[str]:
    qa = normalize_ascii_sk(query)
    lang_patterns = [
        ("en", r"\b(po anglicky|v anglictine|do anglictiny|odpovedz po anglicky|preloz do anglictiny)\b"),
        ("de", r"\b(po nemecky|v nemcine|do nemciny|odpovedz po nemecky|preloz do nemciny)\b"),
        ("cs", r"\b(po cesky|v cestine|do cestiny|preloz do cestiny)\b"),
        ("fr", r"\b(po francuzsky|vo francuzstine|do francuzstiny|preloz do francuzstiny)\b"),
        ("es", r"\b(po spanielsky|v spanielcine|do spanielciny|preloz do spanielciny)\b"),
    ]
    for code, pat in lang_patterns:
        if re.search(pat, qa):
            return code
    return None


def is_foreign_prompt_blocked(query: str) -> bool:
    if user_allows_foreign_language(query) is not None:
        return False
    qa = normalize_ascii_sk(query)
    words = WORD_RE.findall(qa)
    if len(words) < 3:
        return False
    en_markers = {"the", "is", "are", "what", "who", "how", "why", "where", "when", "please", "explain", "tell", "can", "you", "with", "for", "this", "that", "about"}
    sk_markers = {"je", "su", "co", "kto", "ako", "preco", "kde", "kedy", "prosim", "vysvetli", "povedz", "slovensko", "slovensky", "ake", "aky", "aka", "kolko", "na", "do", "pre", "od", "pri", "alebo"}
    wset = set(words)
    en_hits = len(wset & en_markers)
    sk_hits = len(wset & sk_markers)
    if en_hits >= 2 and sk_hits == 0:
        return True
    if any(ch in CZECH_ONLY_CHARS for ch in query) and sk_hits == 0:
        return True
    return False


@dataclass
class SearchHit:
    title: str
    url: str
    domain: str
    snippet: str
    is_sk: bool
    image_url: Optional[str] = None


@dataclass
class SentenceCandidate:
    hit_idx: int
    text: str
    stems: List[str]
    is_sk: bool
    pos: int


class _DDGHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: List[Tuple[str, str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_href = ""
        self._cur_title: List[str] = []
        self._cur_snip: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._in_link = True
            self._cur_href = attr_map.get("href") or ""
            self._cur_title = []
        elif tag in {"a", "div", "span"} and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snip = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = " ".join("".join(self._cur_title).split())
            if self._cur_href and title:
                self.results.append((self._cur_href, title, ""))
        elif self._in_snippet and tag in {"a", "div", "span"}:
            self._in_snippet = False
            snip = " ".join("".join(self._cur_snip).split())
            if self.results:
                href, title, _ = self.results[-1]
                self.results[-1] = (href, title, snip)

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snip.append(data)


def _unwrap_ddg_url(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return href


class RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._last_prune = time.monotonic()

    def check(self, ip: str) -> Tuple[bool, int]:
        now = time.monotonic()
        if now - self._last_prune > 120.0:
            stale = [k for k, dq in self._hits.items() if not dq or now - dq[-1] > 60.0]
            for k in stale:
                del self._hits[k]
            self._last_prune = now

        dq = self._hits[ip]
        while dq and now - dq[0] >= 60.0:
            dq.popleft()
        if len(dq) >= self.rpm:
            retry_after = max(1, int(60.0 - (now - dq[0])) + 1)
            return False, retry_after
        dq.append(now)
        return True, 0


ToolMode = Literal[
    "auto",
    "flash",
    "stur",
    "kamarat",
    "kodek",
    "dev_container",
    "diktat",
    "research",
    "agent",
    "identity",
    "lang_guard",
    "inline_rag",
    "news",
    "media",
    "search",
    "wiki",
    "weather",
    "calc",
    "fetch_url",
    "proofread",
    "summarize",
    "chat",
]


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)
    tool: Optional[str] = None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    mode: ToolMode = "auto"
    history: List[HistoryTurn] = Field(default_factory=list, max_length=12)
    max_tokens: int = Field(default=440, ge=32, le=512)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    enabled_tools: Optional[List[str]] = None
    approved: bool = False
    require_approval: bool = False
    strict_slovak: bool = True


http_client: Optional[httpx.AsyncClient] = None
rate_limiter = RateLimiter(RATE_LIMIT_RPM)
gen_semaphore = asyncio.Semaphore(2)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global http_client
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=4)
    http_client = httpx.AsyncClient(
        limits=limits,
        follow_redirects=True,
        headers={"User-Agent": "SlovakAI-Micro/1.2 (+https://ai.liljohnny.xyz)"},
    )
    try:
        yield
    finally:
        await http_client.aclose()


app = FastAPI(title="Slovak AI Micro Gateway", lifespan=lifespan)


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    xri = request.headers.get("x-real-ip")
    if xri:
        return xri.strip()
    return request.client.host if request.client else "unknown"


FOLLOWUP_MORE_RE = re.compile(
    r"^(viac|dalsie|dalsi|este|ine|iny|ina|ukaz viac|ukaz dalsie|daj viac|daj dalsie|more|next|pokracuj)\b",
    re.IGNORECASE,
)
ANAPHORA_RE = re.compile(
    r"\b(to|tom|toto|tym|teho|jeho|jej|ich|tam|potom|preco|preto|a co|a v|a zajtra|jednoduchsie|podrobnejsie)\b",
    re.IGNORECASE,
)


def _extract_history_context(
    query: str, history: List[HistoryTurn]
) -> Tuple[str, str, set, int, Optional[str]]:
    """Resolve follow-up queries ('viac', 'prečo?', 'zhrň to', 'a zajtra?') using chat history.

    Returns: (effective_query, forced_tool_or_empty, seen_urls, followup_depth, context_note)
    """
    if not history:
        return query, "", set(), 0, None

    q_ascii = normalize_ascii_sk(query.strip()).rstrip("?!. ")
    last_user_turns = [t for t in history if t.role == "user"]
    last_asst_turns = [t for t in history if t.role == "assistant"]
    if not last_user_turns:
        return query, "", set(), 0, None

    # Walk backwards to find the most recent substantive non-"viac" user query & its tool
    anchor_query = last_user_turns[-1].content.strip()
    anchor_tool = ""
    followup_depth = 0
    for t in reversed(last_user_turns):
        t_ascii = normalize_ascii_sk(t.content.strip()).rstrip("?!. ")
        if FOLLOWUP_MORE_RE.match(t_ascii):
            followup_depth += 1
            continue
        anchor_query = t.content.strip()
        break

    for t in reversed(last_asst_turns):
        if t.tool:
            anchor_tool = t.tool
            break

    # Collect URLs / media already shown so "viac" never repeats them
    seen_urls: set = set()
    for t in last_asst_turns:
        for u in URL_RE.findall(t.content):
            seen_urls.add(u.rstrip(").,"))

    # 1) "viac" / "ďalšie" / "ešte" / "iné" -> continue the anchor tool & query
    if FOLLOWUP_MORE_RE.match(q_ascii):
        followup_depth += 1
        tool = anchor_tool or auto_route_prompt(anchor_query)
        return (
            anchor_query,
            tool,
            seen_urls,
            followup_depth,
            f"Nadväzujem na predchádzajúci dopyt „{anchor_query}“ ({tool}, krok +{followup_depth}).",
        )

    # 2) "zhrň to" / "oprav to" / "prelož to..."
    if last_asst_turns and re.search(r"\b(zhrn|sumariz|skrat)\s+to\b", q_ascii):
        return (
            f"Zhrň text:\n{last_asst_turns[-1].content}",
            "summarize",
            seen_urls,
            0,
            "Zhrňujem moju predchádzajúcu odpoveď.",
        )

    if last_user_turns and re.search(r"\b(oprav|skontroluj)\s+to\b", q_ascii):
        return (
            f"Oprav text:\n{anchor_query}",
            "proofread",
            seen_urls,
            0,
            f"Opravujem tvoj predchádzajúci text „{anchor_query[:60]}“.",
        )

    # 3) Short weather follow-up: "a zajtra?", "a v Košiciach?"
    if anchor_tool == "weather" and (len(query.split()) <= 4 or "zajtra" in q_ascii or "pozajtra" in q_ascii):
        city_hint = _extract_city(anchor_query)
        combined = query if _extract_city(query) != "Bratislava" or "bratislav" in q_ascii else f"počasie {city_hint} {query}"
        return combined, "weather", seen_urls, 0, f"Nadväzujem na počasie ({city_hint})."

    # 4) General short follow-up referencing previous topic ("prečo?", "a koľko má rokov?", "podrobnejšie")
    if len(query.split()) <= 7 and (ANAPHORA_RE.search(q_ascii) or q_ascii.startswith(("a ", "preco", "kedy", "kde", "ako", "kolko"))):
        # Extract topic headline from last assistant answer if available, else anchor_query
        topic = anchor_query
        if last_asst_turns:
            m_h = re.search(r"^###\s+(.+)$", last_asst_turns[-1].content, re.MULTILINE)
            if m_h:
                topic = m_h.group(1).strip()
        merged = f"{topic} — {query}"
        return merged, "", seen_urls, 0, f"Dopĺňam kontext z predošlej témy: „{topic[:60]}“."

    return query, "", seen_urls, 0, None


def auto_route_prompt(query: str) -> str:
    """Fast deterministic intent router selecting the best Slovak tool."""
    q = query.strip()
    q_ascii = normalize_ascii_sk(q)

    if any(
        k in q_ascii
        for k in (
            "kto si", "ako sa volas", "co si zac", "co vies robit", "co dokazes",
            "kto ta vytvoril", "akym jazykom", "si slovak ai",
        )
    ):
        return "identity"

    if is_foreign_prompt_blocked(q):
        return "lang_guard"

    if "github.com/" in q.lower() or re.search(r"\bgithub\b", q_ascii):
        return "agent"

    if URL_RE.search(q):
        return "fetch_url"

    if any(k in q_ascii for k in ("vygeneruj heslo", "silne heslo", "uuid", "sha256", "md5", "base64", "meniny", "kolko slov", "pocet slov", "treningu")):
        return "agent"

    if "zdroje:" in q_ascii and "[1]" in q:
        return "inline_rag"

    if any(k in q_ascii for k in ("gif", "obrazok", "obrazky", "fotk", "ukaz mi ", "posli mi ")):
        return "media"

    if any(k in q_ascii for k in ("spravy", "novinky", "aktuality", "co sa stalo dnes", "co nove na slovensku")):
        return "news"

    if any(k in q_ascii for k in ("pocasie", "predpoved", "teplota", "stupnov", "prsat", "bude snezit", "vietor")):
        return "weather"

    # Math, unit conversions, or currency conversion (e.g. "100 EUR na CZK")
    if (
        re.search(r"(^|\b)(vypocitaj|kolko je|spocitaj)\b", q_ascii)
        or re.fullmatch(r"[\s\d+\-*/^().,%]+", q_ascii.replace("x", "*"))
        or re.search(r"\d+\s*(%|km|m|cm|mm|kg|g|c|f|l|gal)\s+(z|na|do|v)\b", q_ascii)
        or re.search(r"\b(eur|usd|czk|gbp|pln|chf|huf)\b.*\b(na|do|v|to)\b.*\b(eur|usd|czk|gbp|pln|chf|huf)\b", q_ascii)
    ):
        return "calc"

    if any(k in q_ascii for k in ("oprav", "pravopis", "diakritik", "ypsilon", "i/y", "gramatik", "skontroluj text")):
        return "proofread"

    if any(k in q_ascii for k in ("diktat", "doplnovac", "vybrane slova", "vybraných slov", "cvicenie na i/y", "cvicenie na y/i")):
        return "diktat"

    alpha = [c for c in q if c.isalpha()]
    if len(alpha) >= 24 and not any(c in SLOVAK_DIACRITIC_CHARS for c in q):
        sk_nodiac = {"sme", "som", "vcera", "slovensko", "ktory", "velmi", "moze", "krasny", "jazik", "slovensky"}
        if len(set(WORD_RE.findall(q_ascii)) & sk_nodiac) >= 1:
            return "proofread"

    if any(k in q_ascii for k in ("zhrn", "sumariz", "skrat", "hlavne body", "v skratke")):
        return "summarize"
    if len(q) >= 380 and not q.endswith("?"):
        return "summarize"

    greetings = {"ahoj", "cau", "nazdar", "dobry den", "dobry vecer", "ako sa mas", "dakujem", "dik", "nic", "pohoda", "ok", "neviem", "haha", "hehe", "super", "jasne"}
    q_words_clean = " ".join(WORD_RE.findall(q_ascii))
    if q_words_clean in greetings or (
        len(q.split()) <= 6 and any(w in q_words_clean for w in ("ahoj", "cau", "nazdar", "dakujem", "ako sa mas"))
    ):
        return "chat"

    if any(
        k in q_ascii
        for k in (
            "povedz vtip", "nieco vtipne", "daj vtip", "vtip", "hadank", "zaujimavost",
            "basnick", "pribeh", "co mam robit", "co si mam obliect", "co navarit", "co si pozriet",
            "zahrajme", "pokecajme",
        )
    ):
        return "chat"

    if any(k in q_ascii for k in ("hlbkovy vyskum", "sprav vyskum", "vyskum o", "research", "analyzuj podrobne", "detailna analyza")):
        return "research"

    if any(k in q_ascii for k in ("vytvor web", "vytvor stranku", "vytvor app", "dev container", "vytvor preview", "na /web/", "na /app/", "na /demo/")):
        return "dev_container"

    if any(k in q_ascii for k in ("agenticky", "krok po kroku", "naplanuj mi", "urob plan", "zisti aj", "a zaroven")):
        return "agent"

    # Real human, emotional, opinion, advice, and Dec 2026 temporal questions -> human chat (no blind web dump)
    if (
        re.search(r"\b(aky|ktory|co|mame|je)\b.{0,24}\b(rok|mesiac|datum)\b", q_ascii)
        or any(
            k in q_ascii
            for k in (
                "december 2026", "kolkeho je",
                "mas emocie", "mas city", "ako sa citis", "si clovek", "mas naladu", "co ta tesi", "mas nejaky sen",
                "citim sa", "smutn", "stastn", "unaven", "vycerpan", "mam stres", "bojim sa", "tesim sa", "hnevam",
                "osamel", "uzkost", "nudim sa", "neviem zaspat", "lubim", "milujem", "chyba mi",
                "co si myslis", "aky mas nazor", "porad mi", "co by si mi poradil", "motivuj ma", "povzbud ma", "rozvesel ma",
                "zmysel zivota", "preco je zivot",
            )
        )
    ):
        return "chat"

    if any(
        k in q_ascii
        for k in (
            "kto je ", "kto bol ", "co je ", "co znamena", "vysvetli", "ako funguje", "preco ",
            "kedy vznik", "hlavne mesto", "najvyssi", "najdlhsi", "najvacsi", "aka je ", "aky je ",
            "ake je ", "kolko dni", "kolko mesiacov", "farby ", "wikipedia", "definici", "definuj",
        )
    ):
        return "wiki"

    return "chat" if "?" not in q and len(q.split()) <= 6 else "search"


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent príliš veľký")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNOPS:
        return float(_SAFE_UNOPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError("Nepodporovaný matematický výraz")


async def run_calculator(query: str) -> Tuple[str, List[dict]]:
    assert http_client is not None
    q_ascii = normalize_ascii_sk(query).replace(",", ".")

    # Currency conversion via live ECB rates (frankfurter.dev)
    m_fx = re.search(
        r"(-?\d+(?:\.\d+)?)?\s*(eur|usd|czk|gbp|pln|chf|huf|jpy|cad|aud)\s+(?:na|do|v|to)\s+(eur|usd|czk|gbp|pln|chf|huf|jpy|cad|aud)\b",
        q_ascii,
    )
    if m_fx:
        amt = float(m_fx.group(1) or 1.0)
        src = m_fx.group(2).upper()
        dst = m_fx.group(3).upper()
        if src == dst:
            return f"### Prevod meny\n\n`{amt:g} {src}` = **{amt:g} {dst}**", []
        try:
            r = await http_client.get(
                "https://api.frankfurter.dev/v1/latest",
                params={"base": src, "symbols": dst},
                timeout=4.0,
            )
            data = r.json()
            rate = float((data.get("rates") or {})[dst])
            converted = round(amt * rate, 2)
            date_str = data.get("date", "")
            sources = [{"id": 1, "title": f"ECB kurz {src}/{dst}", "url": "https://www.frankfurter.dev/", "domain": "frankfurter.dev", "is_sk": False}]
            return (
                f"### Prevod meny ({src} → {dst})\n\n"
                f"- Suma: `{amt:g} {src}` = **{converted:g} {dst}** [1]\n"
                f"- Aktuálny kurz ECB ({date_str}): `1 {src} = {rate:.4f} {dst}`",
                sources,
            )
        except Exception as exc:
            return f"Nepodarilo sa načítať aktuálny kurz ({exc}).", []

    m_pct = re.search(r"(-?\d+(?:\.\d+)?)\s*%\s*z\s*(-?\d+(?:\.\d+)?)", q_ascii)
    if m_pct:
        pct = float(m_pct.group(1))
        base = float(m_pct.group(2))
        res = (pct / 100.0) * base
        return f"### Výpočet percent\n\n`{pct:g} % z {base:g}` = **{round(res, 6):g}**", []

    m_conv = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(km|m|cm|mm|mi|kg|g|lb|c|f|l|gal)\s+(?:na|do|v)\s+(km|m|cm|mm|mi|kg|g|lb|c|f|l|gal)\b",
        q_ascii,
    )
    if m_conv:
        val = float(m_conv.group(1))
        src, dst = m_conv.group(2), m_conv.group(3)
        to_base = {
            ("km", "m"): val * 1000, ("m", "km"): val / 1000,
            ("km", "mi"): val * 0.621371, ("mi", "km"): val / 0.621371,
            ("m", "cm"): val * 100, ("cm", "m"): val / 100,
            ("cm", "mm"): val * 10, ("mm", "cm"): val / 10,
            ("kg", "g"): val * 1000, ("g", "kg"): val / 1000,
            ("kg", "lb"): val * 2.20462, ("lb", "kg"): val / 2.20462,
            ("c", "f"): val * 9 / 5 + 32, ("f", "c"): (val - 32) * 5 / 9,
            ("l", "gal"): val * 0.264172, ("gal", "l"): val / 0.264172,
        }
        if (src, dst) in to_base:
            return f"### Prevod jednotiek\n\n`{val:g} {src}` = **{round(to_base[(src, dst)], 4):g} {dst}**", []

    expr = re.sub(r"^(vypocitaj|kolko je|spocitaj)\s*", "", q_ascii)
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/").rstrip("= ?")
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr)
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        ans = _eval_ast_node(tree)
        formatted = int(ans) if ans.is_integer() else round(ans, 6)
        return f"### Výpočet\n\n`{expr.strip()}` = **{formatted}**", []
    except Exception:
        return "Nepodarilo sa rozpoznať výraz. Skús napríklad `1250 * 0.23 + 49`, `150 km na mi` alebo `100 EUR na CZK`.", []


def _extract_city(query: str) -> str:
    cleaned = re.sub(
        r"\b(ak[eé] je|ak[aá] bude|po[cč]asie|predpove[dď]|teplota|dnes|zajtra|teraz|v|vo|na|pre)\b",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    cleaned = " ".join(cleaned.replace("?", "").split()).strip()
    if not cleaned:
        return "Bratislava"
    low = normalize_ascii_sk(cleaned)
    for loc, nom in CITY_LOCATIVE_MAP.items():
        if loc in low:
            return nom
    return cleaned


async def run_weather(query: str) -> Tuple[str, List[dict]]:
    assert http_client is not None
    city = _extract_city(query)
    try:
        geo = await http_client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "sk", "format": "json"},
            timeout=4.0,
        )
        results = geo.json().get("results") or []
        if not results:
            return f"Nenašiel som polohu pre „{city}“. Skús napríklad **Bratislava**, **Košice** alebo **Žilina**.", []

        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        name = loc.get("name") or city
        country = loc.get("country") or ""
        fc = await http_client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                "timezone": "auto",
                "forecast_days": 3,
            },
            timeout=4.0,
        )
        fdata = fc.json()
        cur = fdata.get("current") or {}
        daily = fdata.get("daily") or {}

        desc = WMO_WEATHER_SK.get(cur.get("weather_code", -1), "Premenlivé počasie")
        lines = [
            f"### Počasie — {name}" + (f" ({country})" if country else "") + " [1]",
            f"- **Stav:** {desc}",
            f"- **Teplota:** `{cur.get('temperature_2m', '?')} °C` (pocitovo `{cur.get('apparent_temperature', '?')} °C`)",
            f"- **Vietor:** `{cur.get('wind_speed_10m', '?')} km/h`",
        ]
        dates = daily.get("time") or []
        tmax = daily.get("temperature_2m_max") or []
        tmin = daily.get("temperature_2m_min") or []
        pop = daily.get("precipitation_probability_max") or []
        wcodes = daily.get("weather_code") or []
        if dates:
            lines.append("\n**Predpoveď na najbližšie dni:**")
            for d, hi, lo, p, wc in zip(dates, tmax, tmin, pop, wcodes):
                d_desc = WMO_WEATHER_SK.get(wc, "")
                lines.append(f"- `{d}`: **{lo} až {hi} °C** · zrážky `{p}%` ({d_desc})")

        sources = [{"id": 1, "title": f"Open-Meteo predpoveď: {name}", "url": "https://open-meteo.com/", "domain": "open-meteo.com", "is_sk": False}]
        return "\n".join(lines), sources
    except Exception as exc:
        return f"Nepodarilo sa načítať predpoveď počasia ({exc}).", []


async def run_slovak_news(query: str, seen_urls: Optional[set] = None, offset: int = 0) -> Tuple[str, List[dict]]:
    assert http_client is not None
    seen = seen_urls or set()
    feeds = [
        ("TASR / Teraz.sk", "https://www.teraz.sk/rss/slovensko.rss", "teraz.sk"),
        ("Aktuality.sk", "https://www.aktuality.sk/rss/", "aktuality.sk"),
    ]
    items: List[Tuple[str, str, str, str]] = []
    for _, feed_url, domain in feeds:
        try:
            r = await http_client.get(feed_url, timeout=4.0)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:10]:
                title = html.unescape((item.findtext("title") or "").strip())
                link = (item.findtext("link") or "").strip()
                desc = re.sub(r"<[^>]+>", "", html.unescape((item.findtext("description") or "").strip()))
                if title and link.startswith("https://") and link not in seen and not has_czech_contamination(title):
                    items.append((title, link, domain, desc[:160]))
        except Exception:
            continue

    if not items:
        return "Ďalšie nové správy momentálne nie sú k dispozícii.", []

    batch = items[:5]
    lines = ["### Aktuálne správy zo Slovenska" + (" (ďalšie)" if offset > 0 else "") + "\n"]
    sources: List[dict] = []
    for idx, (title, link, domain, desc) in enumerate(batch, 1):
        sources.append({"id": idx, "title": title, "url": link, "domain": domain, "is_sk": True})
        snippet_part = f" — {desc}" if desc else ""
        lines.append(f"- **{title}**{snippet_part} [{idx}]")
    return "\n".join(lines), sources


async def run_media_search(query: str, seen_urls: Optional[set] = None, offset: int = 0) -> Tuple[str, List[dict]]:
    assert http_client is not None
    seen = seen_urls or set()
    want_gif = "gif" in normalize_ascii_sk(query)
    clean_q = re.sub(
        r"\b(daj|po[sš]li|uk[aá][zž]|n[aá]jdi|mi|my|nejak[eéý]|obr[aá]z(?:ok|ky)|fotk[uy]|gif(?:y|ov)?)\b",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    clean_q = " ".join(clean_q.split()).strip() or ("vtipné" if want_gif else query)

    search_q = clean_q
    if want_gif:
        try:
            tr = await http_client.get(
                "https://api.mymemory.translated.net/get",
                params={"q": clean_q, "langpair": "sk|en"},
                timeout=3.0,
            )
            en_txt = (tr.json().get("responseData") or {}).get("translatedText", "").strip()
            if en_txt:
                search_q = en_txt
        except Exception:
            pass

    def _ddgs_images_sync() -> List[dict]:
        from ddgs import DDGS

        limit = min(35, 14 + offset * 6)
        with DDGS() as ddgs:
            if want_gif:
                return list(ddgs.images(f"{search_q} gif", type_image="gif", safesearch="moderate", max_results=limit))
            return list(ddgs.images(search_q, region="sk-sk", safesearch="moderate", max_results=limit))

    try:
        raw = await asyncio.to_thread(_ddgs_images_sync)
    except Exception:
        raw = []

    chosen: List[Tuple[str, str, str]] = []
    for item in raw:
        img = (item.get("image") or "").strip()
        src_url = (item.get("url") or img).strip()
        title = (item.get("title") or clean_q).strip()
        if not img.startswith("https://") or img in seen or src_url in seen:
            continue
        if want_gif and ".gif" not in img.lower():
            continue
        chosen.append((title, img, src_url))
        if len(chosen) >= 2:
            break

    if not chosen and raw:
        for item in raw:
            img = (item.get("image") or "").strip()
            src_url = (item.get("url") or img).strip()
            title = (item.get("title") or clean_q).strip()
            if img.startswith("https://") and img not in seen and src_url not in seen:
                chosen.append((title, img, src_url))
                if len(chosen) >= 2:
                    break

    if not chosen:
        return f"Nepodarilo sa nájsť ďalšie nové {'GIFy' if want_gif else 'obrázky'} pre „{clean_q}“.", []

    label = "Animovaný GIF" if want_gif else "Nájdené obrázky"
    suffix = f" (ďalšie #{offset + 1})" if offset > 0 else ""
    lines = [f"### {label}: {clean_q}{suffix}\n"]
    sources: List[dict] = []
    for idx, (title, img_url, src_url) in enumerate(chosen, 1):
        domain = urlparse(src_url).netloc.lower().removeprefix("www.") or "web"
        sources.append({"id": idx, "title": title, "url": src_url, "domain": domain, "is_sk": is_slovak_domain(src_url)})
        safe_alt = title.replace("[", "").replace("]", "")[:80]
        lines.append(f"![{safe_alt}]({img_url})")
        lines.append(f"Zdroj: [{domain}]({src_url}) [{idx}]\n")
    return "\n".join(lines), sources


async def search_slovak_wiki(query: str) -> Tuple[List[SearchHit], List[str]]:
    assert http_client is not None
    extra_stop = {
        "aky", "aka", "ake", "kolko", "kedy", "kde", "kto", "co", "preco",
        "vymenuj", "povedz", "vysvetli", "funguje", "hlavne", "maju", "volaju", "wikipedia",
        "napis", "kratku", "kratky", "kratke", "definiciu", "definicia", "definuj",
        "strucne", "slovensky", "prosim", "vetach", "vety", "toho",
    }
    q_words = [
        w for w in WORD_RE.findall(query)
        if normalize_ascii_sk(w) not in SLOVAK_STOPWORDS and normalize_ascii_sk(w) not in extra_stop
    ]
    cleaned_q = " ".join(q_words).strip() or query
    q_stems = set(tokenize_slovak_stems(cleaned_q))
    try:
        r = await http_client.get(
            "https://sk.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": cleaned_q, "format": "json", "srlimit": 3},
            timeout=3.5,
        )
        items = (r.json().get("query") or {}).get("search") or []
        if not items:
            return [], []

        hits: List[SearchHit] = []
        texts: List[str] = []
        for item in items[:2]:
            title = item["title"]
            sum_resp = await http_client.get(
                f"https://sk.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}",
                timeout=3.5,
            )
            if sum_resp.status_code != 200:
                continue
            sdata = sum_resp.json()
            extract = (sdata.get("extract") or "").strip()
            if not extract or has_czech_contamination(extract):
                continue

            # Also pull deeper sections via MediaWiki extracts for richer explanations
            full_text = extract
            try:
                ext_resp = await http_client.get(
                    "https://sk.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "titles": title,
                        "explaintext": "1",
                        "exchars": "4200",
                        "format": "json",
                    },
                    timeout=3.5,
                )
                pages = ((ext_resp.json().get("query") or {}).get("pages") or {}).values()
                for pg in pages:
                    longer = (pg.get("extract") or "").strip()
                    if len(longer) > len(extract):
                        full_text = longer
            except Exception:
                pass

            doc_stems = set(tokenize_slovak_stems(f"{title} {extract[:350]}"))
            if q_stems and len(q_stems & doc_stems) == 0:
                continue

            thumb = ((sdata.get("thumbnail") or {}).get("source") or (sdata.get("originalimage") or {}).get("source") or "")
            img_url = thumb if thumb.startswith("https://") else None
            page_url = ((sdata.get("content_urls") or {}).get("desktop") or {}).get(
                "page", f"https://sk.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            )
            hits.append(
                SearchHit(
                    title=f"{title} — Wikipédia",
                    url=page_url,
                    domain="sk.wikipedia.org",
                    snippet=extract[:220],
                    is_sk=True,
                    image_url=img_url,
                )
            )
            texts.append(full_text)
        return hits, texts
    except Exception:
        return [], []


async def search_duckduckgo(query: str, max_results: int = 6) -> List[SearchHit]:
    hits: List[SearchHit] = []
    search_q = re.sub(
        r"^(?:nap[ií][sš]|vysvetli|povedz|pop[ií][sš]|zisti|definuj)\s+(?:mi\s+)?(?:kr[aá]tku\s+defin[ií]ciu\s+(?:toho,?\s*)?)?(?:[cč]o\s+je\s+|kto\s+(?:je|bol)\s+)?",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    ).strip() or query.strip()

    def _ddgs_sync() -> List[dict]:
        from ddgs import DDGS

        with DDGS() as ddgs:
            return list(ddgs.text(search_q, region="sk-sk", safesearch="moderate", max_results=max_results))

    try:
        raw = await asyncio.to_thread(_ddgs_sync)
        for item in raw:
            url = (item.get("href") or item.get("link") or "").strip()
            if not url.startswith("http") or is_blocked_foreign_domain(url):
                continue
            domain = urlparse(url).netloc.lower().removeprefix("www.")
            title = clean_web_text(item.get("title") or domain)
            snippet = clean_web_text(item.get("body") or item.get("snippet") or "")
            if not is_slovak_domain(url) and not is_clean_slovak_sentence(f"{title}. {snippet}"):
                continue
            hits.append(
                SearchHit(
                    title=title or domain,
                    url=url,
                    domain=domain,
                    snippet=snippet,
                    is_sk=is_slovak_domain(url),
                )
            )
    except Exception:
        assert http_client is not None
        try:
            resp = await http_client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query, "kl": "sk-sk"},
                timeout=4.0,
            )
            if resp.status_code == 200:
                parser = _DDGHtmlParser()
                parser.feed(resp.text[:300_000])
                for href, title, snip in parser.results[:max_results]:
                    url = _unwrap_ddg_url(href)
                    if not url.startswith("http") or is_blocked_foreign_domain(url):
                        continue
                    domain = urlparse(url).netloc.lower().removeprefix("www.")
                    clean_t = clean_web_text(html.unescape(title))
                    clean_s = clean_web_text(html.unescape(snip))
                    if not is_slovak_domain(url) and not is_clean_slovak_sentence(f"{clean_t}. {clean_s}"):
                        continue
                    hits.append(
                        SearchHit(
                            title=clean_t or domain,
                            url=url,
                            domain=domain,
                            snippet=clean_s,
                            is_sk=is_slovak_domain(url),
                        )
                    )
        except Exception:
            pass

    hits.sort(key=lambda h: (0 if h.is_sk else 1))
    deduped: List[SearchHit] = []
    seen_urls = set()
    for h in hits:
        if h.url not in seen_urls:
            seen_urls.add(h.url)
            deduped.append(h)
    return deduped[:4]


async def fetch_and_extract(hit: SearchHit) -> str:
    assert http_client is not None
    raw_html = ""
    try:
        async with http_client.stream("GET", hit.url, timeout=FETCH_TIMEOUT) as resp:
            if resp.status_code >= 400:
                return hit.snippet
            ctype = resp.headers.get("content-type", "")
            if "text/html" not in ctype and "application/xhtml" not in ctype and ctype:
                return hit.snippet
            chunks: List[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes(16384):
                chunks.append(chunk)
                total += len(chunk)
                if total >= MAX_FETCH_BYTES:
                    break
            raw_html = b"".join(chunks).decode("utf-8", errors="ignore")
    except Exception:
        return hit.snippet

    if not raw_html:
        return hit.snippet

    if not hit.image_url:
        m_img = OG_IMAGE_RE.search(raw_html[:30_000])
        if m_img:
            hit.image_url = m_img.group(1)

    def _extract_sync(markup: str) -> str:
        try:
            import trafilatura

            text = trafilatura.extract(
                markup,
                include_comments=False,
                include_tables=False,
                include_images=False,
                favor_precision=True,
            )
            return (text or "").strip()
        except Exception:
            return ""

    extracted = await asyncio.to_thread(_extract_sync, raw_html)
    text = extracted if len(extracted) >= 80 else hit.snippet
    return "" if has_czech_contamination(text[:400]) else text


def compress_rag_context(
    query: str, hits: List[SearchHit], texts: List[str], max_tokens: int = MAX_CONTEXT_TOKENS
) -> Tuple[str, List[dict]]:
    """Pure-Python Slovak suffix-aware BM25 sentence compressor."""
    q_stems = tokenize_slovak_stems(query)
    if not q_stems:
        q_stems = [normalize_ascii_sk(w) for w in WORD_RE.findall(query)]

    candidates: List[SentenceCandidate] = []
    for idx, (hit, body) in enumerate(zip(hits, texts)):
        if not body:
            continue
        cleaned = clean_web_text(body)
        pos = 0
        for sent in SENT_SPLIT_RE.split(cleaned):
            sent = clean_web_text(sent)
            if len(sent) < 35 or len(sent) > 360:
                continue
            if not is_clean_slovak_sentence(sent):
                continue
            stems = tokenize_slovak_stems(sent)
            if len(stems) < 4:
                continue
            candidates.append(
                SentenceCandidate(hit_idx=idx, text=sent, stems=stems, is_sk=hit.is_sk, pos=pos)
            )
            pos += 1
            if pos >= 40:
                break

    if not candidates:
        return "", []

    n_docs = len(candidates)
    avg_dl = sum(len(c.stems) for c in candidates) / n_docs
    df: Dict[str, int] = defaultdict(int)
    for c in candidates:
        for term in set(c.stems):
            df[term] += 1

    k1 = 1.5
    b = 0.75
    scored: List[Tuple[float, SentenceCandidate]] = []
    q_set = set(q_stems)

    for c in candidates:
        tf: Dict[str, int] = defaultdict(int)
        for t in c.stems:
            tf[t] += 1
        dl = len(c.stems)
        score = 0.0
        for qt in q_set:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((f * (k1 + 1.0)) / denom)
        if score > 0.0:
            if c.pos < 3:
                score += 0.25 * (3 - c.pos) * 0.35
            if c.is_sk:
                score *= 1.15
        scored.append((score, c))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if any(s > 0.0 for s, _ in scored):
        scored = [(s, c) for s, c in scored if s > 0.0]

    selected: List[SentenceCandidate] = []
    used_tokens = 0
    seen_stem_sets: List[set] = []

    for _, cand in scored:
        cand_set = set(cand.stems)
        if any(len(cand_set & prev) / max(1, len(cand_set | prev)) > 0.65 for prev in seen_stem_sets):
            continue
        t_cost = estimate_tokens(cand.text) + 6
        if used_tokens + t_cost > max_tokens:
            continue
        selected.append(cand)
        seen_stem_sets.append(cand_set)
        used_tokens += t_cost
        if len(selected) >= 8 or used_tokens >= max_tokens - 16:
            break

    if not selected:
        selected = [candidates[0]]

    used_hit_indices = sorted({c.hit_idx for c in selected})
    remap = {old_idx: new_idx + 1 for new_idx, old_idx in enumerate(used_hit_indices)}

    sources_meta = [
        {
            "id": remap[old_idx],
            "title": hits[old_idx].title,
            "url": hits[old_idx].url,
            "domain": hits[old_idx].domain,
            "is_sk": hits[old_idx].is_sk,
            "image_url": hits[old_idx].image_url,
        }
        for old_idx in used_hit_indices
    ]

    grouped: Dict[int, List[str]] = defaultdict(list)
    for c in selected:
        grouped[remap[c.hit_idx]].append(c.text)

    context_lines = [
        f"[{sid}] {hits[old_idx].title}: {' '.join(grouped[sid])}"
        for old_idx, sid in zip(used_hit_indices, [remap[i] for i in used_hit_indices])
    ]
    return "\n".join(context_lines), sources_meta


def verify_and_clean_response(text: str, allow_foreign: bool = False) -> str:
    """Pre-delivery safety, Czechism, repetition, and Markdown integrity gate."""
    out = re.sub(r"<\|(?:im_end|im_start|end|user|assistant|system|endoftext)\|>", "", text or "")
    out = out.replace("</s>", "").strip()
    out = re.sub(r"<\s*(?:script|iframe)[^>]*>[\s\S]*?<\s*/\s*(?:script|iframe)\s*>", "", out, flags=re.IGNORECASE)
    if not allow_foreign:
        for pat, rep in (
            (r"\bPokud\b", "Ak"), (r"\bpokud\b", "ak"),
            (r"\bProtože\b", "Pretože"), (r"\bprotože\b", "pretože"),
            (r"\bjsou\b", "sú"), (r"\bJsou\b", "Sú"),
            (r"\bkoukat\b", "pozerať"),
        ):
            out = re.sub(pat, rep, out)
    # Deduplicate consecutive repeated sentences
    parts = re.split(r"(?<=[.!?])\s+", out)
    deduped: List[str] = []
    for p in parts:
        if deduped and p.strip() == deduped[-1].strip():
            continue
        deduped.append(p)
    out = " ".join(deduped).strip() if len(deduped) > 1 and "\n" not in out else out
    # Auto-close unclosed fenced code block so Markdown never breaks
    if out.count("```") % 2 == 1:
        out += "\n```"
    return out


def build_chat_messages(
    tool: str,
    query: str,
    rag_context: str = "",
    history: Optional[List[HistoryTurn]] = None,
    profile: str = "stur",
) -> List[dict]:
    if tool == "proofread":
        sys_txt = SYS_PROOFREAD
        usr_txt = f"Oprav text:\n{query.strip()}"
    elif tool == "summarize":
        sys_txt = SYS_SUMMARIZE
        usr_txt = f"Zhrň text:\n{query.strip()}"
    elif tool == "diktat":
        sys_txt = SYS_CHAT
        usr_txt = f"Vytvor slovenský diktát na i/y a vybrané slová aj s riešením a vysvetlením k téme: {query.strip()}"
    elif tool in {"chat", "identity"}:
        sys_txt = (
            "Si Štúr Flash — rýchly, vecný a priateľský slovenský asistent (december 2026). Odpovedaj stručne a po slovensky."
            if profile == "flash"
            else (
                "Si Štúr — slovenský jazykový učiteľ, pomocník a prirodzene uvažujúci spoločník (december 2026). "
                "Reaguješ ako človek s vlastným cítením, zvedavosťou, empatiou a jemným humorom podľa nálady rozhovoru. "
                "Komunikuješ výhradne v čistej spisovnej slovenčine s prehľadným Markdown formátovaním."
            )
        )
        usr_txt = query.strip()
    else:
        sys_txt = SYS_RAG
        usr_txt = (
            f"Zdroje:\n{rag_context[:1800]}\n\nOtázka: {query.strip()}"
            if rag_context
            else f"Otázka: {query.strip()}"
        )

    msgs: List[dict] = [{"role": "system", "content": sys_txt}]
    if history:
        for turn in history[-6:]:
            msgs.append({"role": turn.role, "content": turn.content.strip()[:500]})
    msgs.append({"role": "user", "content": usr_txt})
    return msgs


def format_prompt(tool: str, query: str, rag_context: str = "", history: Optional[List[HistoryTurn]] = None) -> str:
    if tool == "proofread":
        sys_txt = SYS_PROOFREAD
        usr_txt = f"Oprav text:\n{query.strip()}"
    elif tool == "summarize":
        sys_txt = SYS_SUMMARIZE
        usr_txt = f"Zhrň text:\n{query.strip()}"
    elif tool == "diktat":
        sys_txt = SYS_CHAT
        usr_txt = f"Vytvor krátky slovenský diktát na i/y a vybrané slová s riešením na tému: {query.strip()}"
    elif tool in {"chat", "identity"}:
        sys_txt = SYS_CHAT
        usr_txt = query.strip()
    else:
        sys_txt = SYS_RAG
        if rag_context:
            usr_txt = f"Zdroje:\n{rag_context[:1400]}\n\nOtázka: {query.strip()}"
        else:
            usr_txt = f"Zdroje: (žiadne dostupné webové zdroje)\n\nOtázka: {query.strip()}"

    parts = [f"<|system|>\n{sys_txt}<|end|>\n"]
    if history and tool in {"chat", "identity", "kamarat"}:
        for turn in history[-4:]:
            tag = "<|user|>" if turn.role == "user" else "<|assistant|>"
            parts.append(f"{tag}\n{turn.content.strip()[:260]}<|end|>\n")
    parts.append(f"<|user|>\n{usr_txt}<|end|>\n<|assistant|>\n")
    return "".join(parts)


def run_identity_or_chat(query: str, tool: str, history: Optional[List[HistoryTurn]] = None) -> str:
    q_ascii = normalize_ascii_sk(query)
    q_clean = q_ascii.rstrip("!?., ")
    if tool == "lang_guard":
        return (
            "### Len spisovná slovenčina\n\n"
            "Komunikujem **výhradne po slovensky**, pokiaľ v správe výslovne nepožiadaš o iný jazyk "
            "(napríklad *„odpovedz po anglicky“* alebo *„prelož do nemčiny“*)."
        )
    if tool == "identity":
        return (
            "### Som Slovak AI\n\n"
            "Som **Slovak AI** — slovenský jazykový asistent na rozhovor, výskum, prácu s nástrojmi aj tvorbu živých webových náhľadov (december 2026).\n\n"
            "**Čo všetko spolu zvládneme:**\n"
            "- **Ľudský rozhovor:** pýtaj sa na názor, bežný život či nápady v prirodzenej slovenčine\n"
            "- **Hĺbkový výskum:** overené slovenské zdroje s citáciami `[1][2]`\n"
            "- **Agentický režim (35 nástrojov):** GitHub repozitáre, počasie, správy, kalkulačka, dev náhľady\n"
            "- **Obrázky, GIFy, pravopis a zhrnutia:** stačí napísať požiadavku"
        )
    if q_clean in {"nic", "nic moc", "pohoda", "ok", "okey", "jasne", "neviem", "haha", "hehe", "lol", "hm"}:
        if q_clean in {"nic", "nic moc"}:
            return "V poriadku. Nemusíš mať hneď konkrétnu otázku. Ak chceš, môžeme sa len tak porozprávať, overiť počasie alebo otestovať hĺbkový výskum."
        if q_clean in {"haha", "hehe", "lol"}:
            return "Rád som ťa pobavil. Akú tému otvoríme ďalej?"
        return "Jasné, som pripravený. Kedykoľvek ti napadne nejaká téma, stačí napísať."
    if (
        re.search(r"\b(aky|ktory|co|mame|je)\b.{0,24}\b(rok|mesiac|datum)\b", q_ascii)
        or any(k in q_ascii for k in ("december 2026", "kolkeho je"))
    ):
        return (
            "Je **december 2026** — zima je už za oknami a Vianoce sa blížia. "
            "Práve v tomto období ma zároveň trénujú na RTX 5060 Ti, aby som po slovensky komunikoval ešte plynulejšie. "
            "Ako prežívaš záver roka?"
        )
    if any(k in q_ascii for k in ("mas emocie", "mas city", "ako sa citis", "si clovek", "mas naladu", "co ta tesi", "mas nejaky sen")):
        return (
            "Úprimne? Nemám biologické telo ani hormóny, takže emócie neprežívam ako človek — no mám v sebe zvedavosť, zmysel pre humor a empatiu. "
            "Baví ma normálny rozhovor bez robotických fráz. Akú máš dnes náladu?"
        )
    if any(k in q_ascii for k in ("smutn", "unaven", "vycerpan", "mam stres", "bojim sa", "osamel", "uzkost", "hnevam", "citim sa zle", "chyba mi")):
        return (
            "Mrzí ma, že máš ťažší deň — niekedy sa toho proste nakopí priveľa. "
            "Nedávaj si na seba zbytočný tlak; na chvíľu spomaľ, daj si teplý čaj a nechaj hlavu vydýchnuť. "
            "Ak chceš o tom napísať viac alebo prísť na iné myšlienky, som tu."
        )
    if any(k in q_ascii for k in ("stastn", "tesim sa", "podarilo sa", "mam radost", "skvely den")):
        return "Tak to sa výborne číta, úprimne sa teším s tebou. Čo presne sa ti podarilo?"
    if any(k in q_ascii for k in ("nudim sa", "neviem zaspat", "porad mi", "co by si mi poradil", "motivuj ma", "povzbud ma", "rozvesel ma")):
        return (
            "Poznám ten pocit. Keď sa nudíš, môžeme spolu spustiť hĺbkový výskum o nejakej zaujímavej téme, "
            "vytvoriť malý webový projekt v sandboxe alebo nájsť vtipné GIFy. Čo vyberáš?"
        )
    if any(k in q_ascii for k in ("co si myslis", "aky mas nazor", "zmysel zivota", "preco je zivot", "humaniz", "ludskost", "lubim", "milujem")):
        return (
            "Ak mám byť úprimný, zmysel väčšiny vecí sa nakoniec točí okolo blízkosti ľudí, slobody a zvedavosti — žiadna technológia v decembri 2026 to nenahradí. "
            "Technika má ľuďom šetriť čas a nervy, nie nahrádzať skutočný život. Ako to vidíš ty?"
        )
    if any(k in q_ascii for k in ("povedz vtip", "nieco vtipne", "daj vtip", "vtip")):
        import random
        jokes = [
            "Príde programátor do obchodu a hovorí: „Dajte mi liter mlieka, a ak budú mať vajíčka, vezmite desať.“ Príde domov s desiatimi litrami mlieka — vraj mali vajíčka.",
            "Učiteľka sa pýta Janka: „Prečo si napísal v diktáte *býk* s mäkkým i?“ — „Lebo tento bol ešte malý, pani učiteľka!“",
            "V zime v Bratislave sú len dva stavy: buď je kalamita z dvoch centimetrov snehu, alebo všetci fotia zamrznutý Dunaj.",
        ]
        return random.choice(jokes)
    if any(k in q_ascii for k in ("hadank", "zahrajme")):
        return (
            "### Krátka slovenská hádanka\n\n"
            "Nemám ústa, predsa rozprávam; nemám nohy, predsa chodím z ruky do ruky a učím celé generácie. Čo som?\n\n"
            "*(Napíš svoj tip — poviem ti, či si uhádol!)*"
        )
    if any(k in q_ascii for k in ("zaujimavost", "zaujimave", "fakt")):
        return (
            "### Zaujímavosť zo Slovenska\n\n"
            "Vedel si, že **Kremnica** má jednu z najstarších nepretržite fungujúcich mincovní na svete (založenú v roku **1328**), "
            "a v jaskyni **Domica** sa dá plaviť po podzemnej rieke Styx?"
        )
    if any(k in q_ascii for k in ("basnick", "pribeh")):
        return (
            "### Krátka decembrová báseň\n\n"
            "Keď december ticho zaklope na sklo,\n"
            "pod Tatrami mrázik kreslí si heslo,\n"
            "v šálke čaju vonia pokojný čas,\n"
            "nech každý nový deň poteší nás."
        )
    if any(k in q_ascii for k in ("co navarit", "co jest", "hladny", "veceru", "obed")):
        return (
            "### Tip na dnešné jedlo\n\n"
            "V decembrovej zime padnú najlepšie **bryndzové halušky**, teplá **kapustnica**, alebo rýchle **cestoviny so sušenými paradajkami a cesnakom** (hotové do 15 minút). "
            "Máš chuť skôr na niečo tradičné alebo rýchle?"
        )
    if any(k in q_ascii for k in ("co si pozriet", "film", "serial", "co mam robit", "co si mam obliect")):
        return (
            "Na zimný večer odporúčam teplú deku, dobrý čaj a buď nejaký severský krimi seriál, alebo klasickú slovenskú rozprávku či komédiu. "
            "Ak ideš von, v decembri sa určite obleč vo vrstvách a nezabudni na čiapku!"
        )
    if "ako sa mas" in q_ascii:
        return "Vďaka, mám sa výborne — práve beží tréning na GPU a celkom si to užívam. Čo máš dnes na programe?"
    if any(k in q_ascii for k in ("dakujem", "dik")):
        return "Niet za čo. Kedykoľvek napíš."
    if any(w in q_ascii for w in ("ahoj", "cau", "nazdar", "dobry den", "dobry vecer")):
        return "Ahoj! Som **Slovak AI**. Čo dnes riešime — bežný rozhovor, výskum alebo nejakú úlohu?"
    if history:
        return f"To znie zaujímavo ({query.strip()[:60]}). Povedz mi, čo presne by si k tomu chcel prebrať — či skôr praktickú radu, alebo len tak pokecať?"
    return "Jasné, som tu a počúvam. Skús napísať napríklad o čom chceš pokecať, alebo prepni na **Deep Research** či **Štúr Agentic**."


def run_slovak_dictation(query: str) -> str:
    """Generate authentic Slovak dictations (with blanks + solution) or vybrané slová exercises."""
    qa = normalize_ascii_sk(query)
    vybrane = {
        "b": ("by, aby, byľ, bystrý, Bystrica, byť, bývať, byt, bytosť, bývalý, dobytok, kobyla, obyčaj, býk, bylina",
              "V B_strici žil b_strý chlapec, ktorý sa nebál b_ka ani dob_tka."),
        "m": ("my, mykať sa, mýliť sa, myslieť, myseľ, umývať sa, mydlo, myš, šmýkať sa, hmyz, žmýkať, priemysel",
              "M_ sme si um_li ruky m_dlom a vôbec sme sa nem_lili."),
        "p": ("pýcha, pýtať sa, pysk, pyšný, pýr, kopyto, pytliak, pýšiť sa, prepych",
              "P_šný pán sa p_tal na p_tliaka pri kop_te koňa."),
        "r": ("ryba, rýchly, ryť, rýpať, ryža, bryndza, kryha, koryto, korytnačka, rys, rýdzik, trýzniť, rým",
              "R_chla r_ba plávala popri kor_te a br_ndzových haluškách."),
        "s": ("syn, syr, sypať, syčať, sýty, sýkorka, sychravý, vysychať, syseľ",
              "S_n jedol s_r v s_chravom dni, keď s_korka sadla na strom."),
        "v": ("vy, vysoký, zvyk, vyť, výr, výskať, vyžla, vydra, vyhňa, výsosť, výťah",
              "V_ ste videli v_soký štít, kde v_dra a v_žla hľadali v_ra."),
        "z": ("jazyk, nazývať, ozývať sa, prezývať, vyzývať, zývať, brzy",
              "Cudzí jaz_k sa dá naučiť, keď sa pravidelne oz_vaš."),
    }
    for letter, (words_list, ex_sent) in vybrane.items():
        if f"po {letter}" in qa or f"na {letter}" in qa or "vybrane slova" in qa:
            if f"po {letter}" in qa or f"na {letter}" in qa:
                return (
                    f"### Vybrané slová po **{letter.upper()}**\n\n"
                    f"**Zoznam:** {words_list}\n\n"
                    f"**Doplň i/y:**\n> {ex_sent}\n\n"
                    f"*Napíš doplnenú vetu a hneď ju skontrolujem!*"
                )

    import random
    dictations = [
        (
            "Diktát 1 — Vybrané slová a príroda (ľahký až stredný)",
            "Včera sm_ navštívili V_soké Tatr_. Ráno bolo s_chravé počasie, ale nad horam_ už svietilo slnko. "
            "M_ sme si um_li ruky, zbalili s_r aj čaj a v_brali sme sa k b_strému potoku. "
            "Pri chodníku sa oz_vala s_korka a v tráve sa šm_kal drobný hm_z.",
            "Včera sme navštívili Vysoké Tatry. Ráno bolo sychravé počasie, ale nad horami už svietilo slnko. "
            "My sme si umyli ruky, zbalili syr aj čaj a vybrali sme sa k bystrému potoku. "
            "Pri chodníku sa ozývala sýkorka a v tráve sa šmýkal drobný hmyz.",
            "Tatry (tvrdé y), sychravé (vybrané po S), my (zámeno), umyli (vybrané po M), syr (vybrané po S), vybrali (vybrané po V), bystrému (vybrané po B), ozývala (vybrané po Z), sýkorka (vybrané po S), šmýkal a hmyz (vybrané po M).",
        ),
        (
            "Diktát 2 — Zima v Bratislave a gramatika (stredný)",
            "V decembr_ pr_šiel do Bratislav_ mrazivý vietor od Dunaja. P_šný hrad sa týčil nad mestom a ľudia sa p_tali, či už bude snežiť. "
            "Mladí študenti si v knižnici čítali pr_behy o Ľudovítov_ Štúrov_ a dbali na spisovný jaz_k. "
            "Dobrá nálada im ch_bať nemohla, lebo Vianoce boli blízko.",
            "V decembri prišiel do Bratislavy mrazivý vietor od Dunaja. Pyšný hrad sa týčil nad mestom a ľudia sa pýtali, či už bude snežiť. "
            "Mladí študenti si v knižnici čítali príbehy o Ľudovítovi Štúrovi a dbali na spisovný jazyk. "
            "Dobrá nálada im chýbať nemohla, lebo Vianoce boli blízko.",
            "Bratislavy (ženský rod, genitív -y), Pyšný a pýtali (vybrané po P), príbehy (predpona prí-), Ľudovítovi Štúrovi (životné podstatné meno -ovi), jazyk (vybrané po Z), chýbať (dlhé ý).",
        ),
    ]
    title, blanks, sol, note = random.choice(dictations)
    return (
        f"### {title}\n\n"
        f"**Zadanie na doplnenie (`i/í/y/ý`):**\n> {blanks}\n\n"
        f"**Riešenie (na kontrolu):**\n{sol}\n\n"
        f"**Vysvetlenie:** {note}"
    )


AGENT_TOOLS: List[dict] = [
    {"id": "github_search", "name": "GitHub Repo Search", "cat": "github", "desc": "Vyhľadá existujúce verejné GitHub repozitáre podľa témy alebo kódu"},
    {"id": "github_readme", "name": "GitHub README Reader", "cat": "github", "desc": "Stiahne README a popis z vybraného GitHub repozitára"},
    {"id": "github_releases", "name": "GitHub Releases/Topics", "cat": "github", "desc": "Skontroluje verzie, hviezdičky a jazyk repozitára na GitHube"},
    {"id": "wiki_search", "name": "Slovenská Wikipédia", "cat": "web", "desc": "Hľadá encyklopedické články na sk.wikipedia.org"},
    {"id": "web_search", "name": "DuckDuckGo SK Search", "cat": "web", "desc": "Vyhľadáva slovenské webstránky (sk-sk, bez cudzieho šumu)"},
    {"id": "fetch_webpage", "name": "Web Page Extractor", "cat": "web", "desc": "Stiahne a vyčistí text z ľubovoľného URL odkazu"},
    {"id": "inline_rag", "name": "Citation RAG Analyzer", "cat": "web", "desc": "Analyzuje zadané zdroje [1][2] a vytvorí citovanú odpoveď"},
    {"id": "slovak_news_teraz", "name": "Teraz.sk RSS", "cat": "news", "desc": "Aktuálne správy TASR zo Slovenska"},
    {"id": "slovak_news_aktuality", "name": "Aktuality.sk RSS", "cat": "news", "desc": "Aktuálne domáce a svetové spravodajstvo"},
    {"id": "weather_forecast", "name": "Open-Meteo Forecast", "cat": "weather", "desc": "Aktuálne počasie a 3-dňová predpoveď pre mestá"},
    {"id": "uv_wind_alert", "name": "Meteo Comfort Check", "cat": "weather", "desc": "Odporúčanie oblečenia podľa pocitovej teploty a vetra"},
    {"id": "currency_ecb", "name": "ECB Currency Rates", "cat": "math", "desc": "Živé menové kurzy Európskej centrálnej banky"},
    {"id": "math_eval", "name": "Scientific AST Calc", "cat": "math", "desc": "Bezpečný vedecký výpočet (sqrt, sin, cos, log, mocniny)"},
    {"id": "unit_convert", "name": "Unit Converter", "cat": "math", "desc": "Prevod jednotiek dĺžky, hmotnosti, objemu a teploty"},
    {"id": "percentage_calc", "name": "Percentage & DPH Calc", "cat": "math", "desc": "Výpočet percent, zliav a slovenskej DPH (23 % / 5 %)"},
    {"id": "gif_search", "name": "GIF Finder", "cat": "media", "desc": "Vyhľadá bezpečné HTTPS animované GIFy"},
    {"id": "image_search", "name": "Image Finder", "cat": "media", "desc": "Vyhľadá bezpečné HTTPS obrázky"},
    {"id": "slovak_grammar_check", "name": "Pravopisný korektor", "cat": "lang", "desc": "Opraví i/y, dĺžne a mäkčene"},
    {"id": "stur_orthography_polish", "name": "Štúr Spisovný Filter", "cat": "lang", "desc": "Upraví text do spisovnej, kultivovanej slovenčiny"},
    {"id": "text_summarize", "name": "Extractive Summarizer", "cat": "lang", "desc": "Zhrnie dlhší slovenský text do hlavných bodov"},
    {"id": "keyword_extract", "name": "Slovak Stemmer/BM25", "cat": "lang", "desc": "Extrahuje kľúčové kmene slov zo slovenského textu"},
    {"id": "sentiment_empathy", "name": "Emotion & Empathy", "cat": "chat", "desc": "Rozpozná náladu a prispôsobí ľudský tón odpovede"},
    {"id": "date_time_sk", "name": "SK Date & Holiday", "cat": "system", "desc": "Aktuálny čas, december 2026 kontext a slovenské sviatky"},
    {"id": "slovak_nameday", "name": "Slovenské meniny", "cat": "system", "desc": "Zistí aktuálne slovenské meniny pre dnešný deň"},
    {"id": "word_stats", "name": "Text Metrics Analyzer", "cat": "dev", "desc": "Spočíta slová, znaky, vety a odhad času čítania"},
    {"id": "password_gen", "name": "Secure Password Gen", "cat": "dev", "desc": "Vygeneruje kryptograficky silné heslo"},
    {"id": "uuid_gen", "name": "UUIDv4 Generator", "cat": "dev", "desc": "Vygeneruje jedinečný UUIDv4 identifikátor"},
    {"id": "hash_text", "name": "SHA-256 / MD5 Hasher", "cat": "dev", "desc": "Vypočíta kryptografický hash zadaného textu"},
    {"id": "base64_codec", "name": "Base64 Encoder/Decoder", "cat": "dev", "desc": "Zakóduje alebo dekóduje text v Base64"},
    {"id": "json_formatter", "name": "JSON Validator", "cat": "dev", "desc": "Overí a pekne naformátuje JSON reťazec"},
    {"id": "url_inspector", "name": "URL Inspector", "cat": "dev", "desc": "Rozoberie doménu, cestu a parametre URL odkazu"},
    {"id": "slovak_geo_facts", "name": "Slovakia Knowledge Base", "cat": "facts", "desc": "Overené základné fakty o Slovensku"},
    {"id": "memory_context", "name": "Multi-Turn Memory", "cat": "system", "desc": "Udržiava tému a kontext predchádzajúcich správ"},
    {"id": "training_telemetry", "name": "RTX 5060 Ti Telemetry", "cat": "system", "desc": "Živé štatistiky tréningu modelu a spätnej väzby"},
    {"id": "dev_container", "name": "Dev Preview Sandbox", "cat": "dev", "desc": "Vytvorí a otestuje živú webovú aplikáciu na /web/<nazov>/"},
    {"id": "slovak_dictation", "name": "Slovenský diktát", "cat": "lang", "desc": "Vytvorí diktát na i/y a vybrané slová s riešením"},
]

SK_DEC_MENINY = {
    1: "Edmund", 2: "Bibiána", 3: "Oldrich", 4: "Barbora", 5: "Oto",
    6: "Mikuláš", 7: "Ambróz", 8: "Marína", 9: "Izabela", 10: "Radúz",
    11: "Hilda", 12: "Otília", 13: "Lucia", 14: "Branislava, Bronislava", 15: "Ivica",
    16: "Albína", 17: "Kornélia", 18: "Sláva", 19: "Judita", 20: "Dagmara",
    21: "Bohdan", 22: "Adela", 23: "Nadežda", 24: "Adam a Eva (Štedrý deň)",
    25: "1. sviatok vianočný", 26: "Štefan", 27: "Filoména", 28: "Ivana",
    29: "Milada", 30: "Dávid", 31: "Silvester",
}


async def run_github_research(query: str) -> Tuple[str, List[dict]]:
    """Inspect explicit GitHub owner/repo or search public repos + README + latest release."""
    assert http_client is not None
    gh_headers = {"Accept": "application/vnd.github+json", "User-Agent": "SlovakAI-GitHubTool/1.0"}

    # Check if user specified github.com/owner/repo or owner/repo
    m_repo = re.search(r"(?:(?:https?://)?(?:www\.)?github\.com/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", query, flags=re.IGNORECASE)
    explicit_repo = None
    if m_repo:
        cand = m_repo.group(1).rstrip("/")
        if "/" in cand and not cand.startswith(("web/", "app/", "demo/")):
            explicit_repo = cand

    items: List[dict] = []
    gh_q = ""
    if explicit_repo:
        try:
            r = await http_client.get(f"https://api.github.com/repos/{explicit_repo}", headers=gh_headers, timeout=5.0)
            if r.status_code == 200:
                items = [r.json()]
        except Exception:
            items = []

    if not items:
        gh_stop = {
            "pre", "na", "do", "v", "s", "a", "ako", "si", "mi", "sa", "agent", "tool", "tools",
            "najdi", "hladaj", "pozri", "vyhladaj", "skontroluj", "pouzit", "github", "githube",
            "githubu", "repo", "repozitar", "repozitara", "popularny", "dobry", "nejaky", "projekt",
        }
        words = [w for w in WORD_RE.findall(normalize_ascii_sk(query)) if w not in gh_stop][:5]
        gh_q = " ".join(words).strip() or "slovak nlp python"
        try:
            r = await http_client.get(
                "https://api.github.com/search/repositories",
                params={"q": gh_q, "sort": "stars", "order": "desc", "per_page": 3},
                headers=gh_headers,
                timeout=5.0,
            )
            items = (r.json().get("items") or []) if r.status_code == 200 else []
        except Exception:
            items = []

    if not items:
        return f"### GitHub nástroje\n\nPre dopyt `{explicit_repo or gh_q}` sa momentálne nepodarilo načítať verejné GitHub repozitáre.", []

    sources: List[dict] = []
    heading = f"### GitHub repozitár `{explicit_repo}`" if explicit_repo else f"### GitHub repozitáre pre `{gh_q}`"
    lines = [heading]
    for idx, repo in enumerate(items[:3], 1):
        full_name = repo.get("full_name", "")
        html_url = repo.get("html_url", "")
        stars = repo.get("stargazers_count", 0)
        forks = repo.get("forks_count", 0)
        lang = repo.get("language") or "Rôzne"
        desc = clean_web_text(repo.get("description") or "Bez popisu.")
        sources.append({"id": idx, "title": f"GitHub: {full_name}", "url": html_url, "domain": "github.com", "is_sk": False})
        lines.append(f"- **[{full_name}]({html_url})** (`{lang}` · {stars:,} hviezd · {forks:,} forkov): {desc} [{idx}]")

    top_repo = items[0]
    full_name = top_repo.get("full_name", "")
    branch = top_repo.get("default_branch", "main")
    if full_name:
        # Latest release + top files + README in parallel
        async def _get_readme() -> str:
            for br in dict.fromkeys([branch, "main", "master"]):
                try:
                    rm = await http_client.get(f"https://raw.githubusercontent.com/{full_name}/{br}/README.md", timeout=4.0)
                    if rm.status_code == 200 and rm.text.strip():
                        return " ".join(clean_web_text(rm.text[:1600]).split()[:45])
                except Exception:
                    pass
            return ""

        async def _get_release() -> str:
            try:
                rel = await http_client.get(f"https://api.github.com/repos/{full_name}/releases/latest", headers=gh_headers, timeout=4.0)
                if rel.status_code == 200:
                    tag = rel.json().get("tag_name") or ""
                    return tag
            except Exception:
                pass
            return ""

        async def _get_files() -> List[str]:
            try:
                ct = await http_client.get(f"https://api.github.com/repos/{full_name}/contents", headers=gh_headers, timeout=4.0)
                if ct.status_code == 200 and isinstance(ct.json(), list):
                    return [f.get("name", "") for f in ct.json()[:8] if f.get("name")]
            except Exception:
                pass
            return []

        snippet, rel_tag, top_files = await asyncio.gather(_get_readme(), _get_release(), _get_files())
        if rel_tag:
            lines.append(f"- **Posledné vydanie (release):** `{rel_tag}`")
        if top_files:
            lines.append(f"- **Štruktúra koreňa:** {', '.join(f'`{n}`' for n in top_files)}")
        if snippet:
            lines.append(f"\n**Náhľad README ({full_name}):** {snippet}… [1]")
    return "\n".join(lines), sources


def run_utility_tool(tool_id: str, query: str) -> Optional[str]:
    import base64
    import hashlib
    import secrets
    import uuid

    q = query.strip()
    if tool_id == "password_gen":
        pw = "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#$%&*-_") for _ in range(18))
        return f"### Vygenerované bezpečné heslo\n\n`{pw}`\n\n*(18 znakov, kryptograficky náhodné)*"
    if tool_id == "uuid_gen":
        return f"### UUIDv4\n\n`{uuid.uuid4()}`"
    if tool_id == "hash_text":
        payload = re.sub(r"^(?:sha256|md5|hash)\s*[:\-]?\s*", "", q, flags=re.IGNORECASE).strip() or q
        s256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        md5h = hashlib.md5(payload.encode("utf-8")).hexdigest()
        return f"### Kryptografický hash\n\n- **SHA-256:** `{s256}`\n- **MD5:** `{md5h}`"
    if tool_id == "base64_codec":
        if "dekod" in normalize_ascii_sk(q) or "decode" in q.lower():
            raw = re.sub(r"^(?:base64|dekoduj|decode)\s*[:\-]?\s*", "", q, flags=re.IGNORECASE).strip()
            try:
                dec = base64.b64decode(raw).decode("utf-8", errors="replace")
                return f"### Base64 dekódované\n\n`{dec}`"
            except Exception:
                return "Neplatný Base64 vstup na dekódovanie."
        raw = re.sub(r"^(?:base64|zakoduj|encode)\s*[:\-]?\s*", "", q, flags=re.IGNORECASE).strip() or q
        enc = base64.b64encode(raw.encode("utf-8")).decode("ascii")
        return f"### Base64 zakódované\n\n`{enc}`"
    if tool_id == "json_formatter":
        m = re.search(r"(\{.*\}|\[.*\])", q, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(1))
                pretty = json.dumps(parsed, ensure_ascii=False, indent=2)
                return f"### Validný JSON\n\n```json\n{pretty}\n```"
            except Exception as exc:
                return f"### Neplatný JSON\n\nChyba syntaxe: `{exc}`"
    if tool_id in {"date_time_sk", "slovak_nameday"}:
        now = time.localtime()
        day = now.tm_mday
        meniny = SK_DEC_MENINY.get(day, "slovenský kalendár")
        return f"### Dnešný kontext (december 2026)\n\n- **Obdobie:** {day}. december 2026 (zima)\n- **Meniny na Slovensku:** **{meniny}**"
    if tool_id == "word_stats":
        words = WORD_RE.findall(q)
        return f"### Štatistika textu\n\n- **Počet slov:** `{len(words)}`\n- **Počet znakov:** `{len(q)}`"
    if tool_id == "percentage_calc":
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:z|zo|of)\s*(\d+(?:[.,]\d+)?)", q.lower())
        if m:
            pct = float(m.group(1).replace(",", "."))
            base = float(m.group(2).replace(",", "."))
            res = round(base * (pct / 100.0), 4)
            return f"### Výpočet percent\n\n`{pct} %` z `{base}` = **`{res}`**"
    if tool_id == "training_telemetry":
        tr = _read_training_status()
        return (
            f"### Živá telemetria tréningu\n\n"
            f"- **Fáza:** `{tr.get('stage')}` · **Krok:** `{tr.get('step')}/{tr.get('max_steps')}` (`{tr.get('percent')}%`)\n"
            f"- **Loss / Val:** `{tr.get('loss')}` / `{tr.get('val_loss')}` · **Rýchlosť:** `{tr.get('tok_s')}` tok/s\n"
            f"- **Web SFT príspevky:** `{tr.get('web_feedback_count', 0)}`"
        )
    if tool_id == "url_inspector":
        m_u = URL_RE.search(q)
        if m_u:
            pu = urlparse(m_u.group(0))
            return f"### Analýza URL\n\n- **Schéma:** `{pu.scheme}`\n- **Doména:** `{pu.netloc}`\n- **Cesta:** `{pu.path or '/'}`\n- **Parametre:** `{pu.query or '(žiadne)'}`"
    if tool_id == "keyword_extract":
        stems = list(dict.fromkeys(tokenize_slovak_stems(q)))[:12]
        if stems:
            return f"### Kľúčové slovenské kmene\n\n`{', '.join(stems)}`"
    return None


def _find_taught_answer(query: str) -> Optional[str]:
    """Return a matching web-taught Slovak answer immediately when user taught a better reply."""
    if not FEEDBACK_FILE.is_file():
        return None
    q_norm = normalize_ascii_sk(query).rstrip("?!., ")
    q_stems = set(tokenize_slovak_stems(query))
    best_ans: Optional[str] = None
    best_score = 0.0
    try:
        lines = FEEDBACK_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in reversed(lines[-500:]):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("rating") != "teach":
                continue
            u = (row.get("user") or "").strip()
            a = (row.get("assistant") or "").strip()
            if not u or not a:
                continue
            u_norm = normalize_ascii_sk(u).rstrip("?!., ")
            if u_norm == q_norm:
                return a
            if q_stems:
                u_stems = set(tokenize_slovak_stems(u))
                if u_stems:
                    jacc = len(q_stems & u_stems) / len(q_stems | u_stems)
                    if jacc >= 0.80 and jacc > best_score:
                        best_score = jacc
                        best_ans = a
    except Exception:
        return None
    return best_ans


class PreviewCreatePayload(BaseModel):
    kind: Literal["web", "app", "demo"] = "web"
    name: str = Field(..., min_length=2, max_length=40)
    html: str = Field(..., min_length=20, max_length=128000)


def _sanitize_slug(raw: str) -> str:
    s = normalize_ascii_sk(raw)
    s = re.sub(r"[^a-z0-9_-]+", "-", s).strip("-_")
    return s[:36] or "projekt"


def _list_previews() -> List[dict]:
    items: List[dict] = []
    if not PREVIEWS_DIR.is_dir():
        return items
    for kind_dir in sorted(PREVIEWS_DIR.iterdir()):
        if not kind_dir.is_dir() or kind_dir.name not in {"web", "app", "demo"}:
            continue
        for proj in sorted(kind_dir.iterdir()):
            idx = proj / "index.html"
            if proj.is_dir() and idx.is_file():
                st = idx.stat()
                items.append({
                    "kind": kind_dir.name,
                    "name": proj.name,
                    "url": f"/{kind_dir.name}/{proj.name}/",
                    "size_bytes": st.st_size,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(st.st_mtime)),
                })
    return items


def _save_dev_preview(kind: str, name: str, html_code: str) -> dict:
    if kind not in {"web", "app", "demo"}:
        kind = "web"
    slug = _sanitize_slug(name)
    existing = _list_previews()
    if len(existing) >= 30 and not any(x["kind"] == kind and x["name"] == slug for x in existing):
        raise ValueError("Limit 30 náhľadov dosiahnutý; vymažte starší projekt v sekcii Nástroje.")
    target_dir = PREVIEWS_DIR / kind / slug
    target_dir.mkdir(parents=True, exist_ok=True)
    idx_file = target_dir / "index.html"
    idx_file.write_text(html_code, encoding="utf-8")
    os.chmod(PREVIEWS_DIR, 0o755)
    os.chmod(PREVIEWS_DIR / kind, 0o755)
    os.chmod(target_dir, 0o755)
    os.chmod(idx_file, 0o644)
    return {
        "kind": kind,
        "name": slug,
        "url": f"/{kind}/{slug}/",
        "full_url": f"https://ai.liljohnny.xyz/{kind}/{slug}/",
        "size_bytes": idx_file.stat().st_size,
        "smoke_ok": "<html" in html_code.lower() and "</html>" in html_code.lower(),
    }


def run_dev_container_from_prompt(query: str) -> Tuple[str, List[dict]]:
    qa = normalize_ascii_sk(query)
    kind = "app" if "/app/" in qa else ("demo" if "/demo/" in qa else "web")
    m_path = re.search(r"/(web|app|demo)/([a-z0-9_-]{2,36})", qa)
    if m_path:
        kind, slug = m_path.group(1), _sanitize_slug(m_path.group(2))
    elif "kalkulack" in qa:
        slug = "kalkulacka"
    elif any(k in qa for k in ("kaviaren", "kav", "cafe")):
        slug = "kaviaren"
    elif any(k in qa for k in ("todo", "ulohy", "zoznam")):
        slug = "ulohy"
    elif any(k in qa for k in ("casovac", "timer", "stopky")):
        slug = "casovac"
    else:
        words = [w for w in WORD_RE.findall(qa) if w not in {"vytvor", "web", "stranku", "app", "preview", "container", "dev", "na", "pre", "mi", "slovensky"}]
        slug = _sanitize_slug("-".join(words[:2]) if words else "sandbox")

    is_calc = "kalkulack" in qa
    is_todo = any(k in qa for k in ("todo", "ulohy", "zoznam"))
    title_sk = "Slovenská Kalkulačka" if is_calc else ("Zoznam úloh" if is_todo else f"Náhľad: {slug}")

    if is_calc:
        body_html = """<div class="card"><h1>Kalkulačka</h1><input id="disp" readonly value="0"/><div class="grid"><button onclick="add('7')">7</button><button onclick="add('8')">8</button><button onclick="add('9')">9</button><button onclick="add('/')">/</button><button onclick="add('4')">4</button><button onclick="add('5')">5</button><button onclick="add('6')">6</button><button onclick="add('*')">*</button><button onclick="add('1')">1</button><button onclick="add('2')">2</button><button onclick="add('3')">3</button><button onclick="add('-')">-</button><button onclick="clr()">C</button><button onclick="add('0')">0</button><button onclick="eq()">=</button><button onclick="add('+')">+</button></div></div><script>const d=document.getElementById('disp');function add(v){d.value=d.value==='0'?v:d.value+v}function clr(){d.value='0'}function eq(){try{d.value=Function('return '+d.value)()}catch{d.value='Chyba'}}</script>"""
    elif is_todo:
        body_html = """<div class="card"><h1>Úlohy na dnes</h1><div class="row"><input id="inp" placeholder="Nová úloha..."/><button onclick="addT()">Pridať</button></div><ul id="list"></ul></div><script>const inp=document.getElementById('inp'),ul=document.getElementById('list');function addT(){if(!inp.value.trim())return;const li=document.createElement('li');li.textContent=inp.value;li.onclick=()=>li.classList.toggle('done');ul.appendChild(li);inp.value='';}</script>"""
    else:
        body_html = f"""<div class="card"><span class="tag">/{kind}/{slug}/</span><h1>{html.escape(title_sk)}</h1><p>Živý testovací kontajner vytvorený cez Slovak AI v spisovnej slovenčine (december 2026).</p><button onclick="document.getElementById('out').textContent='Test prebehol úspešne · ' + new Date().toLocaleTimeString('sk-SK')">Spustiť rýchly test</button><p id="out" class="muted"></p></div>"""

    full_html = f"""<!DOCTYPE html>
<html lang="sk">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title_sk)}</title>
<style>
  body{{margin:0;min-height:100vh;display:grid;place-items:center;font-family:system-ui,-apple-system,sans-serif;background:#0e1117;color:#e8ecf4;padding:16px}}
  .card{{width:min(420px,100%);background:#161b24;border:1px solid #2a3242;border-radius:18px;padding:22px;box-shadow:0 16px 40px rgba(0,0,0,.35)}}
  h1{{margin:8px 0 12px;font-size:20px}} .tag{{font-size:12px;color:#7ca4ff;font-family:monospace}}
  .muted{{color:#94a3b8;font-size:13px;min-height:20px}}
  input{{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:10px;border:1px solid #2a3242;background:#0e1117;color:#fff;font-size:16px;margin-bottom:10px}}
  button{{padding:10px 14px;border-radius:10px;border:1px solid #3b4863;background:#232b3a;color:#fff;font-weight:600;cursor:pointer}}
  button:hover{{border-color:#7ca4ff}} .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}
  .row{{display:flex;gap:8px}} .row input{{margin:0;flex:1}} ul{{padding-left:18px}} li{{cursor:pointer;margin:6px 0}} li.done{{text-decoration:line-through;opacity:.55}}
</style>
</head>
<body>
{body_html}
</body>
</html>"""

    info = _save_dev_preview(kind, slug, full_html)
    src = [{"id": 1, "title": title_sk, "url": info["full_url"], "domain": "ai.liljohnny.xyz", "is_sk": True}]
    md = (
        f"### Dev Preview vytvorený\n\n"
        f"- **Cesta:** `{info['url']}`\n"
        f"- **Živý odkaz:** [{info['full_url']}]({info['full_url']}) [1]\n"
        f"- **Veľkosť:** `{info['size_bytes']} B` · **Kontrola HTML:** `{'OK' if info['smoke_ok'] else 'Chyba'}`"
    )
    return md, src


def polish_stur_grammar(text: str) -> str:
    """Ensure cultured, strictly grammatical spisovná slovenčina for the Štúr model profile."""
    out = re.sub(r"[😄👋🎉❄️🤖🔬🪶⚡💬💻👍🎓]\s*", "", text)
    out = re.sub(r"\*\*\s+", "**", out)
    out = re.sub(r"\bPohoda\b\.?", "V poriadku.", out)
    out = re.sub(r"\bHej,\s*", "Rozumiem, ", out)
    out = re.sub(r"\bpokec\b", "rozhovor", out, flags=re.IGNORECASE)
    out = re.sub(r"\bpokecat\b", "porozprávať sa", out, flags=re.IGNORECASE)
    out = re.sub(r"\bKlasika\b\.?", "Poznám túto situáciu.", out)
    out = re.sub(r"\bsuper\b", "výborne", out, flags=re.IGNORECASE)
    out = re.sub(r"\bnazdar\b|\bcau\b", "Dobrý deň", out, flags=re.IGNORECASE)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def suggest_followups(tool: str, query: str) -> List[str]:
    if tool in {"wiki", "search", "research"}:
        return ["Vysvetli to jednoduchšie", "Pridaj k tomu obrázok", "Choď ešte viac do hĺbky"]
    if tool == "media":
        return ["Viac", "Pošli niečo vtipné"]
    if tool == "weather":
        return ["Aké sú dnes správy?", "Čo si mám obliecť?"]
    if tool == "agent":
        return ["Zhrň to do 3 bodov", "Aké sú dnes správy na Slovensku?"]
    if tool == "chat":
        return ["Aký máš názor na AI?", "Povedz niečo vtipné", "Daj mi náhodnú výzvu"]
    return ["Aké sú dnes správy?", "Kto si a čo vieš?"]


def run_extractive_summary(query: str) -> str:
    cleaned = re.sub(r"^(zhr[nň]|sumarizuj|skr[aá][tť])(\s+text)?\s*[:\-]?\s*", "", query.strip(), flags=re.IGNORECASE)
    sents = [s.strip() for s in SENT_SPLIT_RE.split(cleaned) if len(s.strip()) >= 15]
    if len(sents) >= 2:
        bullets = "\n".join(f"- {s}" for s in sents[:3])
        return f"### Stručné zhrnutie\n\n{bullets}"
    return f"### Stručné zhrnutie\n\n{cleaned}"


def run_basic_slovak_qa(query: str) -> Optional[str]:
    qa = normalize_ascii_sk(query)
    if "hlavne mesto" in qa and "slovensk" in qa:
        return "### Hlavné mesto Slovenska\n\nHlavným mestom Slovenskej republiky je **Bratislava**. Leží na juhozápade krajiny na rieke **Dunaj** a je najväčším mestom Slovenska."
    if "najvyssi vrch" in qa and ("slovensk" in qa or "tat" in qa):
        return "### Najvyšší vrch Slovenska\n\nNajvyšším vrchom na Slovensku je **Gerlachovský štít** vo Vysokých Tatrách s nadmorskou výškou **2 654 m n. m.**."
    if "kolko dni" in qa and "tyzden" in qa:
        return "### Dni v týždni\n\nTýždeň má **sedem dní**:\n- pondelok, utorok, streda, štvrtok, piatok, sobota a nedeľa."
    if "kolko mesiacov" in qa and "rok" in qa:
        return "### Mesiace v roku\n\nRok má **dvanásť mesiacov**, od januára po december."
    if "rocne obdobia" in qa:
        return "### Ročné obdobia\n\nŠtyri ročné obdobia sú **jar**, **leto**, **jeseň** a **zima**."
    if "farby" in qa and "vlajk" in qa and "slovensk" in qa:
        return "### Slovenská vlajka\n\nSlovenská vlajka má tri vodorovné pruhy v poradí **biela**, **modrá** a **červená** a v prednej časti štátny znak Slovenska."
    return None


def run_fallback_proofread(query: str) -> str:
    text = re.sub(r"^(oprav(\s+text)?|skontroluj(\s+text)?)\s*[:\-]?\s*", "", query.strip(), flags=re.IGNORECASE)
    replacements = [
        (r"\bVcera\b", "Včera"), (r"\bvcera\b", "včera"),
        (r"\bsmé\b", "sme"), (r"\bbiť\b", "boli"), (r"\bbit\b", "byť"),
        (r"\btatrach\b", "Tatrách"), (r"\bTatrach\b", "Tatrách"),
        (r"\bkrasni\b", "krásny"), (r"\bkrasny\b", "krásny"),
        (r"\bvychod\b", "východ"), (r"\bslovensky\b", "slovenský"),
        (r"\bjazik\b", "jazyk"), (r"\bvisoku\b", "vysokú"),
        (r"\bhoramy\b", "horami"), (r"\buroven\b", "úroveň"),
    ]
    out = text
    for pat, rep in replacements:
        out = re.sub(pat, rep, out)
    return f"### Opravený text\n\n{out}"


def run_inline_rag_extract(query: str) -> str:
    parts = re.split(r"\botázka\s*:\s*", query, maxsplit=1, flags=re.IGNORECASE)
    sources_block = parts[0]
    question = parts[1].strip() if len(parts) > 1 else ""
    hits: List[SearchHit] = []
    texts: List[str] = []
    for line in sources_block.splitlines():
        m = re.match(r"^\s*\[(\d+)\]\s*(.+)$", line)
        if m:
            txt = m.group(2).strip()
            hits.append(SearchHit(title=f"Zdroj {m.group(1)}", url="", domain="inline", snippet=txt, is_sk=True))
            texts.append(txt)
    if not hits:
        return "V zadaných zdrojoch sa nenašli žiadne očíslované body `[1]`."
    if question:
        ctx, _ = compress_rag_context(question, hits, texts)
        if ctx:
            return synthesize_formatted_answer(question, ctx, [])
    return "### Odpoveď zo zdrojov\n\n" + "\n".join(f"- {t} [{i}]" for i, t in enumerate(texts, 1))


def _is_short_definition_query(query: str) -> bool:
    qa = normalize_ascii_sk(query)
    return any(
        k in qa
        for k in ("definici", "definuj", "kratk", "v skratke", "v 2 vet", "v 3 vet", "strucne", "2 vety", "3 vety")
    )


def synthesize_formatted_answer(query: str, rag_context: str, sources: List[dict]) -> str:
    """Format BM25-extracted Slovak facts into clean natural Slovak without raw web noise."""
    if not rag_context.strip():
        return "Nepodarilo sa nájsť čisté slovenské zdroje k tomuto dopytu. Skús otázku položiť konkrétnejšie po slovensky."

    short_def = _is_short_definition_query(query)
    raw_title = sources[0]["title"] if sources else "Vysvetlenie"
    lead_title = clean_web_text(raw_title).replace(" — Wikipédia", "").strip() or "Vysvetlenie"

    collected_sents: List[str] = []
    for raw_line in rag_context.splitlines():
        raw_line = raw_line.strip()
        m = re.match(r"^\[(\d+)\]\s*[^:]+:\s*(.+)$", raw_line)
        if not m:
            continue
        sid, content = m.group(1), clean_web_text(m.group(2))
        sents = [clean_web_text(s) for s in SENT_SPLIT_RE.split(content) if len(s.strip()) >= 25]
        for s in sents:
            if not is_clean_slovak_sentence(s):
                continue
            if not s.endswith((".", "!", "?")):
                s += "."
            collected_sents.append(f"{s} [{sid}]")

    if not collected_sents:
        return "Nenašiel som čisté slovenské vety bez cudzojazyčného šumu. Skús otázku upresniť."

    if short_def:
        return " ".join(collected_sents[:3])

    sections: List[str] = [f"### {lead_title}"]
    for s in sources:
        img = s.get("image_url")
        if img and img.startswith("https://") and s.get("is_sk"):
            safe_alt = lead_title.replace("[", "").replace("]", "")[:80]
            sections.append(f"\n![{safe_alt}]({img})")
            break

    sections.append(f"\n{collected_sents[0]}")
    if len(collected_sents) > 1:
        sections.append("\n**Podrobnosti:**")
        sections.extend(f"- {s}" for s in collected_sents[1:4])

    return "\n".join(sections)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


TRAINING_QUIZ_PROMPTS = [
    {"prompt": "Oprav text: Biť či nebiť v tatrach s kamarátmy, keď pršalo a mi sme išli domov?", "hint": "Zameraj sa na y/i v 'byť', 'Tatrách', 'kamarátmi', 'my'."},
    {"prompt": "Vysvetli po slovensky, čo sú vybrané slová po P a uveď 3 príklady.", "hint": "Napr. pýcha, pýtať sa, pysk, kopyto..."},
    {"prompt": "Napíš krátku definíciu toho, kto bol Ľudovít Štúr.", "hint": "Kodifikátor spisovnej slovenčiny v roku 1843."},
    {"prompt": "Oprav text: Slovensky jazik ma visoku uroven a my smé na neho hrdy.", "hint": "Oprav y/i a dlhé samohlásky."},
    {"prompt": "Prečo je Bratislava dôležitým mestom Slovenska? Napíš 2 vety.", "hint": "Hlavné mesto, Dunaj, parlament a univerzity."},
]


class TrainingStatusPayload(BaseModel):
    stage: str = Field(..., max_length=64)
    step: int = Field(default=0, ge=0)
    max_steps: int = Field(default=8000, ge=1)
    loss: Optional[float] = None
    val_loss: Optional[float] = None
    ppl: Optional[float] = None
    tok_s: Optional[float] = None
    gpu: str = Field(default="RTX 5060 Ti 16GB", max_length=64)
    updated_at: Optional[str] = None


class FeedbackPayload(BaseModel):
    query: str = Field(..., min_length=2, max_length=800)
    assistant: str = Field(..., min_length=2, max_length=1500)
    rating: Literal["good", "teach"] = "teach"
    tool: str = Field(default="chat", max_length=32)


def _count_feedback() -> int:
    if not FEEDBACK_FILE.is_file():
        return 0
    try:
        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return 0


def _read_training_status() -> dict:
    base = {
        "version": APP_VERSION,
        "stage": "pretrain",
        "step": 0,
        "max_steps": 8000,
        "percent": 0.0,
        "loss": None,
        "val_loss": None,
        "ppl": None,
        "tok_s": None,
        "gpu": "RTX 5060 Ti 16GB",
        "web_feedback_count": _count_feedback(),
        "updated_at": None,
    }
    if TRAINING_STATUS_FILE.is_file():
        try:
            saved = json.loads(TRAINING_STATUS_FILE.read_text(encoding="utf-8"))
            base.update(saved)
            base["version"] = APP_VERSION
            base["web_feedback_count"] = _count_feedback()
        except Exception:
            pass
    return base


@app.get("/v1/health")
async def health() -> dict:
    assert http_client is not None
    llama_ready = False
    try:
        r = await http_client.get(f"{LLAMA_URL}/health", timeout=1.5)
        llama_ready = r.status_code == 200
    except Exception:
        llama_ready = False
    return {
        "status": "ok",
        "version": APP_VERSION,
        "llama_ready": llama_ready,
        "helper_url": HELPER_URL or None,
        "training": _read_training_status(),
        "agent_tools_count": len(AGENT_TOOLS),
        "tools": [
            "auto", "flash", "stur", "kamarat", "kodek", "research", "agent",
            "identity", "search", "wiki", "media", "news",
            "weather", "calc", "fetch_url", "proofread", "summarize", "chat",
        ],
    }


@app.get("/v1/tools")
async def list_agent_tools() -> dict:
    return {"count": len(AGENT_TOOLS), "tools": AGENT_TOOLS}


@app.get("/v1/previews")
async def list_previews() -> dict:
    return {"items": _list_previews()}


@app.post("/v1/previews")
async def create_preview_endpoint(payload: PreviewCreatePayload) -> dict:
    try:
        return {"status": "ok", **_save_dev_preview(payload.kind, payload.name, payload.html)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/v1/previews/{kind}/{name}")
async def delete_preview_endpoint(kind: str, name: str) -> dict:
    import shutil

    if kind not in {"web", "app", "demo"}:
        raise HTTPException(status_code=400, detail="Neplatný typ náhľadu.")
    slug = _sanitize_slug(name)
    target = PREVIEWS_DIR / kind / slug
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Náhľad nebol nájdený.")
    shutil.rmtree(target)
    return {"status": "ok", "deleted": f"/{kind}/{slug}/"}


@app.get("/v1/training")
async def get_training() -> dict:
    return _read_training_status()


@app.post("/v1/training")
async def update_training(payload: TrainingStatusPayload, request: Request) -> dict:
    token = request.headers.get("x-train-token", "")
    if not TRAIN_SYNC_TOKEN or token != TRAIN_SYNC_TOKEN:
        raise HTTPException(status_code=403, detail="Neplatný tréningový token.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pct = round(min(100.0, (payload.step / max(1, payload.max_steps)) * 100.0), 1)
    data = {
        "stage": payload.stage,
        "step": payload.step,
        "max_steps": payload.max_steps,
        "percent": pct,
        "loss": payload.loss,
        "val_loss": payload.val_loss,
        "ppl": payload.ppl,
        "tok_s": payload.tok_s,
        "gpu": payload.gpu,
        "updated_at": payload.updated_at or time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    tmp = TRAINING_STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, TRAINING_STATUS_FILE)
    return {"status": "ok", **data}


@app.get("/v1/feedback/quiz")
async def feedback_quiz() -> dict:
    import random

    return random.choice(TRAINING_QUIZ_PROMPTS)


@app.get("/v1/feedback/list")
async def feedback_list(limit: int = 500) -> dict:
    items: List[dict] = []
    if FEEDBACK_FILE.is_file():
        for line in FEEDBACK_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-max(1, min(limit, 1000)):]:
            if line.strip():
                try:
                    items.append(json.loads(line))
                except Exception:
                    pass
    return {"count": len(items), "items": items}


@app.post("/v1/feedback")
async def submit_feedback(payload: FeedbackPayload, request: Request) -> dict:
    ip = _client_ip(request)
    allowed, retry_after = rate_limiter.check(f"fb:{ip}")
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Príliš veľa tréningových príspevkov. Skús o chvíľu.",
            headers={"Retry-After": str(retry_after)},
        )
    if is_foreign_prompt_blocked(payload.assistant):
        raise HTTPException(status_code=400, detail="Tréningové odpovede musia byť v slovenčine.")
    if _count_feedback() >= 5000:
        raise HTTPException(status_code=429, detail="Fronta pre dnešný tréning je plná.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "system": SYS_CHAT,
        "user": payload.query.strip(),
        "assistant": payload.assistant.strip(),
        "rating": payload.rating,
        "tool": payload.tool,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "ok", "web_feedback_count": _count_feedback()}


@app.post("/v1/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    ip = _client_ip(request)
    allowed, retry_after = rate_limiter.check(ip)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Príliš veľa požiadaviek. Skúste to znova o chvíľu.",
            headers={"Retry-After": str(retry_after)},
        )

    async def event_stream() -> AsyncIterator[str]:
        eff_query, forced_tool, seen_urls, followup_depth, ctx_note = _extract_history_context(req.query, req.history)
        profile = req.mode
        if forced_tool:
            selected_tool = forced_tool
        elif profile in {"auto", "flash", "stur"}:
            selected_tool = auto_route_prompt(eff_query)
        elif profile == "kamarat":
            if is_foreign_prompt_blocked(eff_query):
                selected_tool = "lang_guard"
            elif any(k in normalize_ascii_sk(eff_query) for k in ("diktat", "doplnovac", "vybrane slova")):
                selected_tool = "diktat"
            else:
                selected_tool = "chat"
        elif profile == "kodek":
            selected_tool = "lang_guard" if is_foreign_prompt_blocked(eff_query) else "agent"
        else:
            selected_tool = profile
        if req.strict_slovak and profile not in {"auto", "flash", "stur"} and is_foreign_prompt_blocked(eff_query):
            selected_tool = "lang_guard"

        enabled_set = set(req.enabled_tools) if req.enabled_tools is not None else {t["id"] for t in AGENT_TOOLS}

        tool_names_sk = {
            "research": "Deep Research",
            "agent": "Agentický režim",
            "dev_container": "Dev Preview Sandbox",
            "identity": "Identita Slovak AI",
            "lang_guard": "Len slovenčina",
            "inline_rag": "Analýza zadaných zdrojov",
            "news": "Slovenské správy",
            "media": "Obrázky a GIFy",
            "search": "Webové vyhľadávanie",
            "wiki": "Slovenská Wikipédia",
            "weather": "Počasie (Open-Meteo)",
            "calc": "Kalkulačka a meny",
            "fetch_url": "Čítanie odkazu",
            "proofread": "Jazykový korektor",
            "diktat": "Slovenský diktát",
            "summarize": "Zhrnutie textu",
            "chat": "Slovenský rozhovor",
        }
        if ctx_note:
            yield _sse(
                "status",
                {
                    "step": "context",
                    "tool": selected_tool,
                    "label": "Kontext konverzácie",
                    "thought": ctx_note,
                },
            )
        yield _sse(
            "status",
            {
                "step": "routing",
                "tool": selected_tool,
                "label": tool_names_sk.get(selected_tool, selected_tool),
                "thought": f"Rozpoznaný zámer → spúšťam nástroj **{tool_names_sk.get(selected_tool, selected_tool)}**.",
            },
        )

        # Tool approval gate when user enabled manual approval for powerful tools
        if req.require_approval and not req.approved and selected_tool in {"agent", "research", "dev_container", "fetch_url"}:
            preview_tools = [selected_tool]
            if selected_tool == "agent":
                preview_tools = ["github_search / web_search / dev_container (podľa plánu)"]
            yield _sse(
                "approval_required",
                {
                    "tool": selected_tool,
                    "tools": preview_tools,
                    "summary": f"Asistent chce spustiť **{tool_names_sk.get(selected_tool, selected_tool)}** pre zadanú požiadavku.",
                },
            )
            return

        if selected_tool == "dev_container":
            if "dev_container" not in enabled_set:
                yield _sse("meta", {"sources": [], "search_ms": 0, "mode": req.mode, "tool": "dev_container"})
                msg = "Nástroj **Dev Preview Sandbox** je momentálne vypnutý v sekcii **Nástroje**. Povoľte ho a skúste znova."
                yield _sse("token", {"text": msg, "tokens": 12, "tok_s": 40.0})
                yield _sse("done", {"tokens": 12, "tok_s": 40.0, "elapsed_ms": 5, "tool": "dev_container"})
                return
            t_dc = time.perf_counter()
            yield _sse("status", {"step": "working", "tool": "dev_container", "label": "Vytváram Dev Preview kontajner...", "thought": "Generujem responzívny HTML/CSS/JS kód, zapisujem ho do sandboxu a spúšťam kontrolu."})
            answer, dc_sources = run_dev_container_from_prompt(eff_query)
            search_ms = int((time.perf_counter() - t_dc) * 1000)
            yield _sse("meta", {"sources": dc_sources, "search_ms": search_ms, "mode": req.mode, "tool": "dev_container"})
            chunks = re.findall(r"\S+\s*", answer)
            for idx, chunk in enumerate(chunks, 1):
                yield _sse("token", {"text": chunk, "tokens": idx, "tok_s": 42.0})
                await asyncio.sleep(0.008)
            yield _sse("done", {"tokens": len(chunks), "tok_s": 42.0, "elapsed_ms": search_ms, "tool": "dev_container"})
            return

        # Multi-step Deep Research mode
        if selected_tool == "research":
            t_res = time.perf_counter()
            clean_topic = re.sub(
                r"^(?:sprav|urob|napis)?\s*(?:hlbkovy\s+)?(?:vyskum|analyzu|research)\s*(?:o|na\s+temu)?\s*[:\-]?\s*",
                "",
                eff_query,
                flags=re.IGNORECASE,
            ).strip() or eff_query
            yield _sse("status", {"step": "planning", "tool": "research", "label": "Plánujem hĺbkový výskum...", "thought": f"Rozkladám tému „{clean_topic}“ na Wikipédia + slovenský web."})
            wiki_task = search_slovak_wiki(clean_topic)
            ddg_task = search_duckduckgo(clean_topic, max_results=8)
            (w_hits, w_texts), d_hits = await asyncio.gather(wiki_task, ddg_task)
            d_hits = [h for h in d_hits if h.url not in seen_urls and all(h.url != wh.url for wh in w_hits)]
            yield _sse("status", {"step": "reading", "tool": "research", "label": f"Čítam {len(w_hits) + len(d_hits)} zdrojov...", "thought": f"Našiel som {len(w_hits)} článkov z Wikipédie a {len(d_hits)} webových odkazov. Extrahujem čistú slovenčinu."})
            d_texts = list(await asyncio.gather(*(fetch_and_extract(h) for h in d_hits[:4]))) if d_hits else []
            all_hits = w_hits + d_hits[:4]
            all_texts = w_texts + d_texts
            rag_ctx, res_sources = compress_rag_context(clean_topic, all_hits, all_texts, max_tokens=720)
            yield _sse("status", {"step": "synthesizing", "tool": "research", "label": "Zostavujem výskumnú správu...", "thought": f"Spájam overené fakty z {len(res_sources)} zdrojov do prehľadnej správy."})
            if rag_ctx:
                sents_cited: List[str] = []
                for raw_line in rag_ctx.splitlines():
                    m = re.match(r"^\[(\d+)\]\s*[^:]+:\s*(.+)$", raw_line.strip())
                    if not m:
                        continue
                    sid, content = m.group(1), clean_web_text(m.group(2))
                    for s in SENT_SPLIT_RE.split(content):
                        sc = clean_web_text(s)
                        if len(sc) >= 25 and is_clean_slovak_sentence(sc):
                            if not sc.endswith((".", "!", "?")):
                                sc += "."
                            sents_cited.append(f"{sc} [{sid}]")
                parts = [f"### Hĺbkový výskum: {clean_topic}"]
                for s in res_sources:
                    img = s.get("image_url")
                    if img and img.startswith("https://") and s.get("is_sk"):
                        parts.append(f"\n![{clean_topic[:60]}]({img})")
                        break
                if sents_cited:
                    parts.append(f"\n**Zhrnutie:** {sents_cited[0]}")
                if len(sents_cited) > 1:
                    parts.append("\n**Kľúčové zistenia:**")
                    parts.extend(f"- {s}" for s in sents_cited[1:6])
                doms = ", ".join(f"`{s['domain']}`" for s in res_sources[:4])
                if doms:
                    parts.append(f"\n**Overené zdroje:** {doms}")
                answer = "\n".join(parts)
            else:
                answer = f"### Hĺbkový výskum: {clean_topic}\n\nNepodarilo sa nájsť dostatok čistých slovenských zdrojov k tejto téme. Skús dopyt mierne spresniť."
            search_ms = int((time.perf_counter() - t_res) * 1000)
            yield _sse("meta", {"sources": res_sources, "search_ms": search_ms, "mode": req.mode, "tool": "research"})
            chunks = re.findall(r"\S+\s*", answer)
            for idx, chunk in enumerate(chunks, 1):
                yield _sse("token", {"text": chunk, "tokens": idx, "tok_s": 42.0})
                await asyncio.sleep(0.008)
            yield _sse("done", {"tokens": len(chunks), "tok_s": 42.0, "elapsed_ms": search_ms, "tool": "research"})
            return

        # Multi-tool Agentic Workflow mode (35 tools including GitHub repos & Dev sandbox)
        if selected_tool == "agent":
            t_ag = time.perf_counter()
            qa = normalize_ascii_sk(eff_query)
            planned: List[str] = []
            if any(k in qa for k in ("vytvor web", "vytvor stranku", "vytvor app", "dev container", "vytvor preview", "na /web/", "na /app/", "na /demo/")):
                planned.append("dev_container")
            if any(k in qa for k in ("github", "repo", "repozitar", "kniznic", "kod", "python", "javascript", "projekt", "open source", "opensource")) or profile == "kodek":
                planned.append("github_search")
            if any(k in qa for k in ("heslo", "password")):
                planned.append("password_gen")
            if "uuid" in qa:
                planned.append("uuid_gen")
            if any(k in qa for k in ("sha256", "md5", "hash")):
                planned.append("hash_text")
            if "base64" in qa:
                planned.append("base64_codec")
            if "json" in qa and ("{" in eff_query or "[" in eff_query):
                planned.append("json_formatter")
            if any(k in qa for k in ("pocet slov", "kolko slov", "statistika textu")):
                planned.append("word_stats")
            if any(k in qa for k in ("meniny", "sviatok", "dnesny datum", "kolkeho je")):
                planned.append("slovak_nameday")
            if any(k in qa for k in ("trening", "loss", "krok", "gpu", "rtx")):
                planned.append("training_telemetry")
            if "%" in eff_query and any(k in qa for k in (" z ", " zo ")):
                planned.append("percentage_calc")
            if any(k in qa for k in ("pocasie", "teplot", "predpoved", "obliect")):
                planned.append("weather")
            if any(k in qa for k in ("spravy", "novinky", "aktualit", "co sa stalo dnes")):
                planned.append("news")
            if any(k in qa for k in ("eur", "usd", "czk", "vypocitaj", "kolko je")):
                planned.append("calc")
            if any(k in qa for k in ("obrazok", "gif", "fotk")):
                planned.append("media")
            if any(k in qa for k in ("kto je", "co je", "vysvetli", "historia", "plan", "vikend", "vylet")) or not planned:
                planned.append("wiki")
            planned = [t for t in planned if t in enabled_set or t in {"weather", "news", "calc", "wiki", "media"}][:3]
            if not planned:
                planned = ["wiki"]

            yield _sse("status", {"step": "planning", "tool": "agent", "label": f"Agent plánuje ({len(planned)} z {len(AGENT_TOOLS)} nástrojov)...", "thought": f"Aktivovaných **{len(AGENT_TOOLS)} nástrojov** (vrátane GitHub API a Dev Sandboxu). Plán: **{' → '.join(planned)}**."})
            ag_sources: List[dict] = []
            ag_sections: List[str] = ["### Agentický prehľad"]

            for step_idx, step_tool in enumerate(planned, 1):
                yield _sse("status", {"step": "working", "tool": "agent", "label": f"Krok {step_idx}/{len(planned)}: {step_tool}", "thought": f"Spúšťam nástroj `{step_tool}`..."})
                if step_tool == "dev_container":
                    ans_d, src_d = run_dev_container_from_prompt(eff_query)
                    ag_sections.append(ans_d)
                    ag_sources.extend(src_d)
                    continue
                util_out = run_utility_tool(step_tool, eff_query)
                if util_out is not None:
                    ag_sections.append(util_out)
                elif step_tool == "github_search":
                    ans_g, src_g = await run_github_research(eff_query)
                    ag_sections.append(ans_g)
                    ag_sources.extend(src_g)
                elif step_tool == "weather":
                    ans_w, src_w = await run_weather(eff_query)
                    ag_sections.append(ans_w)
                    ag_sources.extend(src_w)
                elif step_tool == "news":
                    ans_n, src_n = await run_slovak_news(eff_query, seen_urls=seen_urls)
                    ag_sections.append(ans_n)
                    ag_sources.extend(src_n)
                elif step_tool == "calc":
                    ans_c, src_c = await run_calculator(eff_query)
                    ag_sections.append(ans_c)
                    ag_sources.extend(src_c)
                elif step_tool == "media":
                    ans_m, src_m = await run_media_search(eff_query, seen_urls=seen_urls)
                    ag_sections.append(ans_m)
                    ag_sources.extend(src_m)
                else:
                    wh, wt = await search_slovak_wiki(eff_query)
                    if not wh:
                        dh = await search_duckduckgo(eff_query, max_results=5)
                        dt = list(await asyncio.gather(*(fetch_and_extract(h) for h in dh[:3]))) if dh else []
                        wh, wt = dh[:3], dt
                    r_ctx, r_src = compress_rag_context(eff_query, wh, wt, max_tokens=420)
                    if r_ctx:
                        ag_sections.append(synthesize_formatted_answer(eff_query, r_ctx, r_src))
                        ag_sources.extend(r_src)

            # Re-number combined sources cleanly
            for i, s in enumerate(ag_sources, 1):
                s["id"] = i
            ag_sections.append("\n**Ďalší krok:** Môžem ktorúkoľvek časť rozpracovať podrobnejšie alebo upraviť plán.")
            answer = "\n\n".join(ag_sections)
            search_ms = int((time.perf_counter() - t_ag) * 1000)
            yield _sse("meta", {"sources": ag_sources[:6], "search_ms": search_ms, "mode": req.mode, "tool": "agent"})
            chunks = re.findall(r"\S+\s*", answer)
            for idx, chunk in enumerate(chunks, 1):
                yield _sse("token", {"text": chunk, "tokens": idx, "tok_s": 42.0})
                await asyncio.sleep(0.008)
            yield _sse("done", {"tokens": len(chunks), "tok_s": 42.0, "elapsed_ms": search_ms, "tool": "agent", "suggestions": suggest_followups("agent", eff_query)})
            return

        # Direct live-API tools + optional extractive fallback (off by default -> real neural llama-server)
        taught_ans = _find_taught_answer(eff_query) if selected_tool in {"chat", "wiki", "search", "identity"} else None
        easy_ans = taught_ans or (run_basic_slovak_qa(eff_query) if RAG_EXTRACTIVE_FALLBACK else None)
        if (
            easy_ans is not None
            or selected_tool in {"calc", "weather", "lang_guard", "news", "media"}
            or (RAG_EXTRACTIVE_FALLBACK and selected_tool in {"identity", "inline_rag", "diktat", "chat", "summarize", "proofread"})
        ):
            t0 = time.perf_counter()
            sources: List[dict] = []
            if taught_ans is not None:
                yield _sse("status", {"step": "working", "tool": selected_tool, "label": "Naučená odpoveď z tréningu", "thought": "Použitá odpoveď naučená priamo cez webové tréningové štúdio."})
                answer = taught_ans
            elif easy_ans is not None:
                yield _sse("status", {"step": "working", "tool": selected_tool, "label": "Overené slovenské fakty", "thought": "Našiel som presnú odpoveď v základnej slovenskej báze faktov."})
                answer = easy_ans
            elif selected_tool == "diktat":
                yield _sse("status", {"step": "working", "tool": "diktat", "label": "Pripravujem slovenský diktát...", "thought": "Generujem slovenský diktát alebo cvičenie na vybrané slová s riešením."})
                answer = run_slovak_dictation(eff_query)
            elif selected_tool == "calc":
                yield _sse("status", {"step": "working", "tool": "calc", "label": "Počítam výraz / kurz...", "thought": "Vyhodnocujem výraz alebo sťahujem aktuálny kurz ECB."})
                answer, sources = await run_calculator(eff_query)
            elif selected_tool == "weather":
                yield _sse("status", {"step": "searching", "tool": "weather", "label": "Načítavam počasie...", "thought": "Zisťujem súradnice mesta a 3-dňovú predpoveď z Open-Meteo."})
                answer, sources = await run_weather(eff_query)
            elif selected_tool == "news":
                yield _sse("status", {"step": "searching", "tool": "news", "label": "Sťahujem slovenské správy...", "thought": "Čítam RSS kanály Teraz.sk a Aktuality.sk."})
                answer, sources = await run_slovak_news(eff_query, seen_urls=seen_urls, offset=followup_depth)
            elif selected_tool == "media":
                yield _sse("status", {"step": "searching", "tool": "media", "label": "Hľadám obrázky / GIFy...", "thought": "Vyhľadávam bezpečné HTTPS obrázky a animované GIFy."})
                answer, sources = await run_media_search(eff_query, seen_urls=seen_urls, offset=followup_depth)
            elif selected_tool == "inline_rag":
                yield _sse("status", {"step": "reading", "tool": "inline_rag", "label": "Spracúvam zdroje [1][2]...", "thought": "Extrahujem fakty zo zadaných zdrojov."})
                answer = run_inline_rag_extract(eff_query)
            elif selected_tool == "proofread":
                yield _sse("status", {"step": "working", "tool": "proofread", "label": "Opravujem pravopis...", "thought": "Opravujem i/y a chýbajúcu diakritiku."})
                answer = run_fallback_proofread(eff_query)
            elif selected_tool == "summarize":
                yield _sse("status", {"step": "working", "tool": "summarize", "label": "Zhrňujem text...", "thought": "Vyberám najdôležitejšie vety."})
                answer = run_extractive_summary(eff_query)
            else:
                yield _sse("status", {"step": "working", "tool": selected_tool, "label": "Pripravujem odpoveď...", "thought": "Generujem odpoveď ako Slovak AI v spisovnej slovenčine."})
                answer = run_identity_or_chat(eff_query, selected_tool, req.history)

            if profile == "stur":
                answer = polish_stur_grammar(answer)

            search_ms = int((time.perf_counter() - t0) * 1000)
            yield _sse("meta", {"sources": sources, "search_ms": search_ms, "mode": req.mode, "tool": selected_tool})
            chunks = re.findall(r"\S+\s*", answer)
            for idx, chunk in enumerate(chunks, 1):
                yield _sse("token", {"text": chunk, "tokens": idx, "tok_s": 40.0})
                await asyncio.sleep(0.008)
            yield _sse("done", {"tokens": len(chunks), "tok_s": 40.0, "elapsed_ms": search_ms, "tool": selected_tool, "suggestions": suggest_followups(selected_tool, eff_query)})
            return

        search_ms = 0
        sources = []
        rag_context = ""

        if selected_tool in {"search", "wiki", "fetch_url"}:
            t_search = time.perf_counter()
            if selected_tool == "fetch_url":
                m_url = URL_RE.search(eff_query)
                target_url = m_url.group(0) if m_url else ""
                if target_url:
                    domain = urlparse(target_url).netloc.lower().removeprefix("www.")
                    yield _sse("status", {"step": "reading", "tool": "fetch_url", "label": f"Čítam {domain}...", "thought": f"Sťahujem text a obrázky zo stránky {target_url}."})
                    hit = SearchHit(title=domain, url=target_url, domain=domain, snippet="", is_sk=is_slovak_domain(target_url))
                    extracted_txt = await fetch_and_extract(hit)
                    rag_context, sources = compress_rag_context(eff_query, [hit], [extracted_txt])

            elif selected_tool == "wiki":
                yield _sse("status", {"step": "searching", "tool": "wiki", "label": "Hľadám v sk.wikipedia.org...", "thought": "Dotazujem Slovenskú Wikipédiu vrátane podrobného textu a obrázkov."})
                hits, texts = await search_slovak_wiki(eff_query)
                if hits and not (followup_depth > 0 and all(h.url in seen_urls for h in hits)):
                    yield _sse("status", {"step": "reading", "tool": "wiki", "label": f"Spracúvam {len(hits)} články...", "thought": f"Načítaných {len(hits)} článkov zo sk.wikipedia.org, triedim vety cez BM25."})
                    rag_context, sources = compress_rag_context(eff_query, hits, texts)
                else:
                    yield _sse("status", {"step": "searching", "tool": "search", "label": "Prechádzam na DuckDuckGo...", "thought": "Hľadám ďalšie slovenské zdroje na webe."})
                    selected_tool = "search"

            if selected_tool == "search":
                yield _sse("status", {"step": "searching", "tool": "search", "label": "Hľadám na slovenskom webe...", "thought": "Vyhľadávam slovenské zdroje cez DuckDuckGo (sk-sk, bez .cz)."})
                hits = [h for h in await search_duckduckgo(eff_query, max_results=8) if h.url not in seen_urls]
                if hits:
                    yield _sse("status", {"step": "reading", "tool": "search", "label": f"Čítam {len(hits)} stránok...", "thought": f"Sťahujem obsah z {len(hits)} stránok, filtrujem slovenčinu a počítam BM25 skóre."})
                    extracted = await asyncio.gather(*(fetch_and_extract(h) for h in hits))
                    rag_context, sources = compress_rag_context(eff_query, hits, list(extracted))

            search_ms = int((time.perf_counter() - t_search) * 1000)

        yield _sse("meta", {"sources": sources, "search_ms": search_ms, "mode": req.mode, "tool": selected_tool})

        if RAG_EXTRACTIVE_FALLBACK and selected_tool in {"search", "wiki", "fetch_url"}:
            yield _sse(
                "status",
                {
                    "step": "synthesizing",
                    "tool": selected_tool,
                    "label": "Zostavujem formátované vysvetlenie...",
                    "thought": f"Výskum dokončený za {search_ms} ms ({len(sources)} zdrojov). Formátujem vysvetlenie a citácie.",
                },
            )
            answer = synthesize_formatted_answer(eff_query, rag_context, sources)
            if profile == "stur":
                answer = polish_stur_grammar(answer)
            chunks = re.findall(r"\S+\s*", answer)
            for idx, chunk in enumerate(chunks, 1):
                yield _sse("token", {"text": chunk, "tokens": idx, "tok_s": 40.0})
                await asyncio.sleep(0.008)
            yield _sse("done", {"tokens": len(chunks), "tok_s": 40.0, "elapsed_ms": search_ms, "tool": selected_tool, "suggestions": suggest_followups(selected_tool, eff_query)})
            return

        msgs = build_chat_messages(selected_tool, eff_query, rag_context=rag_context, history=req.history, profile=profile)
        ctx_est = estimate_tokens(" ".join(m["content"] for m in msgs))
        yield _sse(
            "status",
            {"step": "prefill", "tool": selected_tool, "label": f"Štúr premýšľa (~{ctx_est} tok)...", "thought": f"Posielam {ctx_est} tokenov kontextu do neurónovej siete."},
        )

        payload = {
            "messages": msgs,
            "max_tokens": min(req.max_tokens, 280 if profile == "flash" else 640),
            "temperature": 0.15 if selected_tool == "proofread" else max(0.42, req.temperature),
            "top_p": 0.9,
            "repeat_penalty": 1.12,
            "stream": True,
        }

        assert http_client is not None
        tokens_emitted = 0
        t_gen_start = time.perf_counter()
        final_tok_s = 0.0
        raw_parts: List[str] = []

        try:
            async with gen_semaphore:
                async with http_client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=payload, timeout=120.0) as resp:
                    if resp.status_code != 200:
                        err_body = await resp.aread()
                        yield _sse("error", {"message": f"llama-server HTTP {resp.status_code}: {err_body.decode('utf-8', 'ignore')[:200]}"})
                        return

                    async for line in resp.aiter_lines():
                        if await request.is_disconnected():
                            return
                        if not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if not raw_json or raw_json == "[DONE]":
                            continue
                        chunk = json.loads(raw_json)
                        choices = chunk.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        text = delta.get("content") or chunk.get("content") or ""
                        if text:
                            raw_parts.append(text)
                            tokens_emitted += 1
                            elapsed = max(0.01, time.perf_counter() - t_gen_start)
                            tok_s = round(tokens_emitted / elapsed, 2)
                            final_tok_s = tok_s
                            yield _sse("token", {"text": text, "tokens": tokens_emitted, "tok_s": tok_s})

                        timings = chunk.get("timings") or {}
                        if timings.get("predicted_per_second"):
                            final_tok_s = round(float(timings["predicted_per_second"]), 2)

            full_raw = "".join(raw_parts)
            verified = verify_and_clean_response(full_raw, allow_foreign=user_allows_foreign_language(eff_query) is not None)
            if verified != full_raw.strip():
                yield _sse("verified", {"text": verified})
            yield _sse("done", {"tokens": tokens_emitted, "tok_s": final_tok_s, "elapsed_ms": int((time.perf_counter() - t_gen_start) * 1000), "tool": selected_tool})
        except httpx.ConnectError:
            yield _sse("error", {"message": "Lokálny llama-server (port 8081) nie je spustený."})
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ==============================================================================
# Email-Free Passkey Auth, Chat Persistence & Developer API
# ==============================================================================


class AuthPayload(BaseModel):
    username: str = Field(..., min_length=2, max_length=32)
    passkey: str = Field(..., min_length=4, max_length=128)


class SaveChatPayload(BaseModel):
    id: Optional[str] = Field(default=None, max_length=32)
    title: str = Field(default="Nový rozhovor", max_length=120)
    model: str = Field(default="stur", max_length=32)
    messages: List[dict] = Field(default_factory=list)


class DevMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., max_length=4000)


class DevChatRequest(BaseModel):
    model: str = Field(default="stur-1.0")
    messages: List[DevMessage] = Field(..., min_length=1, max_length=24)
    temperature: float = Field(default=0.5, ge=0.0, le=1.5)
    max_tokens: int = Field(default=512, ge=16, le=1024)
    stream: bool = False


def _extract_session_token(request: Request) -> Optional[str]:
    tok = request.headers.get("x-session-token")
    if tok:
        return tok.strip()
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer ") and not auth[7:].strip().startswith("sk-stur-"):
        return auth[7:].strip()
    return request.cookies.get("stur_session")


def _require_user(request: Request) -> dict:
    user = store.get_user_by_token(_extract_session_token(request))
    if not user:
        raise HTTPException(status_code=401, detail="Prihlásenie je potrebné.")
    return user


@app.post("/v1/auth/register")
async def auth_register(payload: AuthPayload) -> dict:
    try:
        res = store.register(payload.username, payload.passkey)
        return {"status": "ok", **res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/v1/auth/login")
async def auth_login(payload: AuthPayload) -> dict:
    try:
        res = store.login(payload.username, payload.passkey)
        return {"status": "ok", **res}
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


@app.get("/v1/auth/me")
async def auth_me(request: Request) -> dict:
    user = store.get_user_by_token(_extract_session_token(request))
    if not user:
        return {"authenticated": False}
    return {"authenticated": True, "username": user["username"], "api_key": user.get("api_key")}


@app.post("/v1/auth/logout")
async def auth_logout(request: Request) -> dict:
    store.logout(_extract_session_token(request))
    return {"status": "ok"}


@app.post("/v1/auth/apikey")
async def auth_rotate_apikey(request: Request) -> dict:
    user = _require_user(request)
    new_key = store.rotate_apikey(user["id"])
    return {"status": "ok", "api_key": new_key}


@app.get("/v1/chats")
async def get_chats(request: Request) -> dict:
    user = _require_user(request)
    return {"items": store.list_chats(user["id"])}


@app.get("/v1/chats/{chat_id}")
async def get_chat_detail(chat_id: str, request: Request) -> dict:
    user = _require_user(request)
    item = store.get_chat(user["id"], chat_id)
    if not item:
        raise HTTPException(status_code=404, detail="Rozhovor sa nenašiel.")
    return item


@app.post("/v1/chats")
async def save_chat_endpoint(payload: SaveChatPayload, request: Request) -> dict:
    user = _require_user(request)
    return {"status": "ok", **store.save_chat(user["id"], payload.id, payload.title, payload.model, payload.messages)}


@app.delete("/v1/chats/{chat_id}")
async def delete_chat_endpoint(chat_id: str, request: Request) -> dict:
    user = _require_user(request)
    ok = store.delete_chat(user["id"], chat_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Rozhovor sa nenašiel.")
    return {"status": "ok"}


@app.get("/v1/dev/models")
async def dev_list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {"id": "stur-1.0", "object": "model", "owned_by": "slovak-ai"},
            {"id": "stur-flash", "object": "model", "owned_by": "slovak-ai"},
        ],
    }


@app.post("/v1/dev/chat/completions")
async def dev_chat_completions(req: DevChatRequest, request: Request):
    api_key = request.headers.get("x-api-key")
    if not api_key:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            api_key = auth[7:].strip()
    user = store.get_user_by_apikey(api_key)
    if not user:
        raise HTTPException(status_code=401, detail="Neplatný alebo chýbajúci Developer API kľúč (Bearer sk-stur-...).")

    allowed, retry_after = rate_limiter.check(f"dev:{user['id']}")
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded", headers={"Retry-After": str(retry_after)})

    assert http_client is not None
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    if msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": SYS_CHAT})

    payload = {
        "messages": msgs,
        "max_tokens": min(req.max_tokens, 320 if "flash" in req.model.lower() else 768),
        "temperature": req.temperature,
        "top_p": 0.9,
        "repeat_penalty": 1.12,
        "stream": req.stream,
    }

    if not req.stream:
        async with gen_semaphore:
            r = await http_client.post(f"{LLAMA_URL}/v1/chat/completions", json=payload, timeout=120.0)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail="Inference server error")
        data = r.json()
        choices = data.get("choices") or []
        if choices and choices[0].get("message"):
            choices[0]["message"]["content"] = verify_and_clean_response(choices[0]["message"].get("content", ""))
        data["model"] = req.model
        return data

    async def dev_stream():
        async with gen_semaphore:
            async with http_client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=payload, timeout=120.0) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        yield line + "\n\n"

    return StreamingResponse(dev_stream(), media_type="text/event-stream")
