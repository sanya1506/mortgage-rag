"""Shared lexical normalisation for BM25 and the lexical reranker / judge."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "s",
        "t",
        "don",
        "shall",
        "may",
        "must",
        "much",
        "many",
    ]
)
# Words that describe the *question* rather than the content being sought.
QUERY_META = frozenset(
    [
        "money",
        "funds",
        "clause",
        "clauses",
        "provision",
        "provisions",
        "section",
        "sections",
        "document",
        "documents",
        "file",
        "files",
        "mention",
        "mentions",
        "mentioned",
        "state",
        "states",
        "stated",
        "say",
        "says",
        "describe",
        "summarize",
        "summary",
        "tell",
        "find",
        "show",
        "list",
        "give",
        "detail",
        "details",
        "information",
        "according",
        "exactly",
        "specific",
        "specifically",
        "regarding",
        "please",
        "contain",
        "contains",
        "include",
        "includes",
        "included",
        "loans",
        "lf",
        "name",
        "company",
        "institution",
        "kind",
        "type",
    ]
)


_SUFFIXES = ("ings", "ing", "ers", "er", "ied", "ies", "ed", "es", "ly", "al", "s", "e")


def stem(tok: str) -> str:
    """Tiny suffix stripper (servicer/servicing -> servic, appraisal/appraised -> apprais)."""
    if tok[:1].isdigit() or len(tok) <= 4:
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 4 and not (suf == "s" and tok.endswith("ss")):
            base = tok[: -len(suf)]
            return base + "y" if suf in ("ies", "ied") else base
    return tok


# Mortgage-domain equivalents: a question word counts as found when any word of its group is present.
SYNONYM_GROUPS = [
    {"penalty", "premium", "charge", "fee"},
    {"fee", "charge", "cost", "costs"},
    {"minimum", "least"},
    {"maximum", "most", "cap", "ceiling"},
    {"payment", "instalment", "installment"},
    {"monthly", "month"},
    {"address", "located", "known"},
    {"value", "valuation", "appraised", "appraisal"},
    {"price", "consideration", "purchase"},
    {"expire", "expires", "expiry", "expiration"},
    {"rate", "apr"},
    {"lender", "creditor"},
    {"borrower", "debtor"},
    {"exception", "exceptions", "encumbrance", "encumbrances", "easement", "easements"},
    {"amortize", "amortise", "amortization", "amortisation"},
    {"insurance", "insurer", "coverage"},
    {"cancel", "terminate", "termination"},
    {"default", "breach"},
    {"lender", "lending", "lend", "mortgagee", "creditor"},
    {"borrower", "mortgagor", "debtor"},
    {"loan", "mortgage", "facility", "note"},
    {"mature", "maturity", "repayable", "repaid", "final"},
    {"closing", "close", "closes", "completion", "settlement"},
    {"prepay", "prepays", "prepayment", "prepaid", "early", "discharge"},
    {"property", "premises", "home", "house", "residence"},
    {"law", "laws", "jurisdiction", "govern", "governed", "governing"},
    {"credit", "concession"},
    {"originate", "origination", "arrangement"},
    {"installment", "instalment", "payment"},
    {"coverage", "insured", "insurance"},
    {"grace", "late", "overdue", "unpaid"},
    {"homeowner", "homeowners", "hazard", "dwelling"},
    {"carry", "maintain", "keep"},
]
_SYN: dict[str, frozenset[str]] = {}
for _group in SYNONYM_GROUPS:
    _stems = frozenset(stem(w) for w in _group)
    for _st in _stems:
        _SYN[_st] = _SYN.get(_st, frozenset()) | _stems


def expand(term: str) -> frozenset[str]:
    """The term and its domain equivalents (stemmed)."""
    return _SYN.get(term, frozenset()) | {term}


def has_term(term: str, tokens: set[str]) -> bool:
    return any(t in tokens for t in expand(term))


def terms(text: str) -> list[str]:
    """Lowercased, stop-word-free, lightly stemmed tokens."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


# Question phrasings whose words would match the wrong thing ("borrowed" shares a stem with "Borrower").
QUERY_REWRITES = [
    (re.compile(r"\b(?:was|were|is|am|are|being)\s+borrowed\b|\bborrowing\b", re.I), "principal amount")
]


def query_terms(text: str) -> list[str]:
    text = re.sub(r"\bLF-\d+\b", " ", text, flags=re.I)
    for rx, repl in QUERY_REWRITES:
        text = rx.sub(repl, text)
    seen: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        if raw in STOPWORDS or raw in QUERY_META:
            continue
        t = stem(raw)
        if t not in QUERY_META and t not in seen:
            seen.append(t)
    return seen


def split_sentences(text: str) -> list[str]:
    """Paragraph -> sentence split; whitespace normalised. Numbered headings ("11. TITLE") stay whole."""
    out: list[str] = []
    # paragraphs; a table row, bullet or "Label: value" line always starts a new unit
    for para in re.split(
        r"\n{2,}|\n(?=\||[-*\u2022]\s|[-*\u2022](?=[A-Z])|[A-Z][\w ()&/'-]{1,40}:\s+\S)", text
    ):
        para = " ".join(para.split())
        if not para:
            continue
        pending = ""
        for sent in re.split(r"(?<=[a-z0-9)%\"][.!?])\s+(?=[A-Z\"(]|\d+\.\d+(?:\.\d+)*\s+[A-Z])", para):
            sent = sent.strip()
            if re.fullmatch(r"\d{1,2}(?:\.\d+)*\.", sent):  # "11." is a heading number, not a sentence
                pending = f"{pending}{sent} "
                continue
            if sent:
                # "... plat. 2." -> "2." belongs to the next item (1-2 digits: never a year such as "2026.")
                tail = re.search(r"\s(\d{1,2}\.)$", sent)
                if tail:
                    sent = sent[: tail.start()].rstrip()
                out.append(pending + sent)
                pending = f"{tail.group(1)} " if tail else ""
        if pending.strip():
            out.append(pending.strip())
    return out
