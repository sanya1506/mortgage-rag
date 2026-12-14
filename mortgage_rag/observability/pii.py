"""PII detection, redaction and hashing for logs (mortgage data is sensitive)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)")),
    ("ACCOUNT", re.compile(r"(?<![\d$,.])\d{8,17}(?!\d|[,.]\d)")),
]
HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Miss)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z'\-]+)?")
_NAME = r"[A-Z][a-z]+(?:\s[A-Z]\.)?\s[A-Z][a-zA-Z'\-]+"
HARVEST = [
    re.compile(rf"(?:Co-Borrower|Borrower|Applicant\(s\)|Applicant|vested in|Mortgagor)\s*:\s*({_NAME})"),
    re.compile(rf"between ({_NAME})(?: and ({_NAME}))? \(\"Borrower\"\)"),
]


def harvest_names(text: str) -> set[str]:
    """Extract borrower/party names from document text so they can be redacted from logs."""
    names: set[str] = set()
    for pat in HARVEST:
        for m in pat.finditer(text):
            names.update(g for g in m.groups() if g)
    return names


@dataclass
class PIIRedactor:
    mode: str = "hash"  # "hash" | "redact"
    salt: str = "change-me"
    names: set[str] = field(default_factory=set)

    def add_names(self, names: Iterable[str]) -> None:
        for n in names:
            n = n.strip()
            if len(n) >= 3:
                self.names.add(n)
                for part in n.split():
                    if len(part) >= 4 and part[0].isupper() and not part.endswith("."):
                        self.names.add(part)

    def _token(self, kind: str, value: str) -> str:
        if self.mode == "redact":
            return f"[{kind}]"
        digest = hashlib.sha256((self.salt + value).encode()).hexdigest()[:10]
        return f"[{kind}#{digest}]"

    def __call__(self, text: str | None) -> str | None:
        if text is None:
            return None
        out = text
        for kind, pat in PATTERNS:
            out = pat.sub(lambda m, k=kind: self._token(k, m.group(0)), out)
        out = HONORIFIC.sub(lambda m: self._token("NAME", m.group(0)), out)
        for name in sorted(self.names, key=len, reverse=True):
            out = re.sub(rf"\b{re.escape(name)}\b", lambda m: self._token("NAME", m.group(0)), out)
        return out
