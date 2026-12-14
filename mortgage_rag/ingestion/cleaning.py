"""Text cleaning / normalisation applied at line level (so heading offsets survive)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_WS = re.compile(r"[ \t ]+")
_DIGITS = re.compile(r"\d+")
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "­": ""}


def normalize_line(line: str) -> str:
    line = unicodedata.normalize("NFKC", line)
    for k, v in _LIGATURES.items():
        line = line.replace(k, v)
    line = "".join(ch for ch in line if ch == "\t" or unicodedata.category(ch)[0] != "C")
    return _WS.sub(" ", line).strip()


def _signature(line: str) -> str:
    return _DIGITS.sub("#", line.lower())


def find_repeating_lines(pages_lines: list[list[str]], min_ratio: float = 0.6) -> set[str]:
    """Header/footer lines: same digit-normalised text on >= min_ratio of pages (docs with >= 3 pages)."""
    if len(pages_lines) < 3:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        counts.update({_signature(ln) for ln in lines if ln.strip()})
    threshold = max(3, int(len(pages_lines) * min_ratio))
    return {sig for sig, n in counts.items() if n >= threshold and len(sig) < 160}


def is_boilerplate(line: str, repeating: set[str]) -> bool:
    return _signature(line) in repeating


def dehyphenate(lines: list[str]) -> list[str]:
    out: list[str] = []
    for ln in lines:
        if out and out[-1].endswith("-") and ln[:1].islower() and len(out[-1]) > 1 and out[-1][-2].isalpha():
            out[-1] = out[-1][:-1] + ln
        else:
            out.append(ln)
    return out
