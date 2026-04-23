from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(normalize_text(text).lower().encode("utf-8")).hexdigest()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a).lower(), normalize_text(b).lower()).ratio()


def short_excerpt(text: str, needle: str, width: int = 120) -> str:
    if not text or not needle:
        return ""
    idx = text.lower().find(needle.lower())
    if idx == -1:
        return text[:width].replace("\n", " ")
    start = max(0, idx - width // 2)
    end = min(len(text), idx + width // 2)
    return text[start:end].replace("\n", " ")