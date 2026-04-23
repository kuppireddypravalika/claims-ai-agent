from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation


VIN_RE = re.compile(r"\b([A-HJ-NPR-Z0-9]{17})\b", re.IGNORECASE)
MONEY_RE = re.compile(r"\$?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.\d{2})|[0-9]+(?:\.\d{2})?)")
DATE_RES = [
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{1,2}/\d{1,2}/\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{4})\b"),
]


def normalize_money(raw: str) -> str | None:
    cleaned = raw.replace("$", "").replace(",", "").strip()
    try:
        value = Decimal(cleaned)
        return f"{value:.2f}"
    except (InvalidOperation, ValueError):
        return None


def normalize_date(raw: str) -> str | None:
    raw = raw.strip().replace("st", "").replace("nd", "").replace("rd", "").replace("th", "")
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def is_valid_vin(value: str) -> bool:
    return bool(VIN_RE.fullmatch(value.strip().upper()))


def is_valid_date(value: str) -> bool:
    return normalize_date(value) is not None or _valid_iso(value)


def _valid_iso(value: str) -> bool:
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def is_valid_numeric(value: str) -> bool:
    return normalize_money(value) is not None


def find_vins(text: str) -> list[str]:
    return list(dict.fromkeys(m.group(1).upper() for m in VIN_RE.finditer(text)))


def find_dates(text: str) -> list[str]:
    results = []
    for pattern in DATE_RES:
        for m in pattern.finditer(text):
            norm = normalize_date(m.group(1))
            if norm and norm not in results:
                results.append(norm)
    return results


def find_money_values(text: str) -> list[str]:
    vals = []
    for m in MONEY_RE.finditer(text):
        norm = normalize_money(m.group(1))
        if norm and norm not in vals:
            vals.append(norm)
    return vals