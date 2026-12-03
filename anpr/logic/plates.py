"""Plate text rules (docs/DESIGN.md 7.3): normalisation, validity, Lithuanian correction.

Matching against the database is always exact on the normalised text; the country is
informative only and never used for matching.
"""
import re

VALID_RE = re.compile(r"^[A-Z0-9]{2,10}$")
LT_RE = re.compile(r"^[A-Z]{3}[0-9]{3}$")

# Lithuanian standard plates: ABC123. Positions 1-3 letters, 4-6 digits.
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}

LT_MIN_PROB = 0.5

# Simple per-country format hints for the plates page (warning only, never blocking).
COUNTRY_FORMATS = {
    "LT": (re.compile(r"^([A-Z]{3}[0-9]{3}|[A-Z]{2}[0-9]{3}|[0-9]{3}[A-Z]{3}|[A-Z0-9]{2,7})$"), "ABC123"),
    "LV": (re.compile(r"^[A-Z]{1,2}[0-9]{1,4}$"), "AB1234"),
    "EE": (re.compile(r"^[0-9]{3}[A-Z]{3}$"), "123ABC"),
    "PL": (re.compile(r"^[A-Z]{2,3}[A-Z0-9]{4,5}$"), "WA12345"),
}


def normalize(text):
    """Upper-case and keep only A-Z/0-9 (spaces, dashes, dots removed). None -> ''."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def is_valid(text):
    """Valid OCR/DB text: 2-10 chars of A-Z0-9 (pad '_' or anything else is invalid)."""
    return bool(VALID_RE.match(text or ""))


def lithuanian_fix(text, country, country_prob):
    """Positional O/0-style correction for 6-char Lithuanian reads.

    Applied only when the OCR says Lithuania with prob >= 0.5 and the text has 6 chars; the
    result is kept only if it matches ^[A-Z]{3}[0-9]{3}$, otherwise the original is returned.
    """
    if country != "LT" or (country_prob or 0.0) < LT_MIN_PROB or len(text) != 6:
        return text
    fixed = "".join(_TO_LETTER.get(c, c) for c in text[:3]) + "".join(_TO_DIGIT.get(c, c) for c in text[3:])
    return fixed if LT_RE.match(fixed) else text


def format_warning(text, country):
    """Return an example format when text does not look like a plate of `country`, else None."""
    spec = COUNTRY_FORMATS.get((country or "").upper())
    if not spec or spec[0].match(text):
        return None
    return spec[1]
