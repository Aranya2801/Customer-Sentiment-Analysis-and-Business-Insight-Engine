"""Small text helpers. Kept dependency-free so the API container stays light."""
import re

_WS = re.compile(r"\s+")
# split on sentence punctuation followed by space or a capital, keep "3.5" intact
_SENT = re.compile(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])|\n+")
# contrast words start a new clause: "fits well but the color is off"
_CONTRAST = r"(?:but|however|though|although|except|yet|whereas)"
_CLAUSE = re.compile(r"\s*(?:,?\s+\b" + _CONTRAST + r"\b|;)\s*", re.I)
_LEADING = re.compile(r"^" + _CONTRAST + r"\b,?\s*", re.I)


def normalize(text):
    text = str(text).replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return _WS.sub(" ", text).strip()


def sentences(text):
    parts = [p.strip() for p in _SENT.split(normalize(text))]
    return [p for p in parts if len(p) > 1]


def clauses(sentence):
    parts = [_LEADING.sub("", p.strip(" ,")) for p in _CLAUSE.split(sentence)]
    return [p for p in parts if p]
