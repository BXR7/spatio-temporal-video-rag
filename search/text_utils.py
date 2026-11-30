"""Multilingual (Arabic + Latin) text normalization and tokenization helpers."""
import re
from typing import List

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC_CHAR_MAP = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
    "ة": "ه",
    "٠": "0",
    "١": "1",
    "٢": "2",
    "٣": "3",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
})
_TOKEN_RE = re.compile(r"[\u0600-\u06FFa-z0-9._:/-]+")
_SIMPLE_WORD_RE = re.compile(r"[\u0600-\u06FFa-z0-9.-]+")


def normalize_multilingual_text(text: str, keep_punctuation: bool = True) -> str:
    """Normalize Arabic and Latin text while preserving both scripts."""
    normalized = str(text or "").casefold()
    normalized = _ARABIC_DIACRITICS_RE.sub("", normalized)
    normalized = normalized.translate(_ARABIC_CHAR_MAP)
    pattern = _TOKEN_RE if keep_punctuation else _SIMPLE_WORD_RE
    return " ".join(pattern.findall(normalized)).strip()


def tokenize_multilingual(text: str, min_len: int = 1, keep_punctuation: bool = True) -> List[str]:
    """Return normalized Arabic and Latin tokens."""
    normalized = normalize_multilingual_text(text, keep_punctuation=keep_punctuation)
    if not normalized:
        return []
    return [token for token in normalized.split() if len(token) >= min_len]
