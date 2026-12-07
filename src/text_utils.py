import re
from src.config import POLARITY_CANONICAL

URL_REGEX = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
WORD_REGEX = re.compile(r"[a-záéíóúüñ]+", re.IGNORECASE)
_ACCENT_MAP = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU")

def strip_accents(text: str) -> str:
    return str(text).translate(_ACCENT_MAP)

def remove_urls(text: str) -> str:
    return URL_REGEX.sub(" ", str(text))

def normalize_for_matching(text: str) -> str:
    return strip_accents(str(text)).lower()

def normalize_polarity(label: str) -> str:
    key = strip_accents(str(label).strip()).lower()
    return POLARITY_CANONICAL.get(key, key)

def count_words_alpha(text: str) -> int:
    return len(WORD_REGEX.findall(remove_urls(str(text)).lower()))

def count_words_split(text: str) -> int:
    return len(str(text).split())
