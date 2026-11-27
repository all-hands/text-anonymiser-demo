from __future__ import annotations

import threading
import warnings
from collections import Counter

LANGUAGE_MODEL_MAP: dict[str, str] = {
    "en": "en_core_web_trf",
    "el": "el_core_news_lg",
    "de": "de_core_news_lg",
    "nl": "nl_core_news_lg",
    "fr": "fr_core_news_lg",
    "es": "es_core_news_lg",
    "it": "it_core_news_lg",
    "pt": "pt_core_news_lg",
}

_FALLBACK_MODEL = "en_core_web_trf"
_FALLBACK_LANG = "en"

ENGLISH_MODEL_PREFERENCE: tuple[str, ...] = (
    "en_core_web_trf",
    "en_core_web_lg",
    "en_core_web_md",
)


def spacy_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("spacy") is not None


def is_model_installed(name: str) -> bool:
    try:
        import spacy.util
    except ImportError:
        return False
    return bool(spacy.util.is_package(name))


def best_installed_english_model() -> str | None:
    for name in ENGLISH_MODEL_PREFERENCE:
        if is_model_installed(name):
            return name
    return None


def resolve_installed_model(model: str) -> str | None:
    if not spacy_available() or is_model_installed(model):
        return model
    fallback = best_installed_english_model()
    if fallback is None:
        warnings.warn(
            f"spaCy model {model!r} is not installed and no other English "
            "model is available; continuing with regex-only detection. "
            "Person names, organisations and locations will NOT be detected.",
            UserWarning,
            stacklevel=2,
        )
        return None
    warnings.warn(
        f"spaCy model {model!r} is not installed; falling back to "
        f"{fallback!r}. Person names in other languages may be missed.",
        UserWarning,
        stacklevel=2,
    )
    return fallback


MIN_WORDS = 3
MIN_LETTERS = 15
MIN_CONFIDENCE = 0.4
MIXED_LANGUAGE_SHARE = 0.2

_detector = None
_detector_lock = threading.Lock()


def _get_detector():
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                from lingua import LanguageDetectorBuilder

                _detector = LanguageDetectorBuilder.from_all_languages().build()
    return _detector


def _long_enough(text: str) -> bool:
    return (
        len(text.split()) >= MIN_WORDS
        and sum(ch.isalpha() for ch in text) >= MIN_LETTERS
    )


def _detect_raw(text: str) -> str | None:
    if not _long_enough(text):
        return None
    try:
        confidences = _get_detector().compute_language_confidence_values(text)
    except Exception:  # noqa: BLE001 - any detector failure means "unknown"
        return None
    if not confidences or confidences[0].value < MIN_CONFIDENCE:
        return None
    return confidences[0].language.iso_code_639_1.name.lower()


def detect_language(text: str) -> str:
    code = _detect_raw(text)
    if code is None:
        warnings.warn(
            "Language detection failed; falling back to English "
            f"({_FALLBACK_MODEL!r}). Person names in other languages may be missed.",
            UserWarning,
            stacklevel=2,
        )
        return _FALLBACK_LANG
    return code


def detect_corpus_language(texts: list[str], sample_size: int = 30) -> str:
    if not any(t.strip() for t in texts):
        return _FALLBACK_LANG
    sample = [t for t in texts if _long_enough(t)][:sample_size]

    counts: Counter[str] = Counter()
    for text in sample:
        code = _detect_raw(text)
        if code is not None:
            counts[code] += 1

    if not counts:
        warnings.warn(
            "The corpus language could not be detected; falling back to "
            f"English ({_FALLBACK_MODEL!r}). Person names in other languages "
            "may be missed.",
            UserWarning,
            stacklevel=2,
        )
        return _FALLBACK_LANG

    winner = counts.most_common(1)[0][0]
    total = sum(counts.values())
    others = [
        code for code, n in counts.most_common()
        if code != winner and n / total >= MIXED_LANGUAGE_SHARE
    ]
    if others:
        warnings.warn(
            f"The corpus mixes languages: using the model for {winner!r}, "
            f"but it also contains {', '.join(repr(c) for c in others)}. "
            "Person names in those languages may be missed; consider "
            "splitting the corpus by language.",
            UserWarning,
            stacklevel=2,
        )
    return winner


def model_for_language(lang_code: str) -> str:
    model = LANGUAGE_MODEL_MAP.get(lang_code)
    if model is None:
        warnings.warn(
            f"No spaCy model mapping for language {lang_code!r}. "
            f"Falling back to {_FALLBACK_MODEL!r}; person names in this language "
            "may be missed. "
            "Install a language-specific model and pass it via spacy_model= "
            "to suppress this warning.",
            UserWarning,
            stacklevel=3,
        )
        return _FALLBACK_MODEL
    return model
