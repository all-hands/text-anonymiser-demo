from __future__ import annotations

from .detectors import (
    ID_REGEXES,
    INITIALS_REGEXES,
    PHONE_REGEXES,
    BaseDetector,
    PIISpan,
)

DEFAULT_SPACY_MODEL = "en_core_web_lg"

PRESIDIO_INSTALL_HINT = (
    "Presidio is not installed. Install the optional Presidio extra: "
    "pip install '.[presidio]' (provides presidio-analyzer), plus a spaCy "
    "model such as en_core_web_lg."
)

PRESIDIO_LABEL_MAP: dict[str, str] = {
    "PERSON": "NAME",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "LOCATION": "LOCATION",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "NRP": "DEMOGRAPHIC",
    "ORGANIZATION": "ORG",
    "ORG": "ORG",
    "DATE_TIME": "DATE",
    "URL": "URL",
    "US_SSN": "ID",
    "US_DRIVER_LICENSE": "ID",
    "US_PASSPORT": "ID",
    "CREDIT_CARD": "ID",
    "IBAN_CODE": "ID",
    "IP_ADDRESS": "ID",
    "PREFIXED_OR_NATIONAL_ID": "ID",
}

_PATTERN_SCORE = 0.6


class PresidioDetector(BaseDetector):
    def __init__(
        self,
        spacy_model: str | None = None,
        language: str = "en",
        label_map: dict[str, str] | None = None,
    ) -> None:
        self._spacy_model = spacy_model or DEFAULT_SPACY_MODEL
        self._language = language
        self._label_map = label_map or PRESIDIO_LABEL_MAP
        self._engine = None
        self._load()

    def _load(self) -> None:
        if self._engine is not None:
            return
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_analyzer.nlp_engine import NlpEngineProvider
        except ImportError as exc:  # pragma: no cover - exercised only w/o dep
            raise ImportError(PRESIDIO_INSTALL_HINT) from exc

        nlp_configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": self._language, "model_name": self._spacy_model}],
        }
        nlp_engine = NlpEngineProvider(
            nlp_configuration=nlp_configuration
        ).create_engine()

        phone_recognizer = PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="InternationalAndNationalPhonePatterns",
            patterns=[
                Pattern(name, regex, _PATTERN_SCORE)
                for name, regex in PHONE_REGEXES
            ],
        )
        initials_recognizer = PatternRecognizer(
            supported_entity="PERSON",
            name="InitialsPatterns",
            patterns=[
                Pattern(name, regex, _PATTERN_SCORE)
                for name, regex in INITIALS_REGEXES
            ],
        )

        id_recognizer = PatternRecognizer(
            supported_entity="PREFIXED_OR_NATIONAL_ID",
            name="PrefixedAndNationalIdPatterns",
            patterns=[
                Pattern(name, regex, _PATTERN_SCORE)
                for name, regex in ID_REGEXES
            ],
        )

        engine = AnalyzerEngine(
            nlp_engine=nlp_engine,
            supported_languages=[self._language],
        )
        engine.registry.add_recognizer(phone_recognizer)
        engine.registry.add_recognizer(initials_recognizer)
        engine.registry.add_recognizer(id_recognizer)
        self._engine = engine

    def free_memory(self) -> None:
        self._engine = None

    def detect(self, text: str) -> list[PIISpan]:
        if self._engine is None:
            self._load()
        results = self._engine.analyze(text=text, language=self._language)
        seen: set[PIISpan] = set()
        for r in results:
            label = self._label_map.get(r.entity_type)
            if label is None:
                continue
            seen.add(PIISpan(r.start, r.end, label))
        emails = [s for s in seen if s.label == "EMAIL"]
        if emails:
            seen = {
                s
                for s in seen
                if s.label != "URL"
                or not any(e.start <= s.start and s.end <= e.end for e in emails)
            }
        return sorted(seen)
