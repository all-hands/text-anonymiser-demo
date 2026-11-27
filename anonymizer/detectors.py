from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class PIISpan:
    start: int
    end: int
    label: str

    def overlaps(self, other: PIISpan) -> bool:
        return self.start < other.end and other.start < self.end


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, text: str) -> list[PIISpan]: ...


SPACY_LABEL_MAP: dict[str, str] = {
    "PERSON": "NAME",
    "ORG": "ORG",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "LOCATION",
    "DATE": "DATE",
    "TIME": "DATE",
    "NORP": "DEMOGRAPHIC",
}

DEFAULT_NER_LABELS: frozenset[str] = frozenset({"PERSON"})

STRICT_NER_LABELS: frozenset[str] = frozenset({"PERSON", "ORG", "GPE", "LOC"})

ACADEMIC_NER_LABELS: frozenset[str] = STRICT_NER_LABELS | frozenset({"NORP"})


class SpacyNERDetector(BaseDetector):
    def __init__(
        self,
        model_name: str = "en_core_web_trf",
        ner_labels: frozenset[str] | set[str] = DEFAULT_NER_LABELS,
        label_map: dict[str, str] | None = None,
    ) -> None:
        self._model_name = model_name
        self._ner_labels = frozenset(ner_labels)
        self._label_map = label_map or SPACY_LABEL_MAP
        self._nlp = None
        self._load()

    def _load(self) -> None:
        if self._nlp is None:
            import spacy as _spacy
            self._nlp = _spacy.load(self._model_name)

    def free_memory(self) -> None:
        self._nlp = None

    def detect(self, text: str) -> list[PIISpan]:
        if self._nlp is None:
            self._load()
        doc = self._nlp(text)
        spans: list[PIISpan] = []
        for ent in doc.ents:
            if ent.label_ in self._ner_labels:
                internal_label = self._label_map.get(ent.label_, ent.label_)
                spans.append(PIISpan(ent.start_char, ent.end_char, internal_label))
        return spans


PHONE_REGEXES: tuple[tuple[str, str], ...] = (
    (
        "International (+/00)",
        r"(?:\+|00)\d{1,3}[\s\-]?\(?\d{1,4}\)?[\s\-]?\d{2,4}[\s\-]?\d{2,9}",
    ),
    ("Greek mobile (69X)", r"\b69\d[\s\-]?\d{3}[\s\-]?\d{4}\b"),
    ("Greek landline (2X)", r"\b2\d{1,2}[\s\-]?\d{3,4}[\s\-]?\d{4}\b"),
)

INITIALS_REGEXES: tuple[tuple[str, str], ...] = (
    ("Latin initials (J.S.)", r"\b(?:[A-Z]\.){1,3}"),
    ("Greek initials", r"\b(?:[Α-Ω]\.){1,3}"),
)

EMAIL_REGEX = (
    r"[\w.%+\-]{1,64}@(?:[\w\-]{1,63}\.){1,10}[^\W\d_]{2,63}(?![\w\-])"
)

ID_REGEXES: tuple[tuple[str, str], ...] = (
    ("Prefixed ID (S-12345)", r"(?<![\w\-])[A-Z]{1,3}-\d{4,10}(?![\w\-])"),
    (
        "UK National Insurance number",
        r"(?<![\w])[A-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D](?!\w)",
    ),
)

_BASE_PATTERNS: list[tuple[str, str]] = [
    (EMAIL_REGEX, "EMAIL"),
    # INVARIANT: No upper bound. A {6,10} cap combined with the trailing (?!\d)
    # lookahead would match nothing for runs of 11+ digits, and those would leak.
    (
        r"(?<!\d)\d{6,}(?!\d)",
        "ID",
    ),
    *[(regex, "ID") for _name, regex in ID_REGEXES],
    *[(regex, "NAME") for _name, regex in INITIALS_REGEXES],
]

_URL_PLAIN = r"[^\s<>()[\]{}'\",.;:!?]"
_URL_PUNCT = r"[<>()[\]{}'\",.;:!?]"
_URL_BALANCED = (
    r"\([^()\s]*\)|\[[^\[\]\s]*\]|<[^<>\s]*>"
    r"|\{[^{}\s]*\}|\"[^\"\s]*\"|'[^'\s]*'"
)
_URL_BODY = (
    rf"(?:{_URL_BALANCED}|{_URL_PLAIN}"
    rf"|{_URL_PUNCT}(?={_URL_PUNCT}{{0,64}}{_URL_PLAIN}))+"
)

_STRICT_PATTERNS: list[tuple[str, str]] = [
    *[(regex, "PHONE") for _name, regex in PHONE_REGEXES],
    (
        rf"(?:https?://|www\.){_URL_BODY}",
        "URL",
    ),
    (
        (
            r"(?<![\d.\-/])(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}([./\-])\d{1,2}\1(?:\d{4}|\d{2}))"
            r"(?![\d.\-/]?\d)"
        ),
        "DATE",
    ),
    (
        r"(?<![\w.%+\-])@[A-Za-z0-9_]{2,50}",
        "HANDLE",
    ),
]

_ACADEMIC_PATTERNS: list[tuple[str, str]] = [
    (
        (
            r"\b(?:B\.A\.|BEng|B\.Sc\.|BSc|LLM|M\.A\.|MBA|MEng|MiM|MPA|MPH|MPhil|"
            r"MRes|M\.Sc\.|MSc|PhD)(?!\w)"
        ),
        "PROGRAM",
    ),
    (
        r"\b[A-Z]{2,5}[\s\-]?\d{3,5}[A-Z]?\b",
        "COURSE_CODE",
    ),
    (
        r"\b(?:AY)?\d{4}[\-/]\d{2,4}\b",
        "COURSE_CODE",
    ),
]

_GENDER_PRONOUN_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b(?:[Hh]e|[Ss]he|[Hh]im|[Hh]er|[Hh]is|[Hh]ers|[Hh]imself|[Hh]erself)\b",
        "PRONOUN",
    ),
]


IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BR": 29, "CH": 21, "CR": 22, "CY": 28, "CZ": 24,
    "DE": 22, "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24, "FI": 18,
    "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27,
    "GT": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26,
    "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21,
    "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22, "MK": 19,
    "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24, "PL": 28,
    "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24, "SC": 31,
    "SE": 24, "SI": 19, "SK": 24, "SM": 27, "ST": 25, "SV": 28, "TL": 23,
    "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
}

_IBAN_CANDIDATE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ \-]?[A-Z0-9]){11,30}")


def _iban_checksum_ok(compact: str) -> bool:
    rearranged = compact[4:] + compact[:4]
    digits = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(digits) % 97 == 1


def find_ibans(text: str) -> list[PIISpan]:
    spans: list[PIISpan] = []
    pos = 0
    while True:
        match = _IBAN_CANDIDATE.search(text, pos)
        if match is None:
            return spans
        offsets = [
            match.start() + i
            for i, ch in enumerate(match.group())
            if ch.isalnum()
        ]
        compact = "".join(text[i] for i in offsets)
        expected = IBAN_LENGTHS.get(compact[:2])
        lengths = (
            [expected] if expected is not None
            else range(min(len(compact), 34), 14, -1)
        )
        found = None
        for length in lengths:
            if length > len(compact):
                continue
            end = offsets[length - 1] + 1
            if end < len(text) and text[end].isalnum():
                continue
            if _iban_checksum_ok(compact[:length]):
                found = end
                break
        if found is None:
            pos = match.start() + 1
            continue
        spans.append(PIISpan(match.start(), found, "ID"))
        pos = found


class _CompiledPatternDetector(BaseDetector):
    _compiled: list[tuple[re.Pattern[str], str]]

    def detect(self, text: str) -> list[PIISpan]:
        spans: list[PIISpan] = []
        for regex, label in self._compiled:
            for match in regex.finditer(text):
                spans.append(PIISpan(match.start(), match.end(), label))
        return spans


class CustomPatternDetector(_CompiledPatternDetector):
    def __init__(
        self,
        patterns: list[dict] | None = None,
        keywords: list[dict] | None = None,
    ) -> None:
        self._compiled: list[tuple[re.Pattern[str], str]] = []

        for entry in patterns or []:
            self._compiled.append(
                (re.compile(entry["pattern"], re.UNICODE), entry["label"])
            )

        for entry in keywords or []:
            escaped = re.escape(entry["text"])
            self._compiled.append(
                (re.compile(rf"\b{escaped}\b", re.IGNORECASE | re.UNICODE), entry["label"])
            )

    @classmethod
    def from_yaml(cls, path: str) -> CustomPatternDetector:
        import yaml
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls(
            patterns=data.get("patterns", []),
            keywords=data.get("keywords", []),
        )


GLINER_LABEL_MAP: dict[str, str] = {
    "person": "NAME",
    "name": "NAME",
    "email": "EMAIL",
    "phone": "PHONE",
    "phone number": "PHONE",
    "address": "LOCATION",
    "location": "LOCATION",
    "organization": "ORG",
    "company": "ORG",
    "date": "DATE",
    "credit card": "ID",
    "ssn": "ID",
    "social security number": "ID",
    "account number": "ID",
    "ip address": "ID",
    "url": "URL",
    "username": "HANDLE",
}

GLINER_PII_LABELS: list[str] = [
    "person", "name", "email", "phone number", "address",
    "location", "organization", "date",
]


class GLiNERDetector(BaseDetector):
    def __init__(
        self,
        model_name: str = "knowledgator/gliner-pii-base-v1.0",
        labels: list[str] | None = None,
        threshold: float = 0.3,
        label_map: dict[str, str] | None = None,
        device: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._labels = labels or GLINER_PII_LABELS
        self._threshold = threshold
        self._label_map = label_map or GLINER_LABEL_MAP
        self._model = None
        self._load()

    def _load(self) -> None:
        if self._model is None:
            import torch
            from gliner import GLiNER

            device = self._device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            self._model = GLiNER.from_pretrained(self._model_name)
            self._model = self._model.to(device)

    def free_memory(self) -> None:
        self._model = None

    def detect(self, text: str) -> list[PIISpan]:
        if self._model is None:
            self._load()
        entities = self._model.predict_entities(
            text, self._labels, threshold=self._threshold
        )
        spans: list[PIISpan] = []
        for ent in entities:
            label = ent["label"].lower()
            internal_label = self._label_map.get(label, "PII")
            spans.append(PIISpan(ent["start"], ent["end"], internal_label))
        return spans


class RegexDetector(_CompiledPatternDetector):
    def __init__(
        self,
        strict: bool = False,
        academic: bool = False,
        gender_anonymize: bool = False,
    ) -> None:
        strict = strict or academic
        patterns = (
            _BASE_PATTERNS
            + (_STRICT_PATTERNS if strict else [])
            + (_ACADEMIC_PATTERNS if academic else [])
            + (_GENDER_PRONOUN_PATTERNS if gender_anonymize else [])
        )
        self._compiled = [
            (re.compile(pattern, re.UNICODE), label)
            for pattern, label in patterns
        ]

    def detect(self, text: str) -> list[PIISpan]:
        return super().detect(text) + find_ibans(text)


class PhoneNumberDetector(BaseDetector):
    def __init__(
        self,
        regions: tuple[str, ...] | list[str] = ("GB",),
        leniency: int | None = None,
    ) -> None:
        import phonenumbers as _phonenumbers

        self._phonenumbers = _phonenumbers
        self._regions = tuple(regions)
        self._leniency = (
            leniency if leniency is not None else _phonenumbers.Leniency.VALID
        )

    def detect(self, text: str) -> list[PIISpan]:
        seen: set[PIISpan] = set()
        for region in self._regions:
            matcher = self._phonenumbers.PhoneNumberMatcher(
                text, region, leniency=self._leniency
            )
            for match in matcher:
                seen.add(PIISpan(match.start, match.end, "PHONE"))
        return sorted(seen)
