from ._version import __version__
from .aggregator import AggregationParseError, Aggregator, ThemeSummary
from .detectors import (
    ACADEMIC_NER_LABELS,
    DEFAULT_NER_LABELS,
    STRICT_NER_LABELS,
    GLiNERDetector,
)
from .dp import DPConfig
from .language import (
    LANGUAGE_MODEL_MAP,
    detect_corpus_language,
    detect_language,
    model_for_language,
)
from .llm import BaseLLMBackend, ClaudeBackend, OllamaBackend
from .paraphraser import Paraphraser, ParaphraseResult
from .pipeline import AnonymizationPipeline, AnonymizationStats, ProtectionLevel
from .plugins import discover_benchmark_adapters, discover_llm_backends
from .provenance import (
    ProcessingStep,
    ProvenanceRecord,
    RoPAEntry,
    build_provenance,
    build_ropa,
)
from .quasi_identifiers import QuasiIdentifierScorer, RiskAssessment
from .replacer import DEFAULT_PLACEHOLDERS, PIIReplacer
from .structured import CommentRecord, records_to_json, save_records

__all__ = [
    "ACADEMIC_NER_LABELS",
    "DEFAULT_NER_LABELS",
    "DEFAULT_PLACEHOLDERS",
    "LANGUAGE_MODEL_MAP",
    "STRICT_NER_LABELS",
    "AggregationParseError",
    "Aggregator",
    "AnonymizationPipeline",
    "AnonymizationStats",
    "BaseLLMBackend",
    "ClaudeBackend",
    "CommentRecord",
    "DPConfig",
    "GLiNERDetector",
    "OllamaBackend",
    "PIIReplacer",
    "ParaphraseResult",
    "Paraphraser",
    "ProcessingStep",
    "ProtectionLevel",
    "ProvenanceRecord",
    "QuasiIdentifierScorer",
    "RiskAssessment",
    "RoPAEntry",
    "ThemeSummary",
    "__version__",
    "build_provenance",
    "build_ropa",
    "detect_corpus_language",
    "detect_language",
    "discover_benchmark_adapters",
    "discover_llm_backends",
    "model_for_language",
    "records_to_json",
    "save_records",
]
