from __future__ import annotations

import hashlib
import importlib.metadata
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from anonymizer._version import __version__

_TOOL_NAME = "text-anonymiser"
_PROV_NS = "urn:x-text-anonymiser:prov:"

DEFAULT_INSTITUTION = "Unknown Institution"
DEFAULT_CONTROLLER_ADDRESS = "(set via --controller-address)"
DEFAULT_DPO_CONTACT = "(set via --dpo-contact)"


def _tool_version() -> str:
    try:
        return importlib.metadata.version(_TOOL_NAME)
    except importlib.metadata.PackageNotFoundError:
        return __version__


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ProcessingStep:
    step: str
    config: dict = field(default_factory=dict)


@dataclass
class ProvenanceRecord:
    bundle_id: str
    started_at: str
    ended_at: str
    input_file: str
    input_sha256: str
    input_record_count: int
    output_file: str
    steps: list[ProcessingStep]
    responsible_party: str = ""

    def to_dict(self) -> dict:
        return {
            "schema_version": "1.0",
            "bundle_id": self.bundle_id,
            "created_at": self.ended_at,
            "provenance": {
                "raw_input": {
                    "path": self.input_file,
                    "sha256": self.input_sha256,
                    "record_count": self.input_record_count,
                },
                "output_file": self.output_file,
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "tool": _TOOL_NAME,
                "tool_version": _tool_version(),
                "responsible_party": self.responsible_party or "not set",
                "processing_steps": [
                    {"step": s.step, "config": s.config}
                    for s in self.steps
                ],
            },
        }

    def to_document(self) -> dict:
        doc = self.to_dict()
        doc["prov_o"] = self.to_jsonld()
        return doc

    def to_jsonld(self) -> dict:
        input_id   = f"{_PROV_NS}input-{self.input_sha256[:16]}"
        output_id  = f"{_PROV_NS}output-{self.bundle_id}"
        activity_id = f"{_PROV_NS}activity-{self.bundle_id}"
        agent_id   = f"{_PROV_NS}agent-{_TOOL_NAME}"
        party_id   = f"{_PROV_NS}responsible-party-{self.bundle_id}"

        graph = [
            {
                "@id": input_id,
                "@type": "prov:Entity",
                "dct:title": f"Raw input: {Path(self.input_file).name}",
                "anon:sha256": self.input_sha256,
                "anon:recordCount": self.input_record_count,
            },
            {
                "@id": output_id,
                "@type": "prov:Entity",
                "dct:title": f"Processed output: {Path(self.output_file).name}",
                "prov:wasDerivedFrom": {"@id": input_id},
                "prov:wasGeneratedBy": {"@id": activity_id},
            },
            {
                "@id": activity_id,
                "@type": "prov:Activity",
                "prov:startedAtTime": {
                    "@value": self.started_at,
                    "@type": "xsd:dateTime",
                },
                "prov:endedAtTime": {
                    "@value": self.ended_at,
                    "@type": "xsd:dateTime",
                },
                "prov:wasAssociatedWith": {"@id": agent_id},
                "prov:used": {"@id": input_id},
                "anon:steps": [
                    {"anon:step": s.step, "anon:config": s.config}
                    for s in self.steps
                ],
            },
            {
                "@id": agent_id,
                "@type": "prov:SoftwareAgent",
                "dct:title": _TOOL_NAME,
                "dct:version": _tool_version(),
                **({"prov:actedOnBehalfOf": {"@id": party_id}}
                   if self.responsible_party else {}),
            },
        ]

        if self.responsible_party:
            graph.append({
                "@id": party_id,
                "@type": "prov:Agent",
                "dct:description": self.responsible_party,
            })

        return {
            "@context": {
                "prov": "http://www.w3.org/ns/prov#",
                "dct":  "http://purl.org/dc/terms/",
                "xsd":  "http://www.w3.org/2001/XMLSchema#",
                "anon": _PROV_NS,
            },
            "@graph": graph,
        }


@dataclass
class RoPAEntry:
    record_id: str
    last_updated: str

    institution: str = DEFAULT_INSTITUTION
    controller_address: str = DEFAULT_CONTROLLER_ADDRESS
    dpo_contact: str = DEFAULT_DPO_CONTACT

    processing_activity: str = ""
    purpose: str = "Improve teaching quality through anonymised feedback analysis"
    lawful_basis: str = (
        "Article 6(1)(e) — public task (educational quality assurance)"
    )

    data_subject_categories: list[str] = field(
        default_factory=lambda: ["enrolled students"]
    )
    personal_data_categories: list[str] = field(
        default_factory=lambda: ["free-text course feedback"]
    )

    recipients: list[dict] = field(default_factory=list)
    retention: dict = field(default_factory=dict)
    technical_measures: dict = field(default_factory=dict)
    transfers_outside_eea: str = "None"

    dpia_required: bool = False
    dpia_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "schema_version": "1.0",
            "gdpr_article": "Article 30 — Records of Processing Activities",
            "ropa_entry": {
                "record_id": self.record_id,
                "last_updated": self.last_updated,
                "controller": {
                    "name": self.institution,
                    "address": self.controller_address,
                    "dpo_contact": self.dpo_contact,
                },
                "processing_activity": {
                    "name": self.processing_activity,
                    "purpose": self.purpose,
                    "lawful_basis": self.lawful_basis,
                },
                "data_subjects": {
                    "categories": self.data_subject_categories,
                },
                "personal_data_categories": {
                    "collected": self.personal_data_categories,
                    "special_categories": "none",
                },
                "recipients": self.recipients,
                "retention": self.retention,
                "technical_measures": self.technical_measures,
                "transfers_outside_eea": self.transfers_outside_eea,
                "dpia": {
                    "required": self.dpia_required,
                    "reason": self.dpia_reason,
                },
            },
        }


_LEVEL_NAMES: dict[str, str] = {
    "redact":     "PII Redaction",
    "flag":       "PII Redaction with Re-identification Risk Flagging",
    "paraphrase": "PII Redaction with LLM Paraphrasing",
    "aggregate":  "Comment Aggregation with Differential Privacy",
    "benchmark":  "Model Benchmarking for Anonymisation Research",
}

_RETENTION: dict[str, dict] = {
    "benchmark": {
        "raw_corpus": "Not retained — only processed outputs and metric scores are stored",
        "benchmark_results_json": "Duration of research project, then review",
    },
    "redact": {
        "raw_comments": "Deleted — not stored by pipeline",
        "redacted_output": "2 years, then review per institution policy",
    },
    "flag": {
        "raw_comments": "Deleted — not stored by pipeline",
        "redacted_output": "2 years, then review per institution policy",
        "risk_scores": "Internal use only; delete with output",
    },
    "paraphrase": {
        "raw_comments": "Deleted — not stored by pipeline",
        "paraphrased_output": "5 years, then review per institution policy",
    },
    "aggregate": {
        "raw_comments": "Deleted — not stored by pipeline",
        "aggregate_themes": "10 years (institutional archive)",
    },
}

_DPIA: dict[str, tuple[bool, str]] = {
    "benchmark": (
        False,
        (
            "Benchmark operates on already-anonymised or pseudonymised corpus. "
            "Only metric scores and aggregate statistics are retained. "
            "No individual comments appear in the output."
        ),
    ),
    "redact": (
        True,
        (
            "Individual redacted comments may still contain quasi-identifiers. "
            "Human review recommended before sharing outside the institution."
        ),
    ),
    "flag": (
        True,
        (
            "Individual redacted comments with risk scores may still allow "
            "re-identification. Human review of flagged items is required."
        ),
    ),
    "paraphrase": (
        False,
        (
            "LLM paraphrasing destroys stylometric fingerprints and quasi-identifiers. "
            "Near-anonymisation; residual risk from unique complaints only."
        ),
    ),
    "aggregate": (
        False,
        (
            "Output is aggregate-only with formal DP guarantees applied to counts. "
            "Individual re-identification is not possible at the output stage."
        ),
    ),
}


def build_provenance(
    input_file: str | None,
    output_file: str,
    started_at: str,
    ended_at: str,
    steps: list[ProcessingStep],
    responsible_party: str = "",
    input_record_count: int = 0,
    input_sha256: str | None = None,
) -> ProvenanceRecord:
    if input_sha256 is not None:
        sha = input_sha256
    elif input_file and Path(input_file).exists():
        sha = _sha256_file(input_file)
    else:
        sha = "N/A"

    if input_record_count == 0 and input_file and Path(input_file).exists():
        with open(input_file, encoding="utf-8") as fh:
            input_record_count = sum(1 for line in fh if line.strip())

    return ProvenanceRecord(
        bundle_id=str(uuid.uuid4()),
        started_at=started_at,
        ended_at=ended_at,
        input_file=input_file or "in-memory",
        input_sha256=sha,
        input_record_count=input_record_count,
        output_file=output_file,
        steps=steps,
        responsible_party=responsible_party,
    )


def build_ropa(
    provenance: ProvenanceRecord,
    level: str,
    institution: str = DEFAULT_INSTITUTION,
    controller_address: str = DEFAULT_CONTROLLER_ADDRESS,
    dpo_contact: str = DEFAULT_DPO_CONTACT,
) -> RoPAEntry:
    redact_step = next((s for s in provenance.steps if s.step == "redact"), None)
    agg_step    = next((s for s in provenance.steps if s.step == "aggregate"), None)

    providers = {
        s.config.get("llm_provider") for s in provenance.steps
        if s.config.get("llm_provider")
    }
    uses_claude = "claude" in providers
    if uses_claude:
        storage = (
            "Redacted comments sent to Anthropic's API (third-party processor) "
            "for the LLM step; all other processing local"
        )
    elif providers:
        storage = (
            "Local processing; the LLM step uses the operator's own Ollama "
            "server — no third-party cloud services"
        )
    else:
        storage = "Local processing only — no cloud services used"

    tech: dict = {
        "anonymization_pipeline": f"{_TOOL_NAME} v{_tool_version()}",
        "protection_level": level,
        "storage": storage,
    }
    if redact_step:
        tech["ner_model"]       = redact_step.config.get("ner_model", "N/A")
        tech["detection_mode"]  = redact_step.config.get("mode", "unknown")
    if agg_step:
        dp = agg_step.config.get("dp", {})
        if dp.get("enabled"):
            tech["dp_mechanism"] = (
                f"mechanism={dp.get('mechanism', 'laplace')}, "
                f"ε={dp.get('epsilon', 1.0)}, "
                f"min_group_size={dp.get('min_group_size', 3)}"
            )

    dpia_required, dpia_reason = _DPIA.get(level, (False, ""))
    transfers = (
        "Yes — redacted comments are sent to Anthropic (United States) for "
        "LLM processing; confirm the transfer mechanism (e.g. SCCs) in your "
        "agreement with Anthropic"
        if uses_claude else "None"
    )

    default_recipients = [
        {
            "recipient": "Internal QA / course improvement team",
            "data_shared": "pipeline output",
            "legal_basis": "internal processing",
        }
    ]
    if uses_claude:
        default_recipients.append({
            "recipient": "Anthropic (LLM API provider, processor)",
            "data_shared": "redacted comments (PII placeholders already applied)",
            "legal_basis": "processor agreement with the controller",
        })

    return RoPAEntry(
        record_id=f"PROC-{provenance.bundle_id[:8].upper()}",
        last_updated=provenance.ended_at.split("T")[0],
        institution=institution,
        controller_address=controller_address,
        dpo_contact=dpo_contact,
        processing_activity=_LEVEL_NAMES.get(level, "Comment processing"),
        technical_measures=tech,
        recipients=default_recipients,
        retention=_RETENTION.get(level, {}),
        dpia_required=dpia_required,
        dpia_reason=dpia_reason,
        transfers_outside_eea=transfers,
    )
