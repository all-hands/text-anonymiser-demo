from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .pipeline import ProtectionLevel
from .provenance import (
    DEFAULT_CONTROLLER_ADDRESS,
    DEFAULT_DPO_CONTACT,
    DEFAULT_INSTITUTION,
    ProcessingStep,
    ProvenanceRecord,
    build_provenance,
    build_ropa,
)
from .run_config import RunConfig

MODE_ACADEMIC = "academic"
MODE_CUSTOM = "custom"
MODE_BASIC = "basic"
MODE_STRICT = "strict"

SidecarKind = Literal["prov", "ropa"]

_SUFFIX: dict[SidecarKind, str] = {"prov": ".prov.json", "ropa": ".ropa.json"}
_LABEL: dict[SidecarKind, str] = {"prov": "Provenance written", "ropa": "RoPA entry written"}


def redaction_mode(cfg: RunConfig) -> str:
    if cfg.academic:
        return MODE_ACADEMIC
    if cfg.ner_labels is not None:
        return MODE_CUSTOM
    return MODE_STRICT if cfg.strict else MODE_BASIC


def dp_block(cfg: RunConfig) -> dict:
    dp = cfg.dp_config
    if dp is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "epsilon": dp.epsilon,
        "delta": dp.delta,
        "mechanism": dp.mechanism,
        "min_group_size": dp.min_group_size,
    }


def _llm_model(cfg: RunConfig) -> str:
    return cfg.ollama_model if cfg.llm_provider == "ollama" else cfg.claude_model


def steps_for_run(cfg: RunConfig) -> list[ProcessingStep]:
    redact_cfg: dict = {
        "ner_model": cfg.model or "disabled",
        "mode": redaction_mode(cfg),
    }
    if cfg.ner_labels is not None:
        redact_cfg["entities"] = ",".join(sorted(cfg.ner_labels))
    steps = [ProcessingStep(step="redact", config=redact_cfg)]

    level = cfg.level
    if level == ProtectionLevel.FLAG:
        steps.append(ProcessingStep(step="flag", config={
            "risk_threshold": cfg.risk_threshold,
            "class_size": cfg.class_size,
            "llm_provider": cfg.llm_provider,
            "llm_model": _llm_model(cfg),
        }))
    elif level == ProtectionLevel.PARAPHRASE:
        steps.append(ProcessingStep(step="paraphrase", config={
            "llm_provider": cfg.llm_provider,
            "llm_model": _llm_model(cfg),
        }))
    elif level == ProtectionLevel.AGGREGATE:
        steps.append(ProcessingStep(step="aggregate", config={
            "llm_provider": cfg.llm_provider,
            "llm_model": _llm_model(cfg),
            "dp": dp_block(cfg),
        }))
    return steps


def provenance_for_run(
    cfg: RunConfig,
    *,
    input_file: str | None,
    output_file: str,
    started_at: str,
    ended_at: str,
    responsible_party: str = "",
    input_record_count: int = 0,
    input_sha256: str | None = None,
) -> ProvenanceRecord:
    return build_provenance(
        input_file=input_file,
        output_file=output_file,
        started_at=started_at,
        ended_at=ended_at,
        steps=steps_for_run(cfg),
        responsible_party=responsible_party,
        input_record_count=input_record_count,
        input_sha256=input_sha256,
    )


@dataclass(frozen=True)
class ComplianceOptions:
    provenance: bool = False
    ropa: bool = False
    institution: str = DEFAULT_INSTITUTION
    controller_address: str = DEFAULT_CONTROLLER_ADDRESS
    dpo_contact: str = DEFAULT_DPO_CONTACT
    responsible_party: str = ""

    @property
    def requested(self) -> bool:
        return self.provenance or self.ropa


@dataclass(frozen=True)
class Sidecar:
    kind: SidecarKind
    name: str
    document: dict
    text: str

    @property
    def data(self) -> bytes:
        return self.text.encode("utf-8")

    @property
    def label(self) -> str:
        return _LABEL[self.kind]


def sidecar_name(output_name: str, kind: SidecarKind) -> str:
    return output_name + _SUFFIX[kind]


def _render(kind: SidecarKind, output_name: str, document: dict) -> Sidecar:
    text = json.dumps(document, indent=2, ensure_ascii=False)
    return Sidecar(kind=kind, name=sidecar_name(output_name, kind), document=document, text=text)


def build_sidecars(
    record: ProvenanceRecord,
    options: ComplianceOptions,
    *,
    output_name: str,
    level: str,
) -> list[Sidecar]:
    sidecars: list[Sidecar] = []
    if options.provenance:
        sidecars.append(_render("prov", output_name, record.to_document()))
    if options.ropa:
        entry = build_ropa(
            provenance=record,
            level=level,
            institution=options.institution,
            controller_address=options.controller_address,
            dpo_contact=options.dpo_contact,
        )
        sidecars.append(_render("ropa", output_name, entry.to_dict()))
    return sidecars


def write_sidecar_files(sidecars: Iterable[Sidecar], directory: Path) -> list[tuple[Sidecar, Path]]:
    written: list[tuple[Sidecar, Path]] = []
    for sidecar in sidecars:
        path = directory / sidecar.name
        path.write_bytes(sidecar.data)
        written.append((sidecar, path))
    return written


def add_compliance_arguments(parser: argparse.ArgumentParser) -> None:
    prov = parser.add_argument_group(
        "Provenance & compliance",
        "Write PROV-O and/or GDPR Article 30 RoPA sidecar files alongside the output.",
    )
    prov.add_argument(
        "--provenance", action="store_true",
        help=(
            "Write a PROV-O provenance sidecar (<output>.prov.json) "
            "capturing what was done, when, and with which config."
        ),
    )
    prov.add_argument(
        "--ropa", action="store_true",
        help=(
            "Write a GDPR Article 30 RoPA sidecar (<output>.ropa.json) "
            "documenting the legal and organisational processing context."
        ),
    )
    prov.add_argument(
        "--institution", default=DEFAULT_INSTITUTION, metavar="NAME",
        help="Institution name for the RoPA controller block.",
    )
    prov.add_argument(
        "--controller-address", default=DEFAULT_CONTROLLER_ADDRESS, metavar="ADDR",
        help="Controller postal address for the RoPA.",
    )
    prov.add_argument(
        "--dpo-contact", default=DEFAULT_DPO_CONTACT, metavar="EMAIL",
        help="Data Protection Officer contact e-mail for the RoPA.",
    )
    prov.add_argument(
        "--responsible-party", default="", metavar="NAME",
        help="Name / e-mail of the person who ran the run (embedded in PROV-O).",
    )


def options_from_args(args: argparse.Namespace) -> ComplianceOptions:
    return ComplianceOptions(
        provenance=args.provenance,
        ropa=args.ropa,
        institution=args.institution,
        controller_address=args.controller_address,
        dpo_contact=args.dpo_contact,
        responsible_party=args.responsible_party,
    )


__all__ = [
    "MODE_ACADEMIC",
    "MODE_BASIC",
    "MODE_CUSTOM",
    "MODE_STRICT",
    "ComplianceOptions",
    "Sidecar",
    "add_compliance_arguments",
    "build_sidecars",
    "dp_block",
    "options_from_args",
    "provenance_for_run",
    "redaction_mode",
    "sidecar_name",
    "steps_for_run",
    "write_sidecar_files",
]
