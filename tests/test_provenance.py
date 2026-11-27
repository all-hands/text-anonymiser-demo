from __future__ import annotations

import importlib.metadata

import pytest

import anonymizer
from anonymizer import provenance
from anonymizer.provenance import (
    ProcessingStep,
    ProvenanceRecord,
    build_provenance,
    build_ropa,
)

TOOL_NAME = "text-anonymiser"


def _make_record() -> ProvenanceRecord:
    return build_provenance(
        input_file=None,
        output_file="out/redacted.txt",
        started_at="2026-11-11T10:00:00+00:00",
        ended_at="2026-11-11T10:00:05+00:00",
        steps=[ProcessingStep(step="redact", config={"mode": "strict"})],
        responsible_party="Test Controller",
        input_record_count=3,
        input_sha256="ab" * 32,
    )


def test_to_dict_names_the_package() -> None:
    record = _make_record()
    assert record.to_dict()["provenance"]["tool"] == TOOL_NAME


def test_jsonld_software_agent_names_the_package() -> None:
    record = _make_record()
    graph = record.to_jsonld()["@graph"]
    agents = [n for n in graph if n["@type"] == "prov:SoftwareAgent"]
    assert len(agents) == 1
    assert agents[0]["dct:title"] == TOOL_NAME


def test_ropa_names_the_package() -> None:
    ropa = build_ropa(_make_record(), level="redact")
    pipeline = ropa.to_dict()["ropa_entry"]["technical_measures"][
        "anonymization_pipeline"
    ]
    assert pipeline.startswith(f"{TOOL_NAME} v")


def test_tool_version_prefers_installed_metadata() -> None:
    try:
        expected = importlib.metadata.version(TOOL_NAME)
    except importlib.metadata.PackageNotFoundError:
        expected = anonymizer.__version__
    assert provenance._tool_version() == expected


def test_tool_version_falls_back_to_package_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    assert provenance._tool_version() == anonymizer.__version__


def test_emitted_version_is_the_package_version() -> None:
    record = _make_record()
    assert record.to_dict()["provenance"]["tool_version"] == (
        anonymizer.__version__
    )
    assert provenance._tool_version() == anonymizer.__version__


def test_jsonld_activity_links_to_the_agent() -> None:
    record = _make_record()
    graph = record.to_jsonld()["@graph"]
    agent = next(n for n in graph if n["@type"] == "prov:SoftwareAgent")
    activity = next(n for n in graph if n["@type"] == "prov:Activity")
    assert activity["prov:wasAssociatedWith"] == {"@id": agent["@id"]}
    assert agent["@id"] == f"{provenance._PROV_NS}agent-{TOOL_NAME}"


def test_jsonld_agent_version_is_reported_version() -> None:
    record = _make_record()
    graph = record.to_jsonld()["@graph"]
    agent = next(n for n in graph if n["@type"] == "prov:SoftwareAgent")
    assert agent["dct:version"] == provenance._tool_version()


def test_ropa_technical_measures_carry_tool_and_version() -> None:
    ropa = build_ropa(_make_record(), level="redact")
    measures = ropa.to_dict()["ropa_entry"]["technical_measures"]
    assert measures["anonymization_pipeline"] == (
        f"{TOOL_NAME} v{provenance._tool_version()}"
    )


def _record_with_llm(provider: str) -> ProvenanceRecord:
    return build_provenance(
        input_file=None,
        output_file="out/para.txt",
        started_at="2026-11-11T10:00:00+00:00",
        ended_at="2026-11-11T10:00:05+00:00",
        steps=[
            ProcessingStep(step="redact", config={"mode": "strict"}),
            ProcessingStep(step="paraphrase", config={"llm_provider": provider}),
        ],
        responsible_party="Test Controller",
        input_record_count=3,
        input_sha256="ab" * 32,
    )


def test_ropa_records_claude_as_transfer_and_recipient() -> None:
    entry = build_ropa(_record_with_llm("claude"), level="paraphrase").to_dict()["ropa_entry"]
    assert entry["transfers_outside_eea"].startswith("Yes")
    assert "Anthropic" in entry["technical_measures"]["storage"]
    assert any("Anthropic" in r["recipient"] for r in entry["recipients"])


@pytest.mark.parametrize("provider", ["ollama", None])
def test_ropa_without_claude_reports_no_transfer(provider) -> None:
    record = _record_with_llm(provider) if provider else _make_record()
    entry = build_ropa(record, level="paraphrase").to_dict()["ropa_entry"]
    assert entry["transfers_outside_eea"] == "None"
    assert "Anthropic" not in entry["technical_measures"]["storage"]
    assert not any("Anthropic" in r["recipient"] for r in entry["recipients"])
