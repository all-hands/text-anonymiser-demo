from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

import anonymize
from anonymizer.compliance import (
    MODE_ACADEMIC,
    MODE_BASIC,
    MODE_CUSTOM,
    MODE_STRICT,
    ComplianceOptions,
    add_compliance_arguments,
    build_sidecars,
    options_from_args,
    redaction_mode,
    steps_for_run,
    write_sidecar_files,
)
from anonymizer.provenance import (
    DEFAULT_CONTROLLER_ADDRESS,
    DEFAULT_DPO_CONTACT,
    DEFAULT_INSTITUTION,
    ProcessingStep,
    ProvenanceRecord,
    build_provenance,
    build_ropa,
)
from anonymizer.run_config import RunConfig
from benchmark.adapters.base import ModelAdapter, ModelInfo
from benchmark.metrics.base import BaseMetric, MetricResult, MetricSuite
from benchmark.suite import BenchmarkSuite
from benchmark.tasks.base import BenchmarkTask, TaskResult

ROOT = Path(__file__).resolve().parents[1]

OLLAMA_MODEL = "llama3.2"
CLAUDE_MODEL = "claude-sonnet-5-5"


def _cli_cfg(*flags: str) -> RunConfig:
    argv = ["-i", "in.txt", "-o", "out.txt", "--ollama-model", OLLAMA_MODEL,
            "--claude-model", CLAUDE_MODEL, *flags]
    return anonymize.config_from_args(anonymize.build_parser().parse_args(argv))


def _ui_cfg(
    *,
    model: str | None,
    level: str,
    det_mode: str,
    provider: str = "ollama",
    dp_enabled: bool = False,
    dp_epsilon: float = 1.0,
    dp_delta: float = 0.0,
    dp_mechanism: str = "laplace",
    dp_min_group: int = 3,
) -> RunConfig:
    strict = det_mode != "Basic (names + obvious identifiers)"
    academic = det_mode == "Academic"
    return RunConfig(
        model=model,
        strict=strict,
        academic=academic,
        level=level,
        llm_provider=provider,
        ollama_model=OLLAMA_MODEL,
        claude_model=CLAUDE_MODEL,
        dp_enabled=dp_enabled,
        dp_epsilon=dp_epsilon,
        dp_delta=dp_delta,
        dp_mechanism=dp_mechanism,
        dp_min_group=dp_min_group,
    )


_UI_MODES = {
    "strict": "Strict",
    "academic": "Academic",
    "basic": "Basic (names + obvious identifiers)",
}


@pytest.mark.parametrize("model", [None, "en_core_web_trf"])
@pytest.mark.parametrize("provider", ["ollama", "claude"])
@pytest.mark.parametrize("level", ["redact", "flag", "paraphrase"])
@pytest.mark.parametrize("cli_mode_flags, ui_mode", [
    ([], "strict"),
    (["--academic"], "academic"),
    (["--basic"], "basic"),
])
def test_cli_and_ui_configs_produce_identical_steps(
    model, provider, level, cli_mode_flags, ui_mode,
) -> None:
    cli_flags = list(cli_mode_flags) + ["--level", level, "--llm-provider", provider]
    if model is None:
        cli_flags.append("--no-ner")
    cli = _cli_cfg(*cli_flags)
    ui = _ui_cfg(model=model, level=level, det_mode=_UI_MODES[ui_mode], provider=provider)
    assert steps_for_run(cli) == steps_for_run(ui)


@pytest.mark.parametrize("dp_on", [False, True])
@pytest.mark.parametrize("provider", ["ollama", "claude"])
def test_aggregate_steps_match_including_dp(dp_on, provider) -> None:
    dp_flags = (
        ["--dp", "--epsilon", "2.5", "--delta", "1e-5", "--dp-mechanism", "gaussian",
         "--min-group-size", "5"]
        if dp_on else []
    )
    cli = _cli_cfg("--level", "aggregate", "--llm-provider", provider, *dp_flags)
    ui = _ui_cfg(
        model="en_core_web_trf", level="aggregate", det_mode=_UI_MODES["strict"],
        provider=provider, dp_enabled=dp_on,
        dp_epsilon=2.5 if dp_on else 1.0,
        dp_delta=1e-5 if dp_on else 0.0,
        dp_mechanism="gaussian" if dp_on else "laplace",
        dp_min_group=5 if dp_on else 3,
    )
    assert steps_for_run(cli) == steps_for_run(ui)


def test_aggregate_dp_block_has_one_shape() -> None:
    off = steps_for_run(_cli_cfg("--level", "aggregate"))[-1].config["dp"]
    assert off == {"enabled": False}

    on = steps_for_run(_cli_cfg("--level", "aggregate", "--dp", "--epsilon", "2.0"))[-1]
    assert list(on.config["dp"]) == ["enabled", "epsilon", "delta", "mechanism", "min_group_size"]
    assert on.config["dp"]["epsilon"] == 2.0


def test_step_sequence_follows_the_level() -> None:
    names = {
        level: [s.step for s in steps_for_run(_cli_cfg("--no-ner", "--level", level))]
        for level in ("redact", "flag", "paraphrase", "aggregate")
    }
    assert names == {
        "redact": ["redact"],
        "flag": ["redact", "flag"],
        "paraphrase": ["redact", "paraphrase"],
        "aggregate": ["redact", "aggregate"],
    }


def test_flag_and_paraphrase_steps_carry_the_model_for_the_provider() -> None:
    ollama = steps_for_run(_cli_cfg("--no-ner", "--level", "flag"))[-1].config
    claude = steps_for_run(_cli_cfg("--no-ner", "--level", "paraphrase", "--llm-provider", "claude"))[-1].config
    assert ollama["llm_model"] == OLLAMA_MODEL
    assert claude["llm_provider"] == "claude"
    assert claude["llm_model"] == CLAUDE_MODEL


@pytest.mark.parametrize("flags, expected", [
    ([], MODE_STRICT),
    (["--basic"], MODE_BASIC),
    (["--academic"], MODE_ACADEMIC),
    (["--entities", "name,email"], MODE_CUSTOM),
])
def test_cli_mode_vocabulary(flags, expected) -> None:
    assert redaction_mode(_cli_cfg("--no-ner", *flags)) == expected


def test_ui_only_writes_the_shared_vocabulary() -> None:
    written = {
        redaction_mode(_ui_cfg(model=None, level="redact", det_mode=det))
        for det in _UI_MODES.values()
    }
    assert written == {MODE_ACADEMIC, MODE_STRICT, MODE_BASIC}
    assert "default" not in written


def test_custom_entities_are_recorded_normalised() -> None:
    redact = steps_for_run(_cli_cfg("--no-ner", "--entities", "org, person"))[0].config
    assert redact["mode"] == MODE_CUSTOM
    assert redact["entities"] == "ORG,PERSON"


def _record(cfg: RunConfig | None = None) -> ProvenanceRecord:
    return build_provenance(
        input_file=None,
        output_file="out/x.txt",
        started_at="2026-11-11T10:00:00+00:00",
        ended_at="2026-11-11T10:00:05+00:00",
        steps=steps_for_run(cfg or _cli_cfg("--no-ner")),
        responsible_party="Zoë Tester",
        input_record_count=3,
        input_sha256="ab" * 32,
    )


def test_sidecar_names_follow_the_output_name() -> None:
    sidecars = build_sidecars(
        _record(), ComplianceOptions(provenance=True, ropa=True),
        output_name="x.txt", level="redact",
    )
    assert [s.name for s in sidecars] == ["x.txt.prov.json", "x.txt.ropa.json"]
    assert [s.label for s in sidecars] == ["Provenance written", "RoPA entry written"]


def test_only_requested_sidecars_are_rendered() -> None:
    assert build_sidecars(_record(), ComplianceOptions(), output_name="x.txt", level="redact") == []
    only_ropa = build_sidecars(
        _record(), ComplianceOptions(ropa=True), output_name="x.txt", level="redact",
    )
    assert [s.kind for s in only_ropa] == ["ropa"]
    assert not ComplianceOptions().requested
    assert ComplianceOptions(provenance=True).requested


def test_sidecar_bytes_are_the_documents_as_utf8_json() -> None:
    record = _record()
    prov, ropa = build_sidecars(
        record,
        ComplianceOptions(provenance=True, ropa=True, institution="Université X"),
        output_name="x.txt",
        level="redact",
    )
    assert prov.data == json.dumps(record.to_document(), indent=2, ensure_ascii=False).encode("utf-8")
    assert "prov_o" in json.loads(prov.data)
    assert prov.data.decode("utf-8") == prov.text

    expected_ropa = build_ropa(record, level="redact", institution="Université X",
                               controller_address=DEFAULT_CONTROLLER_ADDRESS,
                               dpo_contact=DEFAULT_DPO_CONTACT).to_dict()
    assert ropa.data == json.dumps(expected_ropa, indent=2, ensure_ascii=False).encode("utf-8")
    assert "Zoë Tester".encode() in prov.data
    assert "Université X".encode() in ropa.data


def test_sidecar_defaults_are_the_placeholder_controller_block() -> None:
    opts = ComplianceOptions()
    assert (opts.institution, opts.controller_address, opts.dpo_contact) == (
        DEFAULT_INSTITUTION, DEFAULT_CONTROLLER_ADDRESS, DEFAULT_DPO_CONTACT,
    )


def test_write_sidecar_files_puts_bytes_beside_the_output(tmp_path: Path) -> None:
    sidecars = build_sidecars(
        _record(), ComplianceOptions(provenance=True, ropa=True),
        output_name="report.txt", level="redact",
    )
    written = write_sidecar_files(sidecars, tmp_path)
    assert [p for _, p in written] == [tmp_path / "report.txt.prov.json", tmp_path / "report.txt.ropa.json"]
    for sidecar, path in written:
        assert path.read_bytes() == sidecar.data


def test_cli_writes_sidecars_whose_steps_are_the_shared_steps(tmp_path: Path) -> None:
    src, dst = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text("Call +44 7700 900123 today.\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(ROOT / "anonymize.py"), "-i", str(src), "-o", str(dst),
         "--no-ner", "--basic", "--provenance", "--ropa", "--responsible-party", "Tester"],
        check=True, capture_output=True, cwd=ROOT,
    )
    prov = json.loads((tmp_path / "out.txt.prov.json").read_text(encoding="utf-8"))
    ropa = json.loads((tmp_path / "out.txt.ropa.json").read_text(encoding="utf-8"))

    steps = [{"step": s.step, "config": s.config} for s in steps_for_run(_cli_cfg("--no-ner", "--basic"))]
    assert prov["provenance"]["processing_steps"] == steps
    assert prov["provenance"]["responsible_party"] == "Tester"
    assert ropa["ropa_entry"]["technical_measures"]["detection_mode"] == MODE_BASIC


RoPA_FLAGS = {
    "--provenance": ("provenance", False),
    "--ropa": ("ropa", False),
    "--institution": ("institution", DEFAULT_INSTITUTION),
    "--controller-address": ("controller_address", DEFAULT_CONTROLLER_ADDRESS),
    "--dpo-contact": ("dpo_contact", DEFAULT_DPO_CONTACT),
    "--responsible-party": ("responsible_party", ""),
}


def test_the_six_flags_have_the_documented_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_compliance_arguments(parser)
    args = parser.parse_args([])
    for flag, (dest, default) in RoPA_FLAGS.items():
        assert getattr(args, dest) == default, flag
    assert options_from_args(args) == ComplianceOptions()


def test_cli_parser_declares_the_flags_through_the_shared_helper() -> None:
    dests = {a.dest for a in anonymize.build_parser()._actions}
    assert {dest for dest, _ in RoPA_FLAGS.values()} <= dests


def test_no_front_end_redeclares_the_rope_flags() -> None:
    for front_end in ("anonymize.py", "benchmark_cli.py", "streamlit_app.py"):
        assert '"--dpo-contact"' not in (ROOT / front_end).read_text(encoding="utf-8")
    assert '"--dpo-contact"' in (ROOT / "anonymizer" / "compliance.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("front_end", ["anonymize.py", "streamlit_app.py"])
def test_front_ends_build_no_processing_steps_by_hand(front_end: str) -> None:
    source = (ROOT / front_end).read_text(encoding="utf-8")
    assert "ProcessingStep(" not in source
    assert "from anonymizer.compliance import" in source


class _FakeAdapter(ModelAdapter):
    def info(self) -> ModelInfo:
        return ModelInfo(name="fake-model", backend="fake")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return ""


class _CountMetric(BaseMetric):
    def name(self) -> str:
        return "count"

    def compute(self, originals: list[str], transformed: list[str]) -> MetricResult:
        return MetricResult(self.name(), float(len(transformed)), "higher_is_better")


class _EchoTask(BenchmarkTask):
    def name(self) -> str:
        return "echo"

    def run(self, adapter: ModelAdapter, texts: list[str]) -> TaskResult:
        return TaskResult(
            task_name=self.name(),
            model_name=adapter.info().name,
            originals=list(texts),
            transformed=list(texts),
        )


def _bench_run(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("a\nb\n", encoding="utf-8")
    suite = BenchmarkSuite(
        models=[_FakeAdapter()],
        tasks=[_EchoTask()],
        metrics=MetricSuite([_CountMetric()]),
        corpus=["a", "b"],
        corpus_path=str(corpus),
        responsible_party="Tester",
    )
    return suite.run(warmup=False)


def test_benchmark_run_exposes_its_record_and_the_dict_is_rendered_from_it(tmp_path: Path) -> None:
    run = _bench_run(tmp_path)
    assert isinstance(run.provenance_record, ProvenanceRecord)
    assert run.provenance == run.provenance_record.to_document()
    assert run.provenance_record.steps[0].step == "benchmark"


def test_benchmark_sidecars_are_the_run_record_rendered(tmp_path: Path) -> None:
    import benchmark_cli

    run = _bench_run(tmp_path)
    out = tmp_path / "results.json"
    args = argparse.Namespace(
        provenance=True, ropa=True, institution="Uni", controller_address="addr",
        dpo_contact="dpo@example.org", responsible_party="Tester",
    )
    benchmark_cli._write_benchmark_sidecars(args, run, out)

    prov = json.loads((tmp_path / "results.json.prov.json").read_text(encoding="utf-8"))
    ropa = json.loads((tmp_path / "results.json.ropa.json").read_text(encoding="utf-8"))
    assert prov == run.provenance
    assert ropa == build_ropa(
        run.provenance_record, level="benchmark", institution="Uni",
        controller_address="addr", dpo_contact="dpo@example.org",
    ).to_dict()
    assert ropa["ropa_entry"]["processing_activity"]["name"] == (
        "Model Benchmarking for Anonymisation Research"
    )


def test_benchmark_writes_nothing_without_the_flags(tmp_path: Path) -> None:
    import benchmark_cli

    run = _bench_run(tmp_path)
    args = argparse.Namespace(
        provenance=False, ropa=False, institution=DEFAULT_INSTITUTION,
        controller_address=DEFAULT_CONTROLLER_ADDRESS, dpo_contact=DEFAULT_DPO_CONTACT,
        responsible_party="",
    )
    benchmark_cli._write_benchmark_sidecars(args, run, tmp_path / "results.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus.txt"]


def test_benchmark_cli_declares_the_six_flags_through_the_shared_helper() -> None:
    import benchmark_cli

    dests = {a.dest for a in benchmark_cli.build_parser()._actions}
    assert {dest for dest, _ in RoPA_FLAGS.values()} <= dests


def test_ropa_reports_unknown_when_a_redact_step_has_no_mode() -> None:
    record = build_provenance(
        input_file=None,
        output_file="out/x.txt",
        started_at="2026-11-11T10:00:00+00:00",
        ended_at="2026-11-11T10:00:05+00:00",
        steps=[ProcessingStep(step="redact", config={"ner_model": "disabled"})],
        input_sha256="ab" * 32,
    )
    measures = build_ropa(record, level="redact").to_dict()["ropa_entry"]["technical_measures"]
    assert measures["detection_mode"] == "unknown"
