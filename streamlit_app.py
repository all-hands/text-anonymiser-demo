from __future__ import annotations

import hashlib
import os
import threading

import streamlit as st

from anonymizer import demo_cache
from anonymizer.compliance import build_sidecars, provenance_for_run
from anonymizer.detectors import (
    BaseDetector,
    GLiNERDetector,
    SpacyNERDetector,
)
from anonymizer.ingest import read_document
from anonymizer.llm.demo_backend import is_demo_mode
from anonymizer.llm.demo_backend import sample_path as demo_sample_path
from anonymizer.llm.ollama_backend import DEFAULT_OLLAMA_URL
from anonymizer.pipeline import (
    AnonymizationPipeline,
    ProtectionLevel,
    SharedModelDetector,
)
from anonymizer.run_config import (
    RunConfig,
    build_pipeline,
    parse_model_spec,
)
from app_common import check_password, env_float, env_int, page_license_footer
from app_results import render_results
from app_settings import privacy_caption
from app_sidebar import render_sidebar

st.set_page_config(
    page_title="Text Anonymiser",
    page_icon="🔒",
    layout="wide",
)

if not check_password():
    st.stop()

_env_float = env_float
_env_int = env_int

DEMO_MODE = is_demo_mode()
DEMO_SAMPLE_PATH = str(demo_sample_path())


class _DemoUpload:
    def __init__(self, path: str) -> None:
        self.name = os.path.basename(path)
        with open(path, "rb") as fh:
            self._data = fh.read()
        self.size = len(self._data)

    def read(self) -> bytes:
        return self._data


class _PastedText(_DemoUpload):
    def __init__(self, text: str) -> None:
        self.name = "pasted_text.txt"
        self._data = text.encode("utf-8")
        self.size = len(self._data)


OLLAMA_BASE_URL = (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL).rstrip("/")

MAX_UPLOAD_MB = _env_float("MAX_UPLOAD_MB", 5.0)
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)

MAX_RUN_CHARS = _env_int("MAX_RUN_CHARS", 2_000_000)


@st.cache_resource(show_spinner=False)
def _shared_ner_model(
    kind: str,
    model_name: str | None,
    labels_frozen: tuple[str, ...],
) -> tuple[BaseDetector, threading.Lock]:
    if kind == "gliner":
        detector: BaseDetector = (
            GLiNERDetector() if model_name is None else GLiNERDetector(model_name=model_name)
        )
    elif kind == "presidio":
        from anonymizer.presidio_backend import PresidioDetector

        detector = PresidioDetector(spacy_model=model_name)
    else:
        detector = SpacyNERDetector(
            model_name=model_name, ner_labels=frozenset(labels_frozen)
        )
    return detector, threading.Lock()


def _cached_detector_factory(
    model_spec: str,
    ner_labels: frozenset[str] | set[str],
) -> BaseDetector:
    spec = parse_model_spec(model_spec)
    labels = tuple(sorted(ner_labels)) if spec.kind == "spacy" else ()
    detector, lock = _shared_ner_model(spec.kind, spec.name, labels)
    return SharedModelDetector(detector, lock)


def _demo_detector_factory(
    model_spec: str,
    ner_labels: frozenset[str] | set[str],
) -> BaseDetector:
    live = None
    if demo_cache.runs_live(model_spec):
        def live() -> BaseDetector:
            return _cached_detector_factory(model_spec, ner_labels)
    return demo_cache.ReplayDetector(
        demo_cache.load_cache(), demo_cache.engine_key(model_spec, ner_labels), live,
    )


def _demo_detection_note(cfg: RunConfig, raw_text: str) -> tuple[bool, str | None]:
    if cfg.model is None or cfg.auto_language:
        return True, None
    engine = demo_cache.engine_key(cfg.model, demo_cache.ner_labels_for(cfg.strict, cfg.academic))
    cache = demo_cache.load_cache()
    hits, total = cache.coverage(engine, raw_text.splitlines())
    live = demo_cache.runs_live(cfg.model)
    if hits < total and not live:
        return False, (
            f"**{cfg.model}** is shown for the demo texts only: its detections were "
            "precomputed on a GPU machine, and this server cannot run it "
            f"({total - hits} of {total} texts here are not among the demo texts). "
            "Pick a demo text set, or choose an installed spaCy model or "
            "*Regex only (no model)* in **Model** to run your text live."
        )
    if hits == 0:
        return True, None
    info = cache.info(engine)
    model = info.get("spec", cfg.model)
    details = [
        f"version {v}" for v in [
            info.get("model_version") or info.get("spacy_model_version")
            or (info.get("hf_revision") or "")[:8]
        ] if v
    ]
    if info.get("presidio_version"):
        details.append(f"Presidio {info['presidio_version']}")
    if info.get("device"):
        details.append(info["device"])
    details.append(cache.meta.get("built_on", "date unknown"))
    note = (
        f"**Precomputed result:** the {model} detections for {hits} of {total} texts "
        f"were computed in advance with the real model ({', '.join(details)}) "
        "and replayed here"
    )
    if hits < total:
        note += f"; the other {total - hits} ran live on this server"
    note += (
        ". The regex patterns and the replacement step are applied live"
    )
    if cfg.level != ProtectionLevel.REDACT:
        note += (
            "; the LLM step (risk score, paraphrase or themes) came from the "
            "demo simulator: authored rewrites and themes for the course "
            "feedback set, simple rules for everything else"
        )
    return True, note + "."


def _get_session_pipeline(cfg: RunConfig, factory=_cached_detector_factory) -> AnonymizationPipeline:
    cached = st.session_state.get("pipeline")
    if cached is not None and st.session_state.get("pipeline_config") == cfg:
        return cached
    pipeline = build_pipeline(cfg, detector_factory=factory)
    st.session_state["pipeline"] = pipeline
    st.session_state["pipeline_config"] = cfg
    return pipeline


settings = render_sidebar(
    demo_mode=DEMO_MODE,
    ollama_url=OLLAMA_BASE_URL,
    max_upload_mb=MAX_UPLOAD_MB,
    max_upload_bytes=MAX_UPLOAD_BYTES,
)
run_cfg = settings.run
ui = settings.ui

st.title("Text Anonymiser")
st.caption(
    privacy_caption(
        run_cfg.level,
        run_cfg.llm_provider,
        demo_mode=DEMO_MODE,
        ollama_url=OLLAMA_BASE_URL,
    )
)

uploaded = st.file_uploader(
    "Upload comments: .txt (one comment per line), .docx (one paragraph "
    "per comment) or .xlsx (one row per comment)",
    type=["txt", "docx", "xlsx"],
    accept_multiple_files=True,
)

if DEMO_MODE:
    _sets = demo_cache.demo_sets()
    if _sets:
        _sets[0] = {**_sets[0], "path": DEMO_SAMPLE_PATH}
    else:
        _sets = [{"title": "Course feedback", "path": DEMO_SAMPLE_PATH, "count": 0}]
    _set_idx = st.selectbox(
        "Demo text set",
        range(len(_sets)),
        format_func=lambda i: f"{_sets[i]['title']} ({_sets[i].get('count', '?')} texts)",
        help="Fictional texts. Their NER detections are precomputed for every "
             "engine offered under Model, so results appear immediately.",
    )
    if _sets[_set_idx].get("description"):
        st.caption(_sets[_set_idx]["description"])
    _pasted = st.text_area(
        "Or paste your own text (one comment per line)",
        key="demo_paste",
        height=100,
    )
    _set_path = _sets[_set_idx]["path"]
    if uploaded:
        st.caption("Demo mode: your upload replaces the demo text set.")
    elif _pasted.strip():
        uploaded = [_PastedText(_pasted)]
        st.caption("Demo mode: your pasted text replaces the demo text set.")
    elif os.path.isfile(_set_path):
        uploaded = [_DemoUpload(_set_path)]
        st.info(
            "**Demo mode: fictional sample data loaded** "
            f"(`{uploaded[0].name}`). Press **Run**, paste text or upload your "
            "own file to replace it. LLM responses are simulated."
        )
    else:
        st.warning("Demo mode: the bundled sample file is missing; upload a file to continue.")

run_button = st.button("Run", type="primary", disabled=not uploaded)

if run_button and uploaded:
    model_label = ui.model_label
    top_n = ui.top_n
    build_key = ui.build_key
    whitelist_set = ui.whitelist
    gen_provenance = ui.gen_provenance
    gen_ropa = ui.gen_ropa
    level_enum = run_cfg.level
    risk_threshold = run_cfg.risk_threshold
    dp_min_group = run_cfg.dp_min_group
    with st.spinner(f"Loading pipeline ({model_label}) …"):
        try:
            pipeline = _get_session_pipeline(
                run_cfg, _demo_detector_factory if DEMO_MODE else _cached_detector_factory,
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to initialise pipeline: {exc}")
            st.stop()

    results_list = []

    with st.spinner("Processing …"):
        progress_bar_placeholder = st.empty()

        total_chars = 0
        for file_idx, uploaded_file in enumerate(uploaded, 1):
            if uploaded_file.size > MAX_UPLOAD_BYTES:
                st.error(
                    f"**{uploaded_file.name}** is "
                    f"{uploaded_file.size / (1024 * 1024):.1f} MB — over this "
                    f"server's {MAX_UPLOAD_MB:g} MB per-file limit. Split the "
                    "file and upload the parts separately."
                )
                continue

            try:
                raw_text = read_document(uploaded_file.read(), uploaded_file.name)
            except ValueError as exc:
                st.error(f"**{uploaded_file.name}:** {exc}")
                continue

            if total_chars + len(raw_text) > MAX_RUN_CHARS:
                st.error(
                    f"**Run limit reached:** this server processes at most "
                    f"{MAX_RUN_CHARS:,} characters per run"
                    + (f" ({total_chars:,} already processed)" if total_chars else "")
                    + f". **{uploaded_file.name}** would exceed it — split the "
                    "input and run it in parts."
                )
                break

            demo_note = None
            if DEMO_MODE:
                can_run, demo_note = _demo_detection_note(run_cfg, raw_text)
                if not can_run:
                    st.warning(demo_note)
                    continue

            total_chars += len(raw_text)
            file_label = uploaded_file.name
            if len(uploaded) > 1:
                file_label = f"[{file_idx}/{len(uploaded)}] {uploaded_file.name}"

            def update_redaction_progress(completed: int, total: int) -> None:
                pct = min(1.0, completed / total) if total > 0 else 1.0
                progress_bar_placeholder.progress(
                    pct, text=f"Redacting {file_label}: {completed}/{total} lines...",  # noqa: B023
                )

            def update_llm_progress(completed: int, total: int) -> None:
                pct = min(1.0, completed / total) if total > 0 else 1.0
                progress_bar_placeholder.progress(
                    pct, text=f"LLM processing {file_label}: {completed}/{total} items...",  # noqa: B023
                )

            try:
                corpus_run = pipeline.run_text(
                    raw_text,
                    top_terms_limit=top_n,
                    llm_progress_callback=update_llm_progress,
                    redaction_progress_callback=update_redaction_progress,
                    whitelist=whitelist_set,
                    build_key=build_key,
                )
                anonymized_text, stats = corpus_run.text, corpus_run.stats
                for _lang_warning in pipeline.language_warnings:
                    st.warning(
                        f"**{uploaded_file.name}:** {_lang_warning}  \n"
                        "Review the output carefully, or pick a language-specific "
                        "spaCy model manually."
                    )
            except ConnectionError as exc:
                st.error(
                    f"**LLM connection failed:** {exc}\n\n"
                    "Make sure Ollama is running (`ollama serve`) or switch to "
                    "the **Claude** provider in the LLM settings sidebar."
                )
                st.stop()
            except Exception as exc:  # noqa: BLE001
                st.error(f"**Processing failed on {uploaded_file.name}:** {exc}")
                st.stop()

            suffix = f"_{level_enum.value}" if level_enum != ProtectionLevel.REDACT else "_redacted"
            ext = ".json" if level_enum == ProtectionLevel.AGGREGATE else ".txt"
            output_filename = (
                f"{os.path.splitext(uploaded_file.name)[0]}{suffix}{ext}"
            )

            prov_json_str: str | None = None
            ropa_json_str: str | None = None
            prov_plain_dict: dict | None = None
            prov_jsonld_dict: dict | None = None
            ropa_entry_dict: dict | None = None
            content_sha256: str | None = None
            bundle_id: str | None = None

            if gen_provenance or gen_ropa:
                raw_bytes = raw_text.encode("utf-8")
                content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                input_record_count = sum(1 for line in raw_text.splitlines() if line.strip())

                provenance_obj = provenance_for_run(
                    run_cfg,
                    input_file=uploaded_file.name,
                    output_file=output_filename,
                    started_at=stats.started_at,
                    ended_at=stats.ended_at,
                    responsible_party=ui.responsible_party,
                    input_record_count=input_record_count,
                    input_sha256=content_sha256,
                )
                bundle_id = provenance_obj.bundle_id
                prov_plain_dict = provenance_obj.to_dict()
                prov_jsonld_dict = provenance_obj.to_jsonld()

                sidecars = {
                    sidecar.kind: sidecar
                    for sidecar in build_sidecars(
                        provenance_obj,
                        ui.compliance_options(),
                        output_name=output_filename,
                        level=level_enum.value,
                    )
                }
                if "prov" in sidecars:
                    prov_json_str = sidecars["prov"].text
                if "ropa" in sidecars:
                    ropa_json_str = sidecars["ropa"].text
                    ropa_entry_dict = sidecars["ropa"].document

            results_list.append({
                "raw_text": raw_text,
                "anonymized_text": anonymized_text,
                "stats": stats,
                "records": corpus_run.records,
                "output_filename": output_filename,
                "level_enum": level_enum,
                "risk_threshold": risk_threshold,
                "dp_min_group": dp_min_group,
                "top_n": top_n,
                "gen_provenance": gen_provenance,
                "gen_ropa": gen_ropa,
                "prov_json_str": prov_json_str,
                "ropa_json_str": ropa_json_str,
                "prov_plain_dict": prov_plain_dict,
                "prov_jsonld_dict": prov_jsonld_dict,
                "ropa_entry_dict": ropa_entry_dict,
                "content_sha256": content_sha256,
                "bundle_id": bundle_id,
                "uploaded_name": uploaded_file.name,
                "demo_note": demo_note,
            })

        progress_bar_placeholder.empty()

    st.session_state["run_results"] = results_list
    st.session_state.pop("review_decisions", None)

if "run_results" in st.session_state:
    for _r in st.session_state["run_results"]:
        if _r.get("demo_note"):
            st.info(_r["demo_note"])
    render_results(st.session_state["run_results"])
elif not uploaded:
    st.info("Upload a `.txt`, `.docx` or `.xlsx` file and press **Run** to get started.")

page_license_footer()
