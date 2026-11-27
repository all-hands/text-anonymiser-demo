#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from tqdm import tqdm

from anonymizer.cli_parser import build_parser
from anonymizer.compliance import (
    build_sidecars,
    options_from_args,
    provenance_for_run,
    write_sidecar_files,
)
from anonymizer.llm.claude_backend import THIRD_PARTY_API_NOTICE
from anonymizer.pipeline import AnonymizationPipeline, AnonymizationStats
from anonymizer.pseudonym_map import save_pseudonym_map
from anonymizer.replacer import DEFAULT_PLACEHOLDERS
from anonymizer.report import console, print_report
from anonymizer.run_config import RunConfig, build_pipeline
from anonymizer.structured import save_records


def config_from_args(args: argparse.Namespace) -> RunConfig:
    ner_labels = (
        frozenset(e.strip().upper() for e in args.entities.split(","))
        if args.entities else None
    )
    return RunConfig(
        model=None if args.no_ner else args.model,
        auto_language=args.auto_language,
        strict=not args.basic,
        academic=args.academic,
        ner_labels=ner_labels,
        custom_patterns=(
            Path(args.patterns_file).read_text(encoding="utf-8")
            if args.patterns_file else None
        ),
        placeholders={
            label: getattr(args, f"{label.lower()}_placeholder")
            for label in DEFAULT_PLACEHOLDERS
        },
        level=args.level,
        risk_threshold=args.risk_threshold,
        class_size=args.class_size,
        workers=args.workers,
        consistent=args.consistent or args.save_map is not None,
        llm_provider=args.llm_provider,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        claude_model=args.claude_model,
        dp_enabled=args.dp,
        dp_epsilon=args.epsilon,
        dp_delta=args.delta,
        dp_mechanism=args.dp_mechanism,
        dp_min_group=args.min_group_size,
        dp_seed=args.dp_seed,
    )


def notify_llm_destination(cfg: RunConfig) -> None:
    if cfg.uses_third_party_llm:
        print(THIRD_PARTY_API_NOTICE, file=sys.stderr)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _write_sidecars(
    args: argparse.Namespace,
    cfg: RunConfig,
    input_path: Path,
    output_path: Path,
    *,
    started_at: str,
    ended_at: str,
    output_file: str,
    out: Console,
) -> None:
    options = options_from_args(args)
    if not options.requested:
        return

    record = provenance_for_run(
        cfg,
        input_file=str(input_path),
        output_file=output_file,
        started_at=started_at,
        ended_at=ended_at,
        responsible_party=options.responsible_party,
    )
    sidecars = build_sidecars(
        record, options, output_name=output_path.name, level=cfg.level.value,
    )
    for sidecar, path in write_sidecar_files(sidecars, output_path.parent):
        out.print(f"[dim]{sidecar.label} → {path}[/]")


def _resolve_map_password(args: argparse.Namespace, out: Console) -> str | None:
    if args.map_password is None or args.map_password != "":
        return args.map_password

    import getpass
    password = getpass.getpass("Map password: ")
    confirm = getpass.getpass("Confirm map password: ")
    if not password:
        out.print("[bold red]Error:[/] empty map password")
        sys.exit(1)
    if password != confirm:
        out.print("[bold red]Error:[/] map passwords do not match")
        sys.exit(1)
    return password


def _save_pseudonym_map(
    pipeline: AnonymizationPipeline, args: argparse.Namespace, out: Console
) -> None:
    document = pipeline.pseudonym_map_document()
    if document is None or not document["records"]:
        out.print("[yellow]No pseudonyms assigned — map not written.[/yellow]")
        return

    password = _resolve_map_password(args, out)
    save_pseudonym_map(args.save_map, document, password=password)
    count = len(document["records"])
    if password is None:
        out.print(
            f"[bold yellow]WARNING:[/] pseudonym map written in PLAINTEXT to "
            f"{args.save_map} ({count} entries, permissions 0600) — it "
            "contains the ORIGINAL names.  Store it apart from the "
            "anonymised output."
        )
    else:
        out.print(
            f"[dim]Pseudonym map → {args.save_map} ({count} entries, "
            "encrypted: scrypt + HMAC stream, obfuscation-grade)[/]"
        )


def _finish_up(
    args: argparse.Namespace,
    cfg: RunConfig,
    pipeline: AnonymizationPipeline,
    *,
    input_path: Path,
    output_path: Path,
    started_at: str,
    ended_at: str,
    stats: AnonymizationStats | None = None,
    output_file: str | None = None,
) -> None:
    if stats is not None:
        print_report(stats, output_path, cfg.level, args.risk_threshold, show_terms=args.show_terms)
    out = Console(stderr=True) if args.stream else console
    _write_sidecars(
        args, cfg, input_path, output_path,
        started_at=started_at, ended_at=ended_at,
        output_file=output_file or str(output_path), out=out,
    )
    if args.save_map:
        _save_pseudonym_map(pipeline, args, out)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        console.print(f"[bold red]Error:[/] input file not found: {input_path}")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.map_password is not None and not args.save_map:
        parser.error("--map-password requires --save-map")
    cfg = config_from_args(args)
    notify_llm_destination(cfg)

    with tqdm(
        total=1,
        desc=f"Loading pipeline ({cfg.model or 'regex-only'})",
        bar_format="{desc} … {elapsed}",
    ) as pbar:
        try:
            pipeline = build_pipeline(cfg)
        except ImportError as exc:
            console.print(f"[bold red]Error:[/] {exc}")
            sys.exit(1)
        pbar.update(1)

    if args.stream:
        started_at = _now()
        with open(input_path, encoding="utf-8") as fh:
            raw_lines = [line.rstrip("\n") for line in fh]
        for out_line in pipeline.anonymize_stream(raw_lines):
            print(out_line)
        _finish_up(
            args, cfg, pipeline,
            input_path=input_path, output_path=output_path,
            started_at=started_at, ended_at=_now(), output_file="stdout",
        )
        return

    if args.output_format == "json":
        json_path = output_path.with_suffix(".json")
        with open(input_path, encoding="utf-8") as fh:
            text = fh.read()
        records, stats = pipeline.anonymize_structured(
            text,
            include_original=args.include_original,
            top_terms_limit=args.top,
        )
        save_records(
            records,
            json_path,
            metadata={
                "corpus_path": str(input_path),
                "level": cfg.level.value,
                "timestamp": stats.started_at,
            },
        )
        console.print(f"[dim]Structured JSON  → {json_path}[/]")
        _finish_up(
            args, cfg, pipeline,
            input_path=input_path, output_path=json_path, stats=stats,
            started_at=stats.started_at, ended_at=stats.ended_at,
        )
        return

    stats = pipeline.anonymize_file(
        str(input_path),
        str(output_path),
        show_progress=True,
        top_terms_limit=args.top,
    )
    _finish_up(
        args, cfg, pipeline,
        input_path=input_path, output_path=output_path, stats=stats,
        started_at=stats.started_at, ended_at=stats.ended_at,
    )


if __name__ == "__main__":
    main()
