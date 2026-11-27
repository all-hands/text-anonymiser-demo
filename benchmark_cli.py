#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

console = Console()

DEFAULT_GOLD_PATH = "benchmark/data/detection_gold.jsonl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="text-anonymiser-bench",
        description=(
            "Benchmark LLM models for anonymisation tasks. "
            "For the span-level PII detector benchmark use the `detect` "
            "subcommand (see `text-anonymiser-bench detect --help`)."
        ),
        epilog=(
            "Subcommand: `detect` scores the PII detectors against a gold corpus, "
            "e.g. `text-anonymiser-bench detect --detector regex:academic`."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--config", "-c", metavar="YAML",
        help="YAML config file defining models, tasks, and metrics.",
    )
    parser.add_argument(
        "--corpus", required=True, metavar="PATH",
        help="Plain-text file (one comment per line) to use as benchmark corpus.",
    )
    parser.add_argument(
        "--output", "-o", metavar="PATH",
        help="Save results as JSON to this path.",
    )
    parser.add_argument(
        "--pareto", action="store_true",
        help="Generate a Pareto frontier plot (requires matplotlib).",
    )
    parser.add_argument(
        "--pareto-output", metavar="PATH",
        help="Path for the Pareto plot PNG.",
    )
    parser.add_argument(
        "--privacy-metric", default="embedding_distance",
        help="Metric for the X axis of the Pareto plot.",
    )
    parser.add_argument(
        "--utility-metric", default="semantic_similarity",
        help="Metric for the Y axis of the Pareto plot.",
    )
    parser.add_argument(
        "--no-warmup", action="store_true",
        help="Skip model warmup calls.",
    )

    from anonymizer.compliance import add_compliance_arguments

    add_compliance_arguments(parser)

    from anonymizer.llm.ollama_backend import DEFAULT_OLLAMA_URL

    quick = parser.add_argument_group("Quick model specification (no config needed)")
    quick.add_argument(
        "--ollama", action="append", metavar="MODEL",
        help="Add an Ollama model (repeatable). E.g. --ollama llama3.1 --ollama qwen2.5:32b",
    )
    quick.add_argument(
        "--ollama-url", default=DEFAULT_OLLAMA_URL,
        help="Ollama server URL (applies to all --ollama models).",
    )
    quick.add_argument(
        "--openai", action="append", nargs=2, metavar=("MODEL", "BASE_URL"),
        help=(
            "Add an OpenAI-compatible model (repeatable). "
            "E.g. --openai my-model http://localhost:8000/v1"
        ),
    )
    quick.add_argument(
        "--hf", action="append", metavar="MODEL_ID",
        help="Add a HuggingFace model (repeatable). E.g. --hf google/flan-t5-large",
    )
    from benchmark.config import task_names

    quick.add_argument(
        "--tasks", nargs="+",
        choices=task_names(),
        default=["paraphrase"],
        help="Tasks to run (when not using --config).",
    )

    return parser


def build_detection_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="text-anonymiser-bench detect",
        description=(
            "Span-level detection-quality benchmark: score the PII detectors "
            "(regex / spaCy / GLiNER / Presidio) against a gold corpus."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--gold", metavar="PATH", default=DEFAULT_GOLD_PATH,
        help="Gold-standard JSONL corpus of labelled PII spans.",
    )
    parser.add_argument(
        "--detector", "-d", action="append", metavar="SPEC", dest="detectors",
        help=(
            "Detector spec (repeatable): regex, regex:strict, regex:academic, "
            "spacy:<model>, gliner[:<model>], presidio[:<spacy_model>]. "
            "Combine with '+' to union spans, e.g. 'regex:academic+spacy:en_core_web_lg'. "
            "Defaults to 'regex:academic' if omitted."
        ),
    )
    parser.add_argument(
        "--mode", choices=["exact", "partial", "both"], default="both",
        help="Which matching mode(s) to display (JSON always contains both).",
    )
    parser.add_argument(
        "--iou", type=float, default=0.5, metavar="T",
        help="Character-IoU threshold for partial-overlap matching.",
    )
    parser.add_argument(
        "--lang", choices=["en", "de", "nl", "all"], default="all",
        help="Restrict evaluation to one language subset of the gold corpus.",
    )
    parser.add_argument(
        "--output", "-o", metavar="PATH",
        help="Save the full detection report as JSON to this path.",
    )
    parser.add_argument(
        "--no-detail", action="store_true",
        help="Print only the summary table (skip per-label breakdowns).",
    )
    return parser


def run_detection(argv: list[str]) -> None:
    from benchmark.detection.evaluate import evaluate
    from benchmark.detection.gold import GoldValidationError, load_gold
    from benchmark.detection.report import print_report, save_json

    args = build_detection_parser().parse_args(argv)

    try:
        docs = load_gold(args.gold)
    except GoldValidationError as exc:
        console.print(f"[bold red]Gold corpus error:[/] {exc}")
        sys.exit(1)

    if args.lang != "all":
        docs = [d for d in docs if d.lang == args.lang]
        if not docs:
            console.print(f"[bold red]Error:[/] no gold docs for lang {args.lang!r}.")
            sys.exit(1)

    specs = args.detectors or ["regex:academic"]
    console.print(
        f"Evaluating [bold]{len(specs)}[/] detector config(s) over "
        f"[bold]{len(docs)}[/] gold docs from {args.gold}"
    )

    report = evaluate(docs, specs, iou_threshold=args.iou, gold_path=args.gold)

    detailed = not args.no_detail
    if args.mode == "both":
        print_report(report, detailed=detailed)
    else:
        print_report(report, detailed=False)
        if detailed:
            from benchmark.detection.report import mode_table
            for res in report.results:
                if res.available:
                    console.print()
                    console.print(mode_table(res.spec, args.mode, res.modes[args.mode]))

    if args.output:
        out = save_json(report, args.output)
        console.print(f"[green]Detection results saved to {out}[/]")


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "detect":
        run_detection(argv[1:])
        return

    parser = build_parser()
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.is_file():
        console.print(f"[bold red]Error:[/] corpus file not found: {corpus_path}")
        sys.exit(1)

    corpus = [
        line.strip() for line in corpus_path.read_text(encoding="utf-8").splitlines()
    ]
    console.print(f"Loaded [bold]{len(corpus)}[/] lines from {corpus_path}")

    if args.config:
        from benchmark.config import (
            build_adapters,
            build_metrics,
            build_tasks,
            load_config,
        )

        config = load_config(args.config)
        adapters = build_adapters(config)
        tasks = build_tasks(config)
        metrics = build_metrics(config)
    else:
        adapters = _build_quick_adapters(args)
        tasks = _build_quick_tasks(args)
        metrics = None

    if not adapters:
        console.print(
            "[bold red]Error:[/] no models specified. "
            "Use --config or --ollama / --openai / --hf flags."
        )
        sys.exit(1)

    console.print(
        f"Models: [bold]{', '.join(a.info().name for a in adapters)}[/]"
    )
    console.print(
        f"Tasks:  [bold]{', '.join(t.name() for t in tasks)}[/]"
    )

    from benchmark.suite import BenchmarkSuite

    suite = BenchmarkSuite(
        models=adapters,
        tasks=tasks,
        metrics=metrics,
        corpus=corpus,
        corpus_path=str(corpus_path),
        responsible_party=args.responsible_party,
    )

    run = suite.run(warmup=not args.no_warmup)

    from benchmark.report import plot_pareto_frontier, print_full_report

    print_full_report(run)

    if args.output:
        out_path = run.save_json(args.output)
        console.print(f"\n[green]Results saved to {out_path}[/]")
        _write_benchmark_sidecars(args, run, out_path)
    elif args.provenance or args.ropa:
        console.print(
            "[yellow]Note:[/] --provenance and --ropa require --output to determine "
            "the sidecar file path. No sidecar files written."
        )

    if args.pareto:
        task_names = list(dict.fromkeys(r.task_name for r in run.results))
        for tn in task_names:
            plot_pareto_frontier(
                run,
                task_name=tn,
                privacy_metric=args.privacy_metric,
                utility_metric=args.utility_metric,
                output_path=args.pareto_output,
            )


def _write_benchmark_sidecars(
    args: argparse.Namespace,
    run,
    out_path: Path,
) -> None:
    from anonymizer.compliance import (
        build_sidecars,
        options_from_args,
        write_sidecar_files,
    )

    options = options_from_args(args)
    if not options.requested or run.provenance_record is None:
        return
    sidecars = build_sidecars(
        run.provenance_record, options, output_name=out_path.name, level="benchmark",
    )
    for sidecar, path in write_sidecar_files(sidecars, out_path.parent):
        console.print(f"[dim]{sidecar.label} → {path}[/]")


def _build_quick_adapters(args: argparse.Namespace) -> list:
    adapters = []

    if args.ollama:
        from benchmark.adapters.ollama import OllamaAdapter
        for model in args.ollama:
            adapters.append(OllamaAdapter(model=model, base_url=args.ollama_url))

    if args.openai:
        from benchmark.adapters.openai_compat import OpenAICompatAdapter
        for model, base_url in args.openai:
            adapters.append(OpenAICompatAdapter(model=model, base_url=base_url))

    if args.hf:
        from benchmark.adapters.huggingface import HuggingFaceAdapter
        for model_id in args.hf:
            adapters.append(HuggingFaceAdapter(model_id=model_id))

    return adapters


def _build_quick_tasks(args: argparse.Namespace) -> list:
    from benchmark.config import build_tasks

    return build_tasks({"tasks": list(args.tasks)})


if __name__ == "__main__":
    main()
