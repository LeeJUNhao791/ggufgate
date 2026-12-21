"""CLI entrypoint implementing ggufgate's strict 0 / 1 / 2 exit contract."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from ggufgate import __version__
from ggufgate.errors import GgufgateError, UnableError
from ggufgate.models import DEFAULT_PROFILE_NAME, TARGET_PROFILES
from ggufgate.reporter import (
    render_report_html,
    render_report_json,
    render_report_markdown,
    write_report_bundle,
)
from ggufgate.safety import (
    DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_HEADER_BYTES,
    check_not_symlink,
    check_safe_parent,
    format_display_path,
    redact_text,
    reject_path_traversal,
)
from ggufgate.scanner import scan_target


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise UnableError("E_INVALID_ARGS", message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _StrictArgumentParser(
        prog="ggufgate",
        description=(
            "Offline pre-load security, integer-overflow, and 16 KB mmap contract gate "
            "for on-device LLM model files (.gguf, .pte, .litertlm)."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print ggufgate version and exit 0.",
    )
    sub = parser.add_subparsers(dest="command")

    scan_p = sub.add_parser(
        "scan",
        help="Scan a .gguf, .pte, or .litertlm model file strictly read-only with bounded header reads.",
    )
    scan_p.add_argument("target", help="Path to .gguf, .pte, or .litertlm file.")
    scan_p.add_argument(
        "--profile",
        dest="profile",
        default=DEFAULT_PROFILE_NAME,
        help=f"Target device profile (default: {DEFAULT_PROFILE_NAME}).",
    )
    scan_p.add_argument(
        "--out",
        dest="out_dir",
        default=None,
        help="Optional brand-new output directory for report.json, report.md, and report.html.",
    )
    scan_p.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "md", "html", "all"),
        default="all",
        help="Stdout report format (default: all -> concise summary; --out always writes all 3 files).",
    )
    scan_p.add_argument(
        "--fail-on",
        dest="fail_on",
        choices=("high", "medium", "low"),
        default="medium",
        help="Minimum severity that triggers exit 1 (default: medium).",
    )
    scan_p.add_argument(
        "--max-header-bytes",
        dest="max_header_bytes",
        type=int,
        default=DEFAULT_MAX_HEADER_BYTES,
        help=f"Bounded header/metadata read cap in bytes (default: {DEFAULT_MAX_HEADER_BYTES}).",
    )
    scan_p.add_argument(
        "--max-entries",
        dest="max_entries",
        type=int,
        default=DEFAULT_MAX_ENTRIES,
        help=f"Max ZIP container members inspected (default: {DEFAULT_MAX_ENTRIES}).",
    )

    prof_p = sub.add_parser(
        "profiles",
        help="List built-in target device RAM budget and mmap alignment profiles.",
    )
    prof_p.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    return parser


def _preflight_out_dir(raw_out: str) -> None:
    """Fail closed before scanning if --out already exists, traverses `..`, or hits a symlink."""
    out_path = reject_path_traversal(raw_out, label="output directory")
    check_not_symlink(out_path, label="output directory")
    check_safe_parent(out_path, label="output directory")
    if os.path.lexists(out_path):
        raise UnableError(
            "E_OUTPUT_EXISTS",
            f"Refusing to write into existing output path: {format_display_path(out_path)}",
        )


def _format_summary_text(report: dict[str, object], written: dict[str, str] | None) -> str:
    stats = report["stats"]
    summary = report["summary"]
    budget = report["budget"]
    status = str(report["status"]).upper()
    assert isinstance(stats, dict) and isinstance(summary, dict) and isinstance(budget, dict)

    lines: list[str] = [
        (
            f"[{status}] ggufgate scan ({report['elapsed_ms']} ms) | target={report['target']} ({report['target_type']}) | "
            f"profile={report['profile']} | blocking={summary['blocking_count']}/{summary['finding_count']} "
            f"(fail-on={report['fail_on']}, exit={report['exit_code']})"
        ),
        (
            f"  Read: {stats.get('header_bytes_read', 0)}/{stats.get('file_size_bytes', 0)} B | "
            + (
                f"gguf_v={stats.get('gguf_version')} align={stats.get('alignment')} B "
                f"data_off={stats.get('tensor_data_offset')} tensors={stats.get('tensor_count')} "
                f"kv={stats.get('metadata_kv_count')}"
                if report["target_type"] == "gguf"
                else f"format={stats.get('format_kind')} members={stats.get('member_count', 0)} "
                f"align_off={stats.get('alignment_offset')}"
            )
        ),
    ]
    if report["target_type"] == "gguf":
        est = budget.get("total_bytes_estimated")
        bgt = budget.get("foreground_budget_bytes")
        if isinstance(est, int) and isinstance(bgt, int):
            lines.append(
                f"  Static RAM estimate (NOT measured RSS): {est / (1024 * 1024):.1f} / {bgt / (1024 * 1024):.1f} MiB"
            )

    findings = report["findings"]
    assert isinstance(findings, list)
    for item in findings:
        lines.append(
            f"  - {item['rule_id']} [{item['severity'].upper()}] (conf={item['confidence']}) "
            f"{item['target_symbol']} @ {item['location']}: {item['message']}"
        )
    if written:
        names = ", ".join(Path(p).name for p in written.values())
        lines.append(f"  Reports written (create-only): {names}")
    return redact_text("\n".join(lines) + "\n", scrub_secret_tokens=True)


def _format_profiles(output_format: str) -> str:
    if output_format == "json":
        payload = {name: p.to_dict() for name, p in TARGET_PROFILES.items()}
        return json.dumps(payload, indent=2) + "\n"
    lines = ["Built-in target profiles (static foreground budgets, NOT measured RSS):", ""]
    for name, p in TARGET_PROFILES.items():
        marker = " (default)" if name == DEFAULT_PROFILE_NAME else ""
        lines.append(
            f"  - {name}{marker}: budget={p.foreground_budget_bytes // (1024 * 1024)} MiB, "
            f"overhead={p.runtime_overhead_bytes // (1024 * 1024)} MiB, "
            f"mmap_page={p.mmap_page_bytes} B, require_16k={p.require_16k_mmap}"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.version:
            sys.stdout.write(f"ggufgate {__version__}\n")
            return 0
        if args.command == "profiles":
            sys.stdout.write(_format_profiles(args.output_format))
            return 0
        if args.command != "scan":
            raise UnableError("E_INVALID_ARGS", "Expected subcommand `scan`, `profiles`, or `--version`.")

        if args.out_dir is not None:
            _preflight_out_dir(args.out_dir)

        report = scan_target(
            args.target,
            profile_name=args.profile,
            fail_on=args.fail_on,
            max_header_bytes=args.max_header_bytes,
            max_entries=args.max_entries,
        )

        written: dict[str, str] | None = None
        if args.out_dir is not None:
            written = write_report_bundle(report, args.out_dir)
            report["reports_written"] = written

        fmt = args.output_format
        if fmt == "json":
            sys.stdout.write(render_report_json(report))
        elif fmt == "md":
            sys.stdout.write(render_report_markdown(report))
        elif fmt == "html":
            sys.stdout.write(render_report_html(report))
        else:
            sys.stdout.write(_format_summary_text(report, written))
        return int(report["exit_code"])
    except GgufgateError as exc:
        safe_msg = redact_text(exc.message, scrub_secret_tokens=True)
        sys.stderr.write(f"{exc.code}: {safe_msg}\n")
        return exc.exit_code
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return code


if __name__ == "__main__":
    raise SystemExit(main())
