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
from ggufgate.mobile_fit import analyze_mobile_fit
from ggufgate.models import (
    DEFAULT_MOBILE_PROFILE_NAME,
    DEFAULT_PROFILE_NAME,
    MOBILE_FIT_PROFILES,
    TARGET_PROFILES,
)
from ggufgate.reporter import (
    render_mobile_fit_text,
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

    mf_p = sub.add_parser(
        "mobile-fit",
        help="Evaluate Android LPDDR LMK memory waterline, decode bandwidth ceiling, and NPU fallback risks.",
    )
    mf_p.add_argument("target", help="Path to .gguf, .pte, or .litertlm file.")
    mf_p.add_argument(
        "--device-profile",
        dest="device_profile",
        choices=("android-6gb-lpddr4x", "android-8gb-lpddr5", "android-12gb-lpddr5x", "custom"),
        default=DEFAULT_MOBILE_PROFILE_NAME,
        help=f"Target Android device profile (default: {DEFAULT_MOBILE_PROFILE_NAME}).",
    )
    mf_p.add_argument(
        "--ctx-len",
        dest="ctx_len",
        type=int,
        default=2048,
        help="Target context window length for KV-cache and decode ceiling analysis (default: 2048).",
    )
    mf_p.add_argument(
        "--kv-quant",
        dest="kv_quant",
        choices=("fp16", "q8_0", "q4_0"),
        default="fp16",
        help="KV-cache quantization format (default: fp16).",
    )
    mf_p.add_argument(
        "--min-tps",
        dest="min_tps",
        type=float,
        default=5.0,
        help="Minimum acceptable theoretical LPDDR decode ceiling in tok/s (default: 5.0).",
    )
    mf_p.add_argument(
        "--ram-gb",
        dest="ram_gb",
        type=float,
        default=None,
        help="Device total RAM in GB (required for `--device-profile custom`; optional override otherwise).",
    )
    mf_p.add_argument(
        "--bandwidth-gbps",
        dest="bandwidth_gbps",
        type=float,
        default=None,
        help="Peak LPDDR memory bandwidth in GB/s (required for `--device-profile custom`; optional override otherwise).",
    )
    mf_p.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json", "markdown", "md", "html"),
        metavar="{text,json,markdown,html}",
        default="text",
        help="Stdout report format (default: text; --out always writes report.json, report.md, report.html).",
    )
    mf_p.add_argument(
        "--out",
        dest="out_dir",
        default=None,
        help="Optional brand-new output directory for create-only report.json, report.md, and report.html.",
    )
    mf_p.add_argument(
        "--fail-on",
        dest="fail_on",
        choices=("high", "medium", "low"),
        default="medium",
        help="Minimum severity that triggers exit 1 (default: medium).",
    )
    mf_p.add_argument(
        "--max-header-bytes",
        dest="max_header_bytes",
        type=int,
        default=DEFAULT_MAX_HEADER_BYTES,
        help=f"Bounded header/metadata read cap in bytes (default: {DEFAULT_MAX_HEADER_BYTES}).",
    )
    mf_p.add_argument(
        "--max-entries",
        dest="max_entries",
        type=int,
        default=DEFAULT_MAX_ENTRIES,
        help=f"Max ZIP container members inspected (default: {DEFAULT_MAX_ENTRIES}).",
    )

    prof_p = sub.add_parser(
        "profiles",
        help="List built-in target device RAM budget, mmap alignment, and mobile-fit LPDDR profiles.",
    )
    prof_p.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    prof_p.add_argument(
        "--kind",
        dest="profile_kind",
        choices=("scan", "mobile-fit", "all"),
        default="scan",
        help="Which profile table to emit for JSON output (default: scan; text always displays both).",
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


def _format_profiles(output_format: str, profile_kind: str = "scan") -> str:
    if output_format == "json":
        if profile_kind == "mobile-fit":
            payload = {name: p.to_dict() for name, p in MOBILE_FIT_PROFILES.items()}
        elif profile_kind == "all":
            payload = {
                "scan": {name: p.to_dict() for name, p in TARGET_PROFILES.items()},
                "mobile-fit": {name: p.to_dict() for name, p in MOBILE_FIT_PROFILES.items()},
            }
        else:
            payload = {name: p.to_dict() for name, p in TARGET_PROFILES.items()}
        return json.dumps(payload, indent=2) + "\n"
    lines = ["Built-in `scan` target profiles (static foreground budgets, NOT measured RSS):", ""]
    for name, p in TARGET_PROFILES.items():
        marker = " (default)" if name == DEFAULT_PROFILE_NAME else ""
        lines.append(
            f"  - {name}{marker}: budget={p.foreground_budget_bytes // (1024 * 1024)} MiB, "
            f"overhead={p.runtime_overhead_bytes // (1024 * 1024)} MiB, "
            f"mmap_page={p.mmap_page_bytes} B, require_16k={p.require_16k_mmap}"
        )
    lines.extend(
        [
            "",
            "Built-in `mobile-fit` Android LPDDR profiles (static LMK waterlines & theoretical BW ceilings):",
            "",
        ]
    )
    for name, mp in MOBILE_FIT_PROFILES.items():
        marker = " (default)" if name == DEFAULT_MOBILE_PROFILE_NAME else ""
        lines.append(
            f"  - {name}{marker}: ram={mp.total_ram_gb:.1f} GB, os_baseline={mp.os_baseline_gb:.2f} GB, "
            f"safe_lmk={mp.safe_lmk_budget_gb:.2f} GiB, peak_bw={mp.peak_bandwidth_gbps:.1f} GB/s "
            f"(eff={mp.effective_bandwidth_gbps:.1f} GB/s @ {int(round(mp.sustained_bw_factor * 100))}%)"
        )
    lines.append("  - custom: specify --ram-gb <N> --bandwidth-gbps <N>")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.version:
            sys.stdout.write(f"ggufgate {__version__}\n")
            return 0
        if args.command == "profiles":
            sys.stdout.write(_format_profiles(args.output_format, getattr(args, "profile_kind", "scan")))
            return 0
        if args.command == "mobile-fit":
            if args.out_dir is not None:
                _preflight_out_dir(args.out_dir)

            report = analyze_mobile_fit(
                args.target,
                device_profile=args.device_profile,
                ctx_len=args.ctx_len,
                kv_quant=args.kv_quant,
                min_tps=args.min_tps,
                ram_gb=args.ram_gb,
                bandwidth_gbps=args.bandwidth_gbps,
                fail_on=args.fail_on,
                max_header_bytes=args.max_header_bytes,
                max_entries=args.max_entries,
            )

            written_mf: dict[str, str] | None = None
            if args.out_dir is not None:
                written_mf = write_report_bundle(report, args.out_dir)
                report["reports_written"] = written_mf

            fmt = args.output_format
            if fmt == "json":
                sys.stdout.write(render_report_json(report))
            elif fmt in ("markdown", "md"):
                sys.stdout.write(render_report_markdown(report))
            elif fmt == "html":
                sys.stdout.write(render_report_html(report))
            else:
                sys.stdout.write(render_mobile_fit_text(report, written_mf))
            return int(report["exit_code"])
        if args.command != "scan":
            raise UnableError("E_INVALID_ARGS", "Expected subcommand `scan`, `mobile-fit`, `profiles`, or `--version`.")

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
