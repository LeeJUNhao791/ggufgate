"""Top-level offline scanner orchestrating bounded parsing, rules, and report dicts."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from ggufgate import __version__
from ggufgate.errors import UnableError
from ggufgate.models import (
    DEFAULT_PROFILE_NAME,
    Finding,
    SEVERITY_RANK,
    TARGET_PROFILES,
)
from ggufgate.parsers.containers import parse_litertlm_file, parse_pte_file
from ggufgate.parsers.gguf import parse_gguf_file
from ggufgate.rules import evaluate_container_rules, evaluate_gguf_rules
from ggufgate.safety import (
    DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_HEADER_BYTES,
    fingerprint_file_header,
    format_display_path,
    redact_data,
    validate_regular_input_file,
)


def _detect_format(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".gguf":
        return "gguf"
    if ext == ".pte":
        return "pte"
    if ext == ".litertlm":
        return "litertlm"
    raise UnableError(
        "E_UNSUPPORTED_FORMAT",
        f"Unsupported model extension `{ext or '(none)'}` for `{format_display_path(path)}`. "
        "Supported formats: .gguf, .pte, .litertlm.",
    )


def _summarize_findings(findings: list[Finding]) -> dict[str, Any]:
    counts_by_rule: dict[str, int] = {}
    counts_by_severity: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    blocking_count = 0
    for f in findings:
        counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1
        counts_by_severity[f.severity] = counts_by_severity.get(f.severity, 0) + 1
        if f.blocking:
            blocking_count += 1
    return {
        "finding_count": len(findings),
        "blocking_count": blocking_count,
        "counts_by_rule": dict(sorted(counts_by_rule.items())),
        "counts_by_severity": counts_by_severity,
    }


def scan_target(
    raw_target: str | Path,
    *,
    profile_name: str = DEFAULT_PROFILE_NAME,
    fail_on: str = "medium",
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> dict[str, Any]:
    """Scan a .gguf, .pte, or .litertlm file strictly read-only with bounded header reads."""
    t0 = time.perf_counter()

    if fail_on not in SEVERITY_RANK:
        raise UnableError(
            "E_INVALID_ARGS",
            f"Invalid --fail-on value `{fail_on}`; expected one of: high, medium, low.",
        )
    profile = TARGET_PROFILES.get(profile_name)
    if profile is None:
        valid = ", ".join(sorted(TARGET_PROFILES))
        raise UnableError(
            "E_INVALID_PROFILE",
            f"Unknown profile `{profile_name}`. Available profiles: {valid}.",
        )
    if max_header_bytes <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-header-bytes must be positive, got {max_header_bytes}.")
    if max_entries <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-entries must be positive, got {max_entries}.")

    target_path, file_size = validate_regular_input_file(raw_target, label="model file")
    target_type = _detect_format(target_path)
    fingerprint = fingerprint_file_header(target_path)

    if target_type == "gguf":
        parsed = parse_gguf_file(target_path, file_size, max_header_bytes=max_header_bytes)
        findings, budget_info = evaluate_gguf_rules(parsed, profile, fail_on=fail_on)
        stats: dict[str, Any] = {
            "file_size_bytes": parsed.file_size_bytes,
            "header_bytes_read": parsed.header_bytes_read,
            "gguf_version": parsed.version,
            "tensor_count": parsed.tensor_count,
            "metadata_kv_count": parsed.metadata_kv_count,
            "alignment": parsed.alignment,
            "alignment_explicit": parsed.alignment_explicit,
            "tensor_data_offset": parsed.tensor_data_offset,
            "chat_templates_found": len(parsed.chat_templates),
            "architecture": parsed.metadata.get("general.architecture"),
        }
        scope_status = "gguf_header_audited"
        scope_note = (
            "Bounded read of GGUF header, KV metadata, and tensor table only (weights never loaded into RAM). "
            "RAM/KV budget numbers are static estimates, not measured device RSS."
        )
    elif target_type == "pte":
        parsed_c = parse_pte_file(target_path, file_size, profile, max_header_bytes=max_header_bytes)
        findings, budget_info = evaluate_container_rules(parsed_c, profile, fail_on=fail_on)
        stats = {
            "file_size_bytes": parsed_c.file_size_bytes,
            "header_bytes_read": parsed_c.header_bytes_read,
            "format_kind": parsed_c.format_kind,
            "alignment_offset": parsed_c.alignment_offset,
            "chat_templates_found": len(parsed_c.chat_templates),
        }
        scope_status = "pte_header_sanity"
        scope_note = (
            "Basic fail-closed ExecuTorch .pte FlatBuffer/extended-header sanity check only "
            "(does not deserialize full execution graphs)."
        )
    else:
        parsed_c = parse_litertlm_file(
            target_path,
            file_size,
            profile,
            max_header_bytes=max_header_bytes,
            max_entries=max_entries,
        )
        findings, budget_info = evaluate_container_rules(parsed_c, profile, fail_on=fail_on)
        stats = {
            "file_size_bytes": parsed_c.file_size_bytes,
            "header_bytes_read": parsed_c.header_bytes_read,
            "format_kind": parsed_c.format_kind,
            "member_count": parsed_c.member_count,
            "alignment_offset": parsed_c.alignment_offset,
            "chat_templates_found": len(parsed_c.chat_templates),
        }
        scope_status = "litertlm_container_sanity"
        scope_note = (
            "Fail-closed LiteRT-LM container safety check plus bounded tokenizer/chat_template JSON audit "
            "(weights never loaded into RAM)."
        )

    findings.sort(key=lambda f: (-SEVERITY_RANK[f.severity], f.rule_id, f.location, f.target_symbol))
    summary = _summarize_findings(findings)
    blocking = summary["blocking_count"] > 0
    exit_code = 1 if blocking else 0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report: dict[str, Any] = {
        "ggufgate_version": __version__,
        "target": format_display_path(target_path),
        "target_type": target_type,
        "profile": profile.name,
        "profile_spec": profile.to_dict(),
        "scope_status": scope_status,
        "scope_note": scope_note,
        "status": "fail" if blocking else "pass",
        "exit_code": exit_code,
        "fail_on": fail_on,
        "elapsed_ms": elapsed_ms,
        "stats": stats,
        "budget": budget_info,
        "summary": summary,
        "findings": [f.to_dict() for f in findings],
        "input_fingerprints": [fingerprint],
    }
    return redact_data(report, scrub_secret_tokens=True)
