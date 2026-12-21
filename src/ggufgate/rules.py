"""Deterministic GG1xx, GG2xx, and GG3xx security, overflow, mmap, and budget rules."""

from __future__ import annotations

from typing import Any

from ggufgate.models import (
    ANDROID_16K_PAGE_BYTES,
    ContainerParseResult,
    Finding,
    GGML_QUANT_TYPES,
    GgufParseResult,
    SEVERITY_RANK,
    TargetProfile,
    UINT64_MAX,
)
from ggufgate.parsers.chat_template import audit_chat_template, audit_metadata_text_directives


def _is_blocking(severity: str, fail_on: str) -> bool:
    return SEVERITY_RANK[severity] >= SEVERITY_RANK[fail_on]


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _mib_str(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


def evaluate_gguf_rules(
    parsed: GgufParseResult,
    profile: TargetProfile,
    *,
    fail_on: str,
) -> tuple[list[Finding], dict[str, Any]]:
    """Evaluate GG1xx, GG2xx, and GG3xx rules over a bounded GgufParseResult."""
    findings: list[Finding] = []

    # 1. GG101/GG102 structural & overflow issues discovered during bounded parse
    for rule_id, rule_name, location, detail in parsed.structural_issues:
        sev = "high"
        remediation = (
            "Rebuild or re-export the GGUF file with a trusted converter; never load headers "
            "with invalid magic/version, integer overflows, or truncated structures."
            if rule_id in {"GG101", "GG102"}
            else "Inspect the artifact header and fix the reported issue."
        )
        findings.append(
            Finding(
                rule_id=rule_id,
                rule_name=rule_name,
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location=location,
                target_symbol=rule_name,
                message=detail,
                snippet=f"file_size={parsed.file_size_bytes} B, header_read={parsed.header_bytes_read} B",
                detail=detail,
                remediation=remediation,
            )
        )

    # 2. GG103 duplicate metadata keys and tensor names
    for dup_key in parsed.duplicate_metadata_keys:
        sev = "high"
        findings.append(
            Finding(
                rule_id="GG103",
                rule_name="duplicate_metadata_key",
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location=f"metadata[{dup_key}]",
                target_symbol=dup_key,
                message=f"Duplicate GGUF metadata key `{dup_key}` creates parser-confusion/shadowing risk.",
                snippet=f"key={dup_key!r}",
                detail="Different GGUF loaders disagree on first-wins vs last-wins when keys repeat.",
                remediation="Deduplicate metadata keys so every key appears exactly once.",
            )
        )
    for dup_tensor in parsed.duplicate_tensor_names:
        sev = "high"
        findings.append(
            Finding(
                rule_id="GG103",
                rule_name="duplicate_tensor_name",
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location=f"tensor[{dup_tensor}]",
                target_symbol=dup_tensor,
                message=f"Duplicate GGUF tensor name `{dup_tensor}` creates weight-shadowing risk.",
                snippet=f"tensor={dup_tensor!r}",
                detail="Repeated tensor names can hijack weight lookups or corrupt tensor maps in C++ loaders.",
                remediation="Re-export the model with unique tensor names.",
            )
        )

    # Only run alignment/tensor-range/budget checks if header magic & version passed.
    header_ok = (parsed.magic == b"GGUF") and (parsed.version in (2, 3)) and (parsed.header_end_offset > 0)
    if header_ok and not any(r[1] in {"truncated_header", "metadata_kv_count_overflow", "tensor_count_overflow", "metadata_kv_count_past_eof", "tensor_count_past_eof", "string_length_overflow", "string_length_past_eof", "array_count_overflow", "array_length_past_eof", "array_count_past_eof", "invalid_value_type", "tensor_dims_overflow", "header_size_cap"} for r in parsed.structural_issues):
        # 3. GG104 general.alignment & Android 16 KB mmap base offset check
        if parsed.alignment <= 0 or not _is_power_of_two(parsed.alignment):
            sev = "high"
            findings.append(
                Finding(
                    rule_id="GG104",
                    rule_name="invalid_alignment",
                    severity=sev,
                    confidence="high",
                    blocking=_is_blocking(sev, fail_on),
                    location="metadata[general.alignment]",
                    target_symbol="general.alignment",
                    message=f"Invalid `general.alignment`={parsed.alignment}; must be a positive power of two.",
                    snippet=f"general.alignment={parsed.alignment}",
                    detail="GGUF spec requires a non-zero power-of-two alignment for tensor data mmap base offset.",
                    remediation="Set `general.alignment` to `16384` (for Android 16 KB mmap) or a valid power of two.",
                )
            )
        elif parsed.tensor_data_offset is not None:
            if parsed.tensor_data_offset > parsed.file_size_bytes:
                sev = "high"
                findings.append(
                    Finding(
                        rule_id="GG104",
                        rule_name="tensor_data_offset_past_eof",
                        severity=sev,
                        confidence="high",
                        blocking=_is_blocking(sev, fail_on),
                        location="tensor_data_offset",
                        target_symbol="tensor_data_offset",
                        message=(
                            f"Computed `tensor_data_offset` ({parsed.tensor_data_offset} B) extends past EOF "
                            f"({parsed.file_size_bytes} B)."
                        ),
                        snippet=f"header_end={parsed.header_end_offset}, align={parsed.alignment}, data_offset={parsed.tensor_data_offset}",
                        detail="Aligned padding after header exceeds total file size; mmap/read will truncate or fault.",
                        remediation="Pad the tensor data start cleanly to the declared alignment boundary.",
                    )
                )
            else:
                misaligned_align = parsed.alignment < ANDROID_16K_PAGE_BYTES or (parsed.alignment % ANDROID_16K_PAGE_BYTES != 0)
                misaligned_base = parsed.tensor_data_offset % ANDROID_16K_PAGE_BYTES != 0
                if misaligned_align or misaligned_base:
                    sev = "high" if profile.require_16k_mmap else "low"
                    src_note = (
                        f"explicit `general.alignment={parsed.alignment}`"
                        if parsed.alignment_explicit
                        else "implicit GGUF default `general.alignment=32` (key omitted)"
                    )
                    findings.append(
                        Finding(
                            rule_id="GG104",
                            rule_name="mmap_16k_misaligned",
                            severity=sev,
                            confidence="high",
                            blocking=_is_blocking(sev, fail_on),
                            location="metadata[general.alignment]",
                            target_symbol="general.alignment",
                            message=(
                                f"GGUF tensor data region is misaligned for Android 16 KB (16384 B) `mmap`: "
                                f"{src_note}, computed `tensor_data_offset={parsed.tensor_data_offset}` B."
                            ),
                            snippet=f"alignment={parsed.alignment}, tensor_data_offset={parsed.tensor_data_offset}, page_mod={parsed.tensor_data_offset % ANDROID_16K_PAGE_BYTES}",
                            detail=(
                                f"Profile `{profile.name}` requires 16 KB page alignment (`require_16k_mmap={profile.require_16k_mmap}`). "
                                "Direct `mmap()` of the tensor data base offset fails with EINVAL or extra bounce-buffer copies."
                            ),
                            remediation=(
                                "Re-pack the GGUF file with `general.alignment = 16384` (uint32) and zero-pad "
                                "the header region so `tensor_data_offset % 16384 == 0`."
                            ),
                        )
                    )

        # 4. GG102 tensor data offset overflow, past-EOF, and byte-range overlap
        if parsed.tensor_data_offset is not None and parsed.tensors:
            base = parsed.tensor_data_offset
            ranges: list[tuple[int, int, str]] = []
            for t in parsed.tensors:
                if t.offset < 0 or t.offset > UINT64_MAX:
                    findings.append(
                        Finding(
                            rule_id="GG102",
                            rule_name="tensor_offset_overflow",
                            severity="high",
                            confidence="high",
                            blocking=_is_blocking("high", fail_on),
                            location=f"tensor[{t.name}]",
                            target_symbol=t.name,
                            message=f"Tensor `{t.name}` has invalid/overflow offset {t.offset}.",
                            snippet=f"offset={t.offset}",
                            detail="Negative or uint64-overflow offset risks C++ JNI pointer arithmetic wraparound.",
                            remediation="Re-export tensor offsets as non-negative monotonically increasing byte offsets.",
                        )
                    )
                    continue
                if t.expected_bytes is None:
                    continue
                abs_start = base + t.offset
                abs_end = abs_start + t.expected_bytes
                if abs_start > parsed.file_size_bytes or abs_end > parsed.file_size_bytes:
                    findings.append(
                        Finding(
                            rule_id="GG102",
                            rule_name="tensor_offset_eof_overflow",
                            severity="high",
                            confidence="high",
                            blocking=_is_blocking("high", fail_on),
                            location=f"tensor[{t.name}]",
                            target_symbol=t.name,
                            message=(
                                f"Tensor `{t.name}` byte range [{abs_start}, {abs_end}) extends past EOF "
                                f"({parsed.file_size_bytes} B)."
                            ),
                            snippet=f"base={base}, offset={t.offset}, size={t.expected_bytes}, eof={parsed.file_size_bytes}",
                            detail="Mapping or reading past EOF triggers C++ JNI `SIGSEGV`/`SIGBUS` or heap corruption.",
                            remediation="Verify tensor dimensions, quantization type, and file completeness before shipping.",
                        )
                    )
                if t.expected_bytes > 0:
                    ranges.append((abs_start, abs_end, t.name))

            ranges.sort(key=lambda item: (item[0], item[1], item[2]))
            prev_start, prev_end, prev_name = -1, -1, ""
            for start, end, name in ranges:
                if prev_end > start:
                    findings.append(
                        Finding(
                            rule_id="GG102",
                            rule_name="tensor_range_overlap",
                            severity="high",
                            confidence="high",
                            blocking=_is_blocking("high", fail_on),
                            location=f"tensor[{name}]",
                            target_symbol=name,
                            message=(
                                f"Tensor `{name}` [{start}, {end}) overlaps tensor `{prev_name}` "
                                f"[{prev_start}, {prev_end})."
                            ),
                            snippet=f"{prev_name}=[{prev_start},{prev_end}) vs {name}=[{start},{end})",
                            detail="Overlapping tensor extents enable weight-aliasing tampering and out-of-bounds reads.",
                            remediation="Re-pack tensors with strictly non-overlapping, alignment-padded offsets.",
                        )
                    )
                if end > prev_end:
                    prev_start, prev_end, prev_name = start, end, name

    # 5. GG2xx chat template & metadata description audit
    for key, tpl in parsed.chat_templates:
        findings.extend(audit_chat_template(key, tpl, fail_on=fail_on))
    for key, val in parsed.metadata.items():
        if key.endswith(".description") and isinstance(val, str):
            findings.extend(audit_metadata_text_directives(key, val, fail_on=fail_on))

    # 6. GG301 quantization type validation (unknown/deprecated enum IDs & mobile-heavy types)
    quant_histogram: dict[str, int] = {}
    unknown_types_seen: set[int] = set()
    mobile_heavy_types_seen: dict[str, int] = {}
    total_weight_bytes = 0
    unaligned_block_tensors: list[str] = []

    for t in parsed.tensors:
        spec = GGML_QUANT_TYPES.get(t.quant_type)
        if spec is None:
            quant_histogram[f"UNKNOWN({t.quant_type})"] = quant_histogram.get(f"UNKNOWN({t.quant_type})", 0) + 1
            if t.quant_type not in unknown_types_seen:
                unknown_types_seen.add(t.quant_type)
                findings.append(
                    Finding(
                        rule_id="GG301",
                        rule_name="unknown_quant_type",
                        severity="high",
                        confidence="high",
                        blocking=_is_blocking("high", fail_on),
                        location=f"tensor[{t.name}]",
                        target_symbol=f"ggml_type={t.quant_type}",
                        message=f"Tensor `{t.name}` uses unknown or deprecated GGML quant type ID `{t.quant_type}`.",
                        snippet=f"tensor={t.name}, quant_type={t.quant_type}, dims={t.dimensions}",
                        detail="Unsupported or removed GGML enum IDs can crash or miscompute tensor sizes on edge runtimes.",
                        remediation="Re-quantize to a supported edge format such as `Q4_0`, `Q4_K`, `IQ4_XS`, or `Q8_0`.",
                    )
                )
        else:
            quant_histogram[spec.name] = quant_histogram.get(spec.name, 0) + 1
            if t.expected_bytes is not None:
                total_weight_bytes += t.expected_bytes
            if spec.block_size > 1 and t.n_elements is not None and (t.n_elements % spec.block_size != 0):
                unaligned_block_tensors.append(f"{t.name} ({spec.name}, n={t.n_elements}, block={spec.block_size})")
            if profile.is_mobile and spec.mobile_heavy and t.expected_bytes is not None and t.expected_bytes > 0:
                mobile_heavy_types_seen[spec.name] = mobile_heavy_types_seen.get(spec.name, 0) + t.expected_bytes

    if mobile_heavy_types_seen:
        # Only flag if heavy tensors exceed 1 MiB or constitute the only weights (small synthetic test fixtures).
        heavy_bytes = sum(mobile_heavy_types_seen.values())
        if heavy_bytes >= 1024 * 1024 or (total_weight_bytes > 0 and heavy_bytes == total_weight_bytes):
            names = ", ".join(f"{k} ({_mib_str(v)})" for k, v in sorted(mobile_heavy_types_seen.items()))
            sev = "medium"
            findings.append(
                Finding(
                    rule_id="GG301",
                    rule_name="mobile_heavy_quant_type",
                    severity=sev,
                    confidence="heuristic",
                    blocking=_is_blocking(sev, fail_on),
                    location="tensors",
                    target_symbol=",".join(sorted(mobile_heavy_types_seen)),
                    message=(
                        f"Model uses unquantized/heavy tensor type(s) ({names}) under mobile profile `{profile.name}`."
                    ),
                    snippet=f"heavy_bytes={heavy_bytes}, total_weight_bytes={total_weight_bytes}",
                    detail="Full-precision F32/F64/I64 tensors inflate RAM footprint and memory bandwidth on mobile devices.",
                    remediation="Quantize large weight tensors to `Q4_0`, `Q4_K`, or `IQ4_XS` (keep small norm/bias tensors minimal).",
                )
            )

    if unaligned_block_tensors:
        sample = ", ".join(unaligned_block_tensors[:3])
        findings.append(
            Finding(
                rule_id="GG301",
                rule_name="quant_block_misaligned",
                severity="high",
                confidence="high",
                blocking=_is_blocking("high", fail_on),
                location="tensors",
                target_symbol="block_size",
                message=f"{len(unaligned_block_tensors)} quantized tensor(s) have element counts not divisible by block size.",
                snippet=sample,
                detail="Quantized GGML blocks require element counts aligned to the block size (32 or 256).",
                remediation="Re-quantize with valid block-aligned tensor shapes.",
            )
        )

    # 7. GG302 static weights + FP16 KV-cache RAM budget estimate (never claimed as measured RSS)
    arch = parsed.metadata.get("general.architecture")
    arch_str = arch if isinstance(arch, str) and arch else "llama"

    def _get_pos_int(suffix: str) -> int | None:
        val = parsed.metadata.get(f"{arch_str}.{suffix}")
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
        return None

    n_ctx = _get_pos_int("context_length")
    n_embd = _get_pos_int("embedding_length")
    n_layer = _get_pos_int("block_count")
    n_head = _get_pos_int("attention.head_count")
    n_head_kv = _get_pos_int("attention.head_count_kv") or n_head
    key_len = _get_pos_int("attention.key_length")

    kv_cache_bytes: int | None = None
    kv_assumption = "incomplete metadata (KV cache not estimated)"
    if n_ctx and n_layer and n_head_kv and (key_len or (n_embd and n_head)):
        head_dim = key_len if key_len else (n_embd // n_head)  # type: ignore[operator]
        if head_dim > 0:
            # Static FP16 KV-cache formula: 2 (K+V) * layers * ctx * kv_heads * head_dim * 2 bytes (FP16)
            kv_cache_bytes = 2 * n_layer * n_ctx * n_head_kv * head_dim * 2
            kv_assumption = (
                f"static FP16 KV estimate (arch={arch_str}, ctx={n_ctx}, layers={n_layer}, "
                f"kv_heads={n_head_kv}, head_dim={head_dim}); NOT measured device RSS"
            )

    declared_data_bytes = max(
        0,
        parsed.file_size_bytes - (parsed.tensor_data_offset if parsed.tensor_data_offset is not None else 0),
    )
    est_weight_bytes = max(total_weight_bytes, declared_data_bytes)
    est_total_bytes = est_weight_bytes + (kv_cache_bytes or 0) + profile.runtime_overhead_bytes
    budget_bytes = profile.foreground_budget_bytes

    ram_estimate: dict[str, Any] = {
        "estimate_kind": "static_estimate_not_measured_rss",
        "profile": profile.name,
        "weights_bytes_estimated": est_weight_bytes,
        "kv_cache_bytes_estimated": kv_cache_bytes,
        "runtime_overhead_bytes_assumed": profile.runtime_overhead_bytes,
        "total_bytes_estimated": est_total_bytes,
        "foreground_budget_bytes": budget_bytes,
        "utilization_ratio": round(est_total_bytes / budget_bytes, 4) if budget_bytes > 0 else None,
        "kv_assumption": kv_assumption,
        "quant_histogram": quant_histogram,
    }

    if est_total_bytes > budget_bytes and (est_weight_bytes > 0 or kv_cache_bytes is not None):
        sev = "high"
        findings.append(
            Finding(
                rule_id="GG302",
                rule_name="ram_budget_exceeded",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=f"profile[{profile.name}]",
                target_symbol=profile.name,
                message=(
                    f"Static RAM estimate ({_mib_str(est_total_bytes)}) exceeds `{profile.name}` foreground "
                    f"budget ({_mib_str(budget_bytes)})."
                ),
                snippet=(
                    f"weights={_mib_str(est_weight_bytes)}, kv_fp16={_mib_str(kv_cache_bytes)}, "
                    f"overhead={_mib_str(profile.runtime_overhead_bytes)}"
                ),
                detail=f"{kv_assumption}. On-device OOM/LMK risk under foreground memory pressure.",
                remediation=(
                    "Lower context length, enable quantized KV cache (Q8_0/Q4_0), switch to a smaller quant "
                    "(e.g. `Q4_K`/`IQ4_XS`), or select a higher-RAM device profile."
                ),
            )
        )
    elif est_total_bytes > int(budget_bytes * 0.85) and (est_weight_bytes > 0 or kv_cache_bytes is not None):
        sev = "medium"
        findings.append(
            Finding(
                rule_id="GG302",
                rule_name="ram_budget_tight",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=f"profile[{profile.name}]",
                target_symbol=profile.name,
                message=(
                    f"Static RAM estimate ({_mib_str(est_total_bytes)}) uses "
                    f"{est_total_bytes * 100.0 / budget_bytes:.1f}% of `{profile.name}` foreground budget "
                    f"({_mib_str(budget_bytes)})."
                ),
                snippet=(
                    f"weights={_mib_str(est_weight_bytes)}, kv_fp16={_mib_str(kv_cache_bytes)}, "
                    f"overhead={_mib_str(profile.runtime_overhead_bytes)}"
                ),
                detail=f"{kv_assumption}. Tight headroom risks LMK kills when app UI allocates memory.",
                remediation="Verify actual peak RSS on device or reduce context length / quant footprint.",
            )
        )

    return findings, ram_estimate


def evaluate_container_rules(
    parsed: ContainerParseResult,
    profile: TargetProfile,
    *,
    fail_on: str,
) -> tuple[list[Finding], dict[str, Any]]:
    """Evaluate GG303 container sanity rules and GG2xx embedded chat_template audits."""
    findings: list[Finding] = []
    for rule_id, rule_name, sev, location, msg in parsed.issues:
        findings.append(
            Finding(
                rule_id=rule_id,
                rule_name=rule_name,
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location=location,
                target_symbol=rule_name,
                message=msg,
                snippet=f"format={parsed.format_kind}, file_size={parsed.file_size_bytes} B",
                detail=msg,
                remediation=(
                    "Re-export the container with valid magic/bounds/16 KB alignment and clean JSON metadata."
                ),
            )
        )

    for key, tpl in parsed.chat_templates:
        findings.extend(audit_chat_template(key, tpl, fail_on=fail_on))

    meta: dict[str, Any] = {
        "estimate_kind": "container_sanity_only",
        "profile": profile.name,
        "format_kind": parsed.format_kind,
        "member_count": parsed.member_count,
        "alignment_offset": parsed.alignment_offset,
        "foreground_budget_bytes": profile.foreground_budget_bytes,
    }
    return findings, meta
