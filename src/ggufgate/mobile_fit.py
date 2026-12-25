"""Static Android LPDDR memory waterline, bandwidth ceiling, and NPU delegate fallback gate (`mobile-fit`).

Strictly offline, read-only, zero runtime dependencies, never loads multi-GB weight payloads into RAM.
All RAM and decode tok/s numbers are transparent static upper/lower bounds from header/metadata,
NOT live device RSS measurements or hardware benchmarks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
import time
from typing import Any
import zipfile

from ggufgate import __version__
from ggufgate.errors import UnableError
from ggufgate.models import (
    DEFAULT_MOBILE_PROFILE_NAME,
    Finding,
    GB_SI_BYTES,
    GGML_QUANT_TYPES,
    GGUF_FILE_TYPES,
    GIB_BYTES,
    KV_QUANT_RATIOS,
    MOBILE_FIT_PROFILES,
    MobileDeviceProfile,
    SEVERITY_RANK,
)
from ggufgate.parsers.containers import (
    EXECUTORCH_EXT_HEADER_MAGIC,
    EXECUTORCH_MAGIC,
    LITERTLM_MAGIC,
    ZIP_MAGICS,
)
from ggufgate.parsers.gguf import parse_gguf_file
from ggufgate.safety import (
    DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_HEADER_BYTES,
    MAX_TOTAL_EXTRACTED_FLOOR_BYTES,
    fingerprint_file_header,
    format_display_path,
    read_zip_member_bounded,
    redact_data,
    validate_regular_input_file,
    validate_zip_archive_entries,
)

BASE_RUNTIME_OVERHEAD_BYTES = 256 * 1024 * 1024  # 256 MiB C++/JNI runtime + allocator baseline
MAX_ACTIVATION_SCRATCH_BYTES = 512 * 1024 * 1024  # 512 MiB cap for static activation workspace estimate
LMK_WARNING_RATIO = 0.85
DEFAULT_SUSTAINED_BW_FACTOR = 0.70

_MAX_CONTAINER_OP_SCAN_BYTES = 256 * 1024  # Bounded prefix scan for LiteRT/PTE op strings (never full weights)
_MAX_JSON_MEMBER_BYTES = 8 * 1024 * 1024

# GGUF file_type enums representing unquantized floating-point weights.
_UNQUANTIZED_FILE_TYPES = {0, 1, 32}  # ALL_F32, MOSTLY_F16, MOSTLY_BF16
_UNQUANTIZED_TENSOR_TYPES = {"F32", "F16", "BF16", "F64", "I32", "I64"}

# Exotic lookup-table / ternary / ultra-low-bit quant families lacking ARM NEON dotprod Q4_0 online repacking.
_EXOTIC_FILE_TYPES = {
    10,  # MOSTLY_Q2_K
    11,  # MOSTLY_Q3_K_S
    12,  # MOSTLY_Q3_K_M
    13,  # MOSTLY_Q3_K_L
    19,  # MOSTLY_IQ2_XXS
    20,  # MOSTLY_IQ2_XS
    21,  # MOSTLY_Q2_K_S
    22,  # MOSTLY_IQ3_XS
    23,  # MOSTLY_IQ3_XXS
    24,  # MOSTLY_IQ1_S
    26,  # MOSTLY_IQ3_S
    27,  # MOSTLY_IQ3_M
    28,  # MOSTLY_IQ2_S
    29,  # MOSTLY_IQ2_M
    31,  # MOSTLY_IQ1_M
    36,  # MOSTLY_TQ1_0
    37,  # MOSTLY_TQ2_0
}
_EXOTIC_TENSOR_TYPES = {
    "Q2_K",
    "Q3_K",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "TQ1_0",
    "TQ2_0",
}

_MOE_ARCHITECTURES = {
    "mixtral",
    "deepseek2",
    "qwen2moe",
    "qwen3moe",
    "dbrx",
    "arctic",
    "jamba",
    "olmoe",
    "phimoe",
    "granitemoe",
    "grok",
    "llama4",
}

_EXOTIC_ROPE_SCALING_TYPES = {
    "yarn",
    "longrope",
    "ntk",
    "dynamic",
    "su",
    "llama3",
}

_NON_INT_ACTIVATION_DTYPES = {
    "fp32",
    "f32",
    "float32",
    "bf16",
    "bfloat16",
    "dynamic_range",
}

_UNQUANTIZED_WEIGHT_DTYPES = {
    "fp32",
    "f32",
    "float32",
    "fp16",
    "f16",
    "float16",
    "bf16",
    "bfloat16",
}

# Curated high-confidence NPU delegate (NNAPI / Qualcomm QNN HTP / MediaTek APU) fallback op markers.
_HIGH_RISK_OP_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "select_tf_ops_or_flex",
        re.compile(r"\b(?:SELECT_TF_OPS|FLEX_OP|Flex[A-Z][A-Za-z0-9_]{1,40})\b"),
        "TensorFlow Flex / SELECT_TF_OPS operator forces CPU fallback outside mobile NPU delegates.",
    ),
    (
        "custom_delegate_op",
        re.compile(r"\b(?:CUSTOM_OP|custom::[A-Za-z0-9_]+|aten::_scaled_dot_product_flash_attention)\b"),
        "Custom/unfused operator without a native NNAPI/QNN/APU kernel triggers silent CPU fallback.",
    ),
    (
        "high_rank_dynamic_indexing_op",
        re.compile(r"\b(?:GATHER_ND|SCATTER_ND|NON_MAX_SUPPRESSION_V[45]|UNIQUE)\b"),
        "High-rank dynamic indexing op (GATHER_ND/SCATTER_ND/UNIQUE) frequently breaks NPU graph partitioning.",
    ),
    (
        "dynamic_shape_attention",
        re.compile(r"(?i)\b(?:dynamic_shape_attention|dynamic_seq_len|unbounded_kv_cache)\b"),
        "Dynamic sequence/attention shape prevents static AOT compilation on QNN HTP and MediaTek APU.",
    ),
)

_EXPLICIT_HIGH_OP_NAMES = {
    "CUSTOM",
    "CUSTOM_OP",
    "SELECT_TF_OPS",
    "FLEX_OP",
    "GATHER_ND",
    "SCATTER_ND",
    "NON_MAX_SUPPRESSION",
    "NON_MAX_SUPPRESSION_V4",
    "NON_MAX_SUPPRESSION_V5",
    "UNIQUE",
}


def _is_blocking(severity: str, fail_on: str) -> bool:
    return SEVERITY_RANK[severity] >= SEVERITY_RANK[fail_on]


def _fmt_gib(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    return f"{num_bytes / GIB_BYTES:.2f} GiB"


def _fmt_gb_si(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    return f"{num_bytes / GB_SI_BYTES:.2f} GB"


def _custom_os_baseline_gb(ram_gb: float) -> float:
    """Transparent Android OS + SystemUI + App + WebView baseline estimate for custom RAM tiers."""
    return round(min(ram_gb * 0.48, 1.70 + 0.22 * ram_gb), 2)


def resolve_mobile_profile(
    profile_name: str,
    *,
    ram_gb: float | None = None,
    bandwidth_gbps: float | None = None,
) -> MobileDeviceProfile:
    """Resolve a built-in Android mobile-fit profile or construct a validated `custom` profile."""
    if ram_gb is not None:
        if not math.isfinite(ram_gb) or ram_gb <= 0 or ram_gb > 1024:
            raise UnableError("E_INVALID_ARGS", f"--ram-gb must be a finite number in (0, 1024], got {ram_gb}.")
    if bandwidth_gbps is not None:
        if not math.isfinite(bandwidth_gbps) or bandwidth_gbps <= 0 or bandwidth_gbps > 10_000:
            raise UnableError(
                "E_INVALID_ARGS",
                f"--bandwidth-gbps must be a finite number in (0, 10000], got {bandwidth_gbps}.",
            )

    if profile_name == "custom":
        if ram_gb is None or bandwidth_gbps is None:
            raise UnableError(
                "E_INVALID_ARGS",
                "`--device-profile custom` requires both `--ram-gb <N>` and `--bandwidth-gbps <N>`.",
            )
        baseline = _custom_os_baseline_gb(ram_gb)
        safe_budget = round(max(0.1, ram_gb - baseline), 2)
        return MobileDeviceProfile(
            name="custom",
            description=(
                f"Custom Android mobile profile ({ram_gb:.2f} GB RAM, ~{baseline:.2f} GB OS+App baseline -> "
                f"{safe_budget:.2f} GB safe LMK budget, {bandwidth_gbps:.1f} GB/s peak LPDDR)."
            ),
            total_ram_gb=round(ram_gb, 2),
            os_baseline_gb=baseline,
            safe_lmk_budget_gb=safe_budget,
            peak_bandwidth_gbps=round(bandwidth_gbps, 2),
            sustained_bw_factor=DEFAULT_SUSTAINED_BW_FACTOR,
            memory_tech="LPDDR-custom",
            is_custom=True,
        )

    base = MOBILE_FIT_PROFILES.get(profile_name)
    if base is None:
        valid = ", ".join((*MOBILE_FIT_PROFILES.keys(), "custom"))
        raise UnableError(
            "E_INVALID_PROFILE",
            f"Unknown --device-profile `{profile_name}`. Available mobile-fit profiles: {valid}.",
        )

    if ram_gb is None and bandwidth_gbps is None:
        return base

    eff_ram = round(ram_gb, 2) if ram_gb is not None else base.total_ram_gb
    eff_baseline = _custom_os_baseline_gb(eff_ram) if ram_gb is not None else base.os_baseline_gb
    eff_budget = round(max(0.1, eff_ram - eff_baseline), 2) if ram_gb is not None else base.safe_lmk_budget_gb
    eff_bw = round(bandwidth_gbps, 2) if bandwidth_gbps is not None else base.peak_bandwidth_gbps
    return MobileDeviceProfile(
        name=base.name,
        description=f"{base.description} (overridden: RAM={eff_ram:.2f} GB, peak_bw={eff_bw:.1f} GB/s)",
        total_ram_gb=eff_ram,
        os_baseline_gb=eff_baseline,
        safe_lmk_budget_gb=eff_budget,
        peak_bandwidth_gbps=eff_bw,
        sustained_bw_factor=base.sustained_bw_factor,
        memory_tech=base.memory_tech,
        is_custom=True,
    )


def compute_kv_cache_bytes(
    *,
    n_layers: int,
    n_kv_heads: int,
    key_dim: int,
    value_dim: int,
    ctx_len: int,
    kv_quant: str,
) -> int:
    """Compute exact KV cache byte footprint at `--ctx-len` and `--kv-quant`.

    When key_dim == value_dim == head_dim:
      KV_bytes = ceil((2 * n_layers * n_kv_heads * head_dim * ctx_len) / block_elems) * block_bytes
    with exact GGML ratios: fp16 = 2.0 B/elem, q8_0 = 34/32 B/elem, q4_0 = 18/32 B/elem.
    """
    if kv_quant not in KV_QUANT_RATIOS:
        raise UnableError("E_INVALID_ARGS", f"Unsupported --kv-quant `{kv_quant}`; expected fp16, q8_0, or q4_0.")
    block_bytes, block_elems = KV_QUANT_RATIOS[kv_quant]
    total_elems = n_layers * n_kv_heads * (key_dim + value_dim) * ctx_len
    if block_elems == 1:
        return total_elems * block_bytes
    return math.ceil(total_elems / block_elems) * block_bytes


def compute_runtime_scratch_bytes(
    *,
    weight_bytes: int,
    ctx_len: int,
    embedding_length: int | None,
) -> int:
    """Compute conservative static runtime + activation workspace overhead."""
    if embedding_length is not None and embedding_length > 0:
        # 4 * ctx_len * embedding_length * 2 B (FP16 attention/MLP scratch buffers), bounded at 512 MiB.
        act_scratch = min(MAX_ACTIVATION_SCRATCH_BYTES, 4 * ctx_len * embedding_length * 2)
    else:
        act_scratch = min(MAX_ACTIVATION_SCRATCH_BYTES, int(weight_bytes * 0.05))
    return BASE_RUNTIME_OVERHEAD_BYTES + act_scratch


def compute_decode_ceiling_tps(effective_bw_gbps: float, bytes_per_token: int) -> float | None:
    """Compute theoretical LPDDR memory-bandwidth-bound decode upper bound (tok/s).

    Formula: effective_bw_gbps / (bytes_per_token / 1e9)
    """
    if bytes_per_token <= 0 or effective_bw_gbps <= 0:
        return None
    gb_per_token = bytes_per_token / GB_SI_BYTES
    return round(effective_bw_gbps / gb_per_token, 2)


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


def _pos_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    return None


def _extract_arch_from_json(obj: Any, acc: dict[str, Any], depth: int = 0) -> None:
    """Recursively collect architecture, quant, and delegate metadata hints from LiteRT/PTE JSON."""
    if depth > 6 or not isinstance(obj, dict):
        return

    def _set_if_missing(dst_key: str, val: Any) -> None:
        if dst_key not in acc and val is not None:
            acc[dst_key] = val

    int_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("n_layers", ("block_count", "n_layer", "num_hidden_layers", "num_layers", "n_layers")),
        ("n_heads", ("head_count", "n_head", "num_attention_heads", "num_heads")),
        ("n_kv_heads", ("head_count_kv", "n_head_kv", "num_key_value_heads", "num_kv_heads")),
        ("embedding_length", ("embedding_length", "hidden_size", "d_model", "n_embd")),
        ("key_length", ("key_length", "head_dim", "head_size")),
        ("value_length", ("value_length", "head_dim", "head_size")),
        ("model_context_length", ("context_length", "max_position_embeddings", "max_seq_len", "n_ctx")),
        ("declared_weight_bytes", ("weight_bytes", "model_size_bytes", "weights_size_bytes")),
        ("expert_count", ("expert_count", "num_local_experts", "num_experts", "n_routed_experts")),
    )
    for dst, keys in int_aliases:
        for k in keys:
            v = _pos_int(obj.get(k))
            if v is not None:
                _set_if_missing(dst, v)

    for arch_k in ("architecture", "model_type", "general.architecture"):
        v = obj.get(arch_k)
        if isinstance(v, str) and v.strip():
            _set_if_missing("architecture", v.strip().lower())

    for wk in ("weight_dtype", "weights_dtype", "quantization", "quantization_type", "dtype"):
        v = obj.get(wk)
        if isinstance(v, str) and v.strip():
            _set_if_missing("weight_dtype", v.strip().lower())

    for ak in ("activation_dtype", "activations_dtype", "activations"):
        v = obj.get(ak)
        if isinstance(v, str) and v.strip():
            _set_if_missing("activation_dtype", v.strip().lower())

    rope = obj.get("rope_scaling")
    if isinstance(rope, dict):
        rtype = rope.get("type") or rope.get("rope_type")
        if isinstance(rtype, str) and rtype.strip():
            _set_if_missing("rope_scaling_type", rtype.strip().lower())
    elif isinstance(rope, str) and rope.strip():
        _set_if_missing("rope_scaling_type", rope.strip().lower())

    if obj.get("dynamic_shape") is True or obj.get("dynamic_seq_len") is True or obj.get("unbounded_kv_cache") is True:
        acc.setdefault("dynamic_shape_flags", set()).add("dynamic_shape_metadata_flag")

    shape_sig = obj.get("shape_signature")
    if isinstance(shape_sig, list) and any(isinstance(x, int) and x < 0 for x in shape_sig[1:]):
        acc.setdefault("dynamic_shape_flags", set()).add(f"shape_signature={shape_sig}")

    if isinstance(obj.get("dynamic_axes"), (dict, list)) and obj.get("dynamic_axes"):
        acc.setdefault("dynamic_shape_flags", set()).add("dynamic_axes")

    for op_list_key in ("ops", "operators", "custom_ops", "unsupported_ops", "delegates"):
        vals = obj.get(op_list_key)
        if isinstance(vals, list):
            for entry in vals[:256]:
                if isinstance(entry, str) and entry.strip():
                    acc.setdefault("declared_ops", []).append((op_list_key, entry.strip()))
                elif isinstance(entry, dict):
                    name = entry.get("name") or entry.get("op") or entry.get("opcode")
                    if isinstance(name, str) and name.strip():
                        acc.setdefault("declared_ops", []).append((op_list_key, name.strip()))

    for sub_key in ("model_config", "config", "llm_metadata", "metadata", "architecture_config"):
        sub = obj.get(sub_key)
        if isinstance(sub, dict):
            _extract_arch_from_json(sub, acc, depth=depth + 1)


def _scan_ascii_op_markers(raw: bytes, source_label: str, hits: list[tuple[str, str, str, str]]) -> None:
    """Scan a bounded binary prefix for ASCII NPU delegate-incompatible op markers."""
    text = raw.decode("latin-1", errors="ignore")
    for tag, pattern, desc in _HIGH_RISK_OP_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append(("high", tag, f"{source_label}:{m.group(0)}", desc))


def _inspect_gguf_for_mobile_fit(
    path: Path,
    file_size: int,
    *,
    max_header_bytes: int,
) -> dict[str, Any]:
    parsed = parse_gguf_file(path, file_size, max_header_bytes=max_header_bytes)

    if parsed.magic != b"GGUF":
        raise UnableError(
            "E_MALFORMED_MODEL",
            f"Invalid GGUF magic {parsed.magic!r} in `{format_display_path(path)}`; expected b'GGUF'.",
        )
    if parsed.version not in (2, 3):
        raise UnableError(
            "E_MALFORMED_MODEL",
            f"Unsupported or corrupt GGUF version {parsed.version} in `{format_display_path(path)}` (expected v2/v3).",
        )
    if parsed.structural_issues:
        first = parsed.structural_issues[0]
        raise UnableError(
            "E_MALFORMED_MODEL",
            f"Malformed GGUF header in `{format_display_path(path)}` ({first[1]} @ {first[2]}): {first[3]}",
        )

    meta = parsed.metadata
    arch_raw = meta.get("general.architecture")
    arch = arch_raw.strip().lower() if isinstance(arch_raw, str) and arch_raw.strip() else "llama"

    def _arch_int(suffix: str) -> int | None:
        return _pos_int(meta.get(f"{arch}.{suffix}"))

    n_layers = _arch_int("block_count")
    n_heads = _arch_int("attention.head_count")
    n_kv_heads = _arch_int("attention.head_count_kv") or n_heads
    embedding_length = _arch_int("embedding_length")
    key_length = _arch_int("attention.key_length")
    value_length = _arch_int("attention.value_length")
    model_ctx = _arch_int("context_length")
    expert_count = _arch_int("expert_count")

    if key_length is None and embedding_length and n_heads:
        key_length = embedding_length // n_heads
    if value_length is None:
        value_length = key_length

    file_type_id = meta.get("general.file_type")
    if not isinstance(file_type_id, int) or isinstance(file_type_id, bool):
        file_type_id = None
    file_type_name = GGUF_FILE_TYPES.get(file_type_id, f"UNKNOWN({file_type_id})") if file_type_id is not None else None

    rope_scaling_raw = meta.get(f"{arch}.rope.scaling.type")
    rope_scaling_type = rope_scaling_raw.strip().lower() if isinstance(rope_scaling_raw, str) and rope_scaling_raw.strip() else None

    declared_tensor_bytes = 0
    quant_histogram: dict[str, int] = {}
    quant_bytes_by_type: dict[str, int] = {}
    unaligned_block_tensors: list[str] = []
    large_quant_types: set[str] = set()

    for t in parsed.tensors:
        spec = GGML_QUANT_TYPES.get(t.quant_type)
        qname = spec.name if spec is not None else f"UNKNOWN({t.quant_type})"
        quant_histogram[qname] = quant_histogram.get(qname, 0) + 1
        if t.expected_bytes is not None:
            declared_tensor_bytes += t.expected_bytes
            quant_bytes_by_type[qname] = quant_bytes_by_type.get(qname, 0) + t.expected_bytes
            if t.expected_bytes >= 64 * 1024 and qname not in {"F32", "F16", "BF16"}:
                large_quant_types.add(qname)
        if spec is not None and spec.block_size > 1 and t.n_elements is not None and (t.n_elements % spec.block_size != 0):
            unaligned_block_tensors.append(f"{t.name} ({qname})")

    file_payload_bytes = max(0, parsed.file_size_bytes - (parsed.tensor_data_offset or 0))
    if declared_tensor_bytes > 0:
        weight_bytes = max(declared_tensor_bytes, file_payload_bytes)
        weight_source = "gguf_tensor_table"
    else:
        weight_bytes = file_payload_bytes
        weight_source = "file_payload_size"

    return {
        "target_type": "gguf",
        "file_size_bytes": parsed.file_size_bytes,
        "header_bytes_read": parsed.header_bytes_read,
        "gguf_version": parsed.version,
        "tensor_count": parsed.tensor_count,
        "metadata_kv_count": parsed.metadata_kv_count,
        "alignment": parsed.alignment,
        "architecture": arch,
        "model_name": meta.get("general.name"),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "embedding_length": embedding_length,
        "key_length": key_length,
        "value_length": value_length,
        "model_context_length": model_ctx,
        "file_type_id": file_type_id,
        "file_type_name": file_type_name,
        "weight_dtype": None,
        "activation_dtype": None,
        "weight_bytes": weight_bytes,
        "declared_tensor_bytes": declared_tensor_bytes,
        "weight_source": weight_source,
        "is_header_only_metadata_estimate": declared_tensor_bytes > file_payload_bytes,
        "quant_histogram": quant_histogram,
        "quant_bytes_by_type": quant_bytes_by_type,
        "large_quant_types": sorted(large_quant_types),
        "unaligned_block_tensors": unaligned_block_tensors,
        "expert_count": expert_count,
        "rope_scaling_type": rope_scaling_type,
        "declared_ops": [],
        "dynamic_shape_flags": set(),
        "raw_op_hits": [],
    }


def _inspect_litertlm_for_mobile_fit(
    path: Path,
    file_size: int,
    *,
    max_header_bytes: int,
    max_entries: int,
) -> dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            head = handle.read(min(file_size, 64))
    except OSError as exc:
        raise UnableError("E_FILE_UNREADABLE", f"Cannot read LiteRT-LM file {format_display_path(path)}: {exc}") from exc

    acc: dict[str, Any] = {}
    raw_op_hits: list[tuple[str, str, str, str]] = []
    header_bytes_read = len(head)
    payload_bytes = 0
    format_kind = "unknown"
    member_count = 0

    if head[:4] in ZIP_MAGICS:
        format_kind = "litertlm_zip"
        try:
            zf = zipfile.ZipFile(path, "r")
        except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as exc:
            raise UnableError("E_MALFORMED_MODEL", f"Corrupt LiteRT-LM ZIP container: {exc}") from exc

        with zf:
            entries = validate_zip_archive_entries(zf, max_entries=max_entries, archive_label=path.name)
            member_count = sum(1 for info, _ in entries if not info.is_dir())
            if member_count == 0:
                raise UnableError("E_MALFORMED_MODEL", "LiteRT-LM ZIP container contains zero file entries.")

            cumulative = 0
            max_total = max(MAX_TOTAL_EXTRACTED_FLOOR_BYTES, min(max_header_bytes, 64 * 1024 * 1024))
            op_scan_cap = min(_MAX_CONTAINER_OP_SCAN_BYTES, max_header_bytes)

            for info, norm in entries:
                if info.is_dir():
                    continue
                low = norm.lower()
                is_payload = low.endswith((".tflite", ".litert", ".bin", ".weights", ".task")) or "model" in low
                if is_payload and not low.endswith(".json"):
                    payload_bytes += int(info.file_size)
                    # Bounded prefix scan ONLY (never decompress multi-GB weight payloads!)
                    if low.endswith((".tflite", ".litert", ".task")) and op_scan_cap > 0:
                        try:
                            with zf.open(info, "r") as stream:
                                prefix = stream.read(op_scan_cap)
                            header_bytes_read += len(prefix)
                            _scan_ascii_op_markers(prefix, norm, raw_op_hits)
                        except (zipfile.BadZipFile, RuntimeError, OSError, EOFError) as exc:
                            raise UnableError(
                                "E_MALFORMED_MODEL",
                                f"Failed to read LiteRT-LM member `{norm}`: {exc}",
                            ) from exc

                if low.endswith(".json") and any(
                    tok in low for tok in ("metadata", "config", "manifest", "tokenizer", "litert", "model")
                ):
                    raw = read_zip_member_bounded(
                        zf,
                        info,
                        norm_name=norm,
                        max_member_bytes=min(_MAX_JSON_MEMBER_BYTES, max_header_bytes),
                        archive_size_bytes=file_size,
                        cumulative_bytes_so_far=cumulative,
                        max_total_bytes=max_total,
                    )
                    cumulative += len(raw)
                    header_bytes_read += len(raw)
                    try:
                        parsed_json = json.loads(raw.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError as exc:
                        raise UnableError(
                            "E_MALFORMED_MODEL",
                            f"Malformed JSON metadata in LiteRT-LM member `{norm}`: {exc.msg}",
                        ) from exc
                    _extract_arch_from_json(parsed_json, acc)

    elif head[:8] == LITERTLM_MAGIC:
        format_kind = "litertlm_bin"
        if len(head) < 24:
            raise UnableError("E_MALFORMED_MODEL", f"Truncated LiteRT-LM binary header ({file_size} B < 24 B).")
        meta_offset = struct.unpack_from("<Q", head, 16)[0]
        if meta_offset >= file_size:
            raise UnableError(
                "E_MALFORMED_MODEL",
                f"LiteRT-LM metadata offset ({meta_offset} B) extends past EOF ({file_size} B).",
            )
        if len(head) >= 32:
            meta_size = struct.unpack_from("<Q", head, 24)[0]
            if meta_size > 0 and meta_offset + meta_size > file_size:
                raise UnableError(
                    "E_MALFORMED_MODEL",
                    f"LiteRT-LM metadata range [{meta_offset}, {meta_offset + meta_size}) exceeds EOF ({file_size} B).",
                )
            if meta_size > 0 and meta_size <= min(_MAX_JSON_MEMBER_BYTES, max_header_bytes):
                try:
                    with open(path, "rb") as handle:
                        handle.seek(meta_offset)
                        blob = handle.read(meta_size)
                except OSError as exc:
                    raise UnableError("E_FILE_UNREADABLE", f"Cannot read LiteRT-LM metadata: {exc}") from exc
                header_bytes_read += len(blob)
                _scan_ascii_op_markers(blob[:_MAX_CONTAINER_OP_SCAN_BYTES], "litertlm.metadata", raw_op_hits)
                text = blob.decode("utf-8", errors="ignore").strip()
                if text.startswith("{"):
                    try:
                        _extract_arch_from_json(json.loads(text), acc)
                    except json.JSONDecodeError:
                        pass
        payload_bytes = file_size
    else:
        raise UnableError(
            "E_MALFORMED_MODEL",
            f"Unrecognized .litertlm header magic {head[:8]!r}; expected ZIP (`PK..`) or `LITERTLM`.",
        )

    declared_weight_bytes = _pos_int(acc.get("declared_weight_bytes")) or 0
    if declared_weight_bytes > payload_bytes:
        weight_bytes = declared_weight_bytes
        weight_source = "litertlm_metadata_json"
    elif payload_bytes > 0:
        weight_bytes = payload_bytes
        weight_source = "litertlm_payload_size"
    else:
        weight_bytes = file_size
        weight_source = "file_size"

    n_heads = acc.get("n_heads")
    n_kv_heads = acc.get("n_kv_heads") or n_heads
    embd = acc.get("embedding_length")
    key_len = acc.get("key_length")
    val_len = acc.get("value_length")
    if key_len is None and embd and n_heads:
        key_len = embd // n_heads
    if val_len is None:
        val_len = key_len

    return {
        "target_type": "litertlm",
        "format_kind": format_kind,
        "member_count": member_count,
        "file_size_bytes": file_size,
        "header_bytes_read": header_bytes_read,
        "architecture": acc.get("architecture"),
        "n_layers": acc.get("n_layers"),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "embedding_length": embd,
        "key_length": key_len,
        "value_length": val_len,
        "model_context_length": acc.get("model_context_length"),
        "file_type_id": None,
        "file_type_name": None,
        "weight_dtype": acc.get("weight_dtype"),
        "activation_dtype": acc.get("activation_dtype"),
        "weight_bytes": weight_bytes,
        "declared_tensor_bytes": declared_weight_bytes,
        "weight_source": weight_source,
        "is_header_only_metadata_estimate": declared_weight_bytes > file_size,
        "quant_histogram": {},
        "quant_bytes_by_type": {},
        "large_quant_types": [],
        "unaligned_block_tensors": [],
        "expert_count": acc.get("expert_count"),
        "rope_scaling_type": acc.get("rope_scaling_type"),
        "declared_ops": acc.get("declared_ops", []),
        "dynamic_shape_flags": acc.get("dynamic_shape_flags", set()),
        "raw_op_hits": raw_op_hits,
    }


def _inspect_pte_for_mobile_fit(
    path: Path,
    file_size: int,
    *,
    max_header_bytes: int,
) -> dict[str, Any]:
    read_len = min(file_size, max(64, min(max_header_bytes, _MAX_CONTAINER_OP_SCAN_BYTES)))
    try:
        with open(path, "rb") as handle:
            head = handle.read(read_len)
    except OSError as exc:
        raise UnableError("E_FILE_UNREADABLE", f"Cannot read ExecuTorch file {format_display_path(path)}: {exc}") from exc

    if len(head) < 8:
        raise UnableError("E_MALFORMED_MODEL", f"ExecuTorch .pte file too small ({file_size} B < 8 B).")

    root_offset = struct.unpack_from("<I", head, 0)[0]
    file_id = head[4:8]
    if file_id != EXECUTORCH_MAGIC:
        raise UnableError(
            "E_MALFORMED_MODEL",
            f"Invalid ExecuTorch .pte magic {file_id!r} at offset 4; expected b'ET12'.",
        )
    if root_offset < 8 or root_offset >= file_size:
        raise UnableError(
            "E_MALFORMED_MODEL",
            f"ExecuTorch .pte root offset {root_offset} out of bounds [8, {file_size}).",
        )

    segment_data_size = 0
    if len(head) >= 16 and head[8:12] == EXECUTORCH_EXT_HEADER_MAGIC:
        eh_len = struct.unpack_from("<I", head, 12)[0]
        if eh_len < 24 or 8 + eh_len > file_size or len(head) < min(8 + eh_len, 40):
            raise UnableError("E_MALFORMED_MODEL", f"Invalid ExecuTorch eh00 extended header length {eh_len}.")
        if len(head) >= 32:
            program_size = struct.unpack_from("<Q", head, 16)[0]
            segment_base_offset = struct.unpack_from("<Q", head, 24)[0]
            if program_size == 0 or program_size > file_size:
                raise UnableError("E_MALFORMED_MODEL", f"ExecuTorch program_size ({program_size}) exceeds EOF ({file_size}).")
            if segment_base_offset > file_size:
                raise UnableError("E_MALFORMED_MODEL", f"ExecuTorch segment_base_offset ({segment_base_offset}) exceeds EOF.")
            if len(head) >= 40 and eh_len >= 32:
                segment_data_size = int(struct.unpack_from("<Q", head, 32)[0])
                if segment_base_offset + segment_data_size > file_size:
                    raise UnableError("E_MALFORMED_MODEL", "ExecuTorch segment data range exceeds EOF.")

    raw_op_hits: list[tuple[str, str, str, str]] = []
    _scan_ascii_op_markers(head, "pte.header", raw_op_hits)

    # Optionally parse an embedded JSON metadata object if present in the bounded header prefix.
    acc: dict[str, Any] = {}
    text_prefix = head.decode("latin-1", errors="ignore")
    m_json = re.search(r"\{[^{}]{16,16384}\}", text_prefix)
    if m_json:
        try:
            maybe_obj = json.loads(m_json.group(0))
            if isinstance(maybe_obj, dict):
                _extract_arch_from_json(maybe_obj, acc)
        except json.JSONDecodeError:
            pass

    declared_weight_bytes = _pos_int(acc.get("declared_weight_bytes")) or 0
    if declared_weight_bytes > file_size:
        weight_bytes = declared_weight_bytes
        weight_source = "pte_metadata_json"
    elif segment_data_size > 0:
        weight_bytes = max(segment_data_size, file_size)
        weight_source = "pte_segment_and_file_size"
    else:
        weight_bytes = file_size
        weight_source = "file_size"

    n_heads = acc.get("n_heads")
    n_kv_heads = acc.get("n_kv_heads") or n_heads
    embd = acc.get("embedding_length")
    key_len = acc.get("key_length")
    val_len = acc.get("value_length")
    if key_len is None and embd and n_heads:
        key_len = embd // n_heads
    if val_len is None:
        val_len = key_len

    return {
        "target_type": "pte",
        "format_kind": "pte",
        "file_size_bytes": file_size,
        "header_bytes_read": len(head),
        "architecture": acc.get("architecture"),
        "n_layers": acc.get("n_layers"),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "embedding_length": embd,
        "key_length": key_len,
        "value_length": val_len,
        "model_context_length": acc.get("model_context_length"),
        "file_type_id": None,
        "file_type_name": None,
        "weight_dtype": acc.get("weight_dtype"),
        "activation_dtype": acc.get("activation_dtype"),
        "weight_bytes": weight_bytes,
        "declared_tensor_bytes": declared_weight_bytes,
        "weight_source": weight_source,
        "is_header_only_metadata_estimate": declared_weight_bytes > file_size,
        "quant_histogram": {},
        "quant_bytes_by_type": {},
        "large_quant_types": [],
        "unaligned_block_tensors": [],
        "expert_count": acc.get("expert_count"),
        "rope_scaling_type": acc.get("rope_scaling_type"),
        "declared_ops": acc.get("declared_ops", []),
        "dynamic_shape_flags": acc.get("dynamic_shape_flags", set()),
        "raw_op_hits": raw_op_hits,
    }


def _evaluate_mobile_fit_rules(
    info: dict[str, Any],
    profile: MobileDeviceProfile,
    *,
    ctx_len: int,
    kv_quant: str,
    min_tps: float,
    fail_on: str,
) -> tuple[list[Finding], dict[str, Any], dict[str, Any], dict[str, Any]]:
    findings: list[Finding] = []

    weight_bytes: int = int(info["weight_bytes"])
    n_layers: int | None = info.get("n_layers")
    n_kv_heads: int | None = info.get("n_kv_heads")
    key_dim: int | None = info.get("key_length")
    value_dim: int | None = info.get("value_length")
    embedding_length: int | None = info.get("embedding_length")
    model_ctx: int | None = info.get("model_context_length")

    kv_num, kv_den = KV_QUANT_RATIOS[kv_quant]
    kv_bytes_per_elem = kv_num / kv_den

    kv_cache_bytes: int | None = None
    kv_formula_note = "incomplete architecture metadata (KV cache not estimated)"
    if n_layers and n_kv_heads and key_dim and value_dim:
        kv_cache_bytes = compute_kv_cache_bytes(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            ctx_len=ctx_len,
            kv_quant=kv_quant,
        )
        dim_desc = f"2 * {key_dim}" if key_dim == value_dim else f"({key_dim}+{value_dim})"
        kv_formula_note = (
            f"{dim_desc} * {n_layers} layers * {n_kv_heads} kv_heads * {ctx_len} ctx * "
            f"{kv_bytes_per_elem:.4g} B/elem ({kv_quant})"
        )

    runtime_scratch_bytes = compute_runtime_scratch_bytes(
        weight_bytes=weight_bytes,
        ctx_len=ctx_len,
        embedding_length=embedding_length,
    )
    total_footprint_bytes = weight_bytes + (kv_cache_bytes or 0) + runtime_scratch_bytes
    safe_lmk_budget_bytes = profile.safe_lmk_budget_bytes
    headroom_bytes = safe_lmk_budget_bytes - total_footprint_bytes
    utilization_ratio = round(total_footprint_bytes / safe_lmk_budget_bytes, 4) if safe_lmk_budget_bytes > 0 else 0.0

    # --- MF1xx: Android LMK OOM & Memory Waterline Gate ---
    if (weight_bytes > 0 or kv_cache_bytes is not None) and total_footprint_bytes > safe_lmk_budget_bytes:
        sev = "high"
        findings.append(
            Finding(
                rule_id="MF101",
                rule_name="android_lmk_oom_exceeded",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=f"profile[{profile.name}]",
                target_symbol=f"{profile.name}@ctx={ctx_len}",
                message=(
                    f"Projected peak footprint ({_fmt_gib(total_footprint_bytes)}) exceeds `{profile.name}` "
                    f"safe Android LMK budget ({_fmt_gib(safe_lmk_budget_bytes)}, {utilization_ratio * 100:.1f}%)."
                ),
                snippet=(
                    f"weights={_fmt_gib(weight_bytes)}, kv({kv_quant},ctx={ctx_len})={_fmt_gib(kv_cache_bytes)}, "
                    f"scratch={_fmt_gib(runtime_scratch_bytes)}, total={_fmt_gib(total_footprint_bytes)} > "
                    f"budget={_fmt_gib(safe_lmk_budget_bytes)}"
                ),
                detail=(
                    f"Static memory waterline estimate (NOT measured device RSS): {profile.total_ram_gb:.2f} GB RAM "
                    f"minus ~{profile.os_baseline_gb:.2f} GB Android OS+App+WebView baseline leaves "
                    f"{profile.safe_lmk_budget_gb:.2f} GiB safe LMK headroom. High risk of Android Low Memory Killer (LMK) termination."
                ),
                remediation=(
                    "Lower `--ctx-len`, enable quantized KV cache (`--kv-quant q8_0` or `q4_0`), switch to a "
                    "smaller parameter/quant model (e.g. 1.5B `Q4_0`), or target a higher-RAM Android tier."
                ),
            )
        )
    elif (weight_bytes > 0 or kv_cache_bytes is not None) and total_footprint_bytes >= int(
        safe_lmk_budget_bytes * LMK_WARNING_RATIO
    ):
        sev = "medium"
        findings.append(
            Finding(
                rule_id="MF102",
                rule_name="android_lmk_headroom_tight",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=f"profile[{profile.name}]",
                target_symbol=f"{profile.name}@ctx={ctx_len}",
                message=(
                    f"Projected peak footprint ({_fmt_gib(total_footprint_bytes)}) consumes "
                    f"{utilization_ratio * 100:.1f}% (>=85%) of `{profile.name}` safe LMK budget "
                    f"({_fmt_gib(safe_lmk_budget_bytes)})."
                ),
                snippet=(
                    f"weights={_fmt_gib(weight_bytes)}, kv({kv_quant},ctx={ctx_len})={_fmt_gib(kv_cache_bytes)}, "
                    f"scratch={_fmt_gib(runtime_scratch_bytes)}, headroom={_fmt_gib(headroom_bytes)}"
                ),
                detail=(
                    "Static memory waterline sits in the >=85% warning zone; transient UI/WebView/camera allocations "
                    "on Android can push RSS over the LMK kill threshold."
                ),
                remediation="Reduce `--ctx-len`, switch KV cache to `q8_0`/`q4_0`, or verify peak RSS on target hardware.",
            )
        )

    if model_ctx is not None and ctx_len > model_ctx:
        sev = "medium"
        findings.append(
            Finding(
                rule_id="MF102",
                rule_name="ctx_len_exceeds_model_metadata",
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location="metadata[context_length]",
                target_symbol=f"ctx_len={ctx_len}>{model_ctx}",
                message=(
                    f"Requested `--ctx-len {ctx_len}` exceeds model declared `context_length` ({model_ctx})."
                ),
                snippet=f"requested_ctx_len={ctx_len}, model_context_length={model_ctx}",
                detail=(
                    "Running beyond trained/declared context length causes severe perplexity degradation or "
                    "out-of-range RoPE/KV allocation failures."
                ),
                remediation=f"Set `--ctx-len` to at most `{model_ctx}` (or use a model trained for longer context).",
            )
        )

    # --- MF2xx: LPDDR Bandwidth Theoretical Decode Ceiling & Mobile ARM Quant Kernel Fit ---
    effective_bw_gbps = profile.effective_bandwidth_gbps
    bytes_per_token_weight_only = weight_bytes
    bytes_per_token_at_ctx = weight_bytes + (kv_cache_bytes or 0)
    decode_ceiling_weight_only_tps = compute_decode_ceiling_tps(effective_bw_gbps, bytes_per_token_weight_only)
    decode_ceiling_at_ctx_tps = compute_decode_ceiling_tps(effective_bw_gbps, bytes_per_token_at_ctx)

    if decode_ceiling_at_ctx_tps is not None and decode_ceiling_at_ctx_tps < min_tps:
        sev = "high"
        wo_str = f"{decode_ceiling_weight_only_tps:.2f} tok/s" if decode_ceiling_weight_only_tps is not None else "n/a"
        findings.append(
            Finding(
                rule_id="MF201",
                rule_name="lpddr_decode_ceiling_below_min_tps",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=f"bandwidth[{profile.memory_tech}]",
                target_symbol=f"{decode_ceiling_at_ctx_tps:.2f}<{min_tps:.2f}_tps",
                message=(
                    f"Theoretical LPDDR decode ceiling ({decode_ceiling_at_ctx_tps:.2f} tok/s at ctx={ctx_len}, "
                    f"weight-only={wo_str}) drops below `--min-tps {min_tps:.2f}` "
                    f"on `{profile.name}`."
                ),
                snippet=(
                    f"effective_bw={effective_bw_gbps:.2f} GB/s ({profile.peak_bandwidth_gbps:.1f} * "
                    f"{profile.sustained_bw_factor:.2f}), per_tok_read={_fmt_gb_si(bytes_per_token_at_ctx)} "
                    f"(weights={_fmt_gb_si(weight_bytes)}, kv={_fmt_gb_si(kv_cache_bytes or 0)})"
                ),
                detail=(
                    "Theoretical memory-bandwidth upper bound ONLY (NOT a live hardware benchmark): "
                    "effective_bw_gbps / ((weights_bytes + kv_cache_bytes) / 1e9). Real sustained mobile throughput "
                    "will be lower under compute overhead, OS contention, and thermal throttling."
                ),
                remediation=(
                    "Use a smaller/more compact quant (e.g. `Q4_0`), shrink `--ctx-len` or quantize KV cache "
                    "(`--kv-quant q8_0`/`q4_0`), choose a smaller model, or target LPDDR5/LPDDR5X hardware."
                ),
            )
        )

    # MF202: Mobile ARM quant kernel fit (unquantized FP32/FP16/BF16 or exotic/fragmented i-quants)
    file_type_id = info.get("file_type_id")
    file_type_name = info.get("file_type_name")
    quant_bytes_by_type: dict[str, int] = info.get("quant_bytes_by_type", {})
    total_qbytes = sum(quant_bytes_by_type.values())
    unquant_bytes = sum(b for k, b in quant_bytes_by_type.items() if k in _UNQUANTIZED_TENSOR_TYPES)
    exotic_bytes = sum(b for k, b in quant_bytes_by_type.items() if k in _EXOTIC_TENSOR_TYPES)
    weight_dtype = info.get("weight_dtype")

    is_unquant_file = (
        (file_type_id in _UNQUANTIZED_FILE_TYPES)
        or (total_qbytes > 0 and (unquant_bytes / total_qbytes) >= 0.50)
        or (isinstance(weight_dtype, str) and weight_dtype in _UNQUANTIZED_WEIGHT_DTYPES)
    )
    if is_unquant_file:
        sev = "medium"
        qlabel = file_type_name or weight_dtype or "F32/F16/BF16"
        findings.append(
            Finding(
                rule_id="MF202",
                rule_name="unquantized_mobile_weights",
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location="metadata[general.file_type]" if info["target_type"] == "gguf" else "metadata[weight_dtype]",
                target_symbol=str(qlabel),
                message=(
                    f"Unquantized floating-point weights (`{qlabel}`) forfeit ARM NEON/dotprod `Q4_0` "
                    "online-repacking speedups and inflate LPDDR bandwidth & thermal load."
                ),
                snippet=(
                    f"file_type={qlabel}, unquant_bytes={_fmt_gib(unquant_bytes) if total_qbytes else _fmt_gib(weight_bytes)}"
                ),
                detail=(
                    "FP32/FP16/BF16 weights consume 4x-8x more LPDDR traffic than 4-bit mobile quants, severely "
                    "throttling decode speed and triggering rapid thermal throttling on phones."
                ),
                remediation="Re-quantize to ARM-friendly `Q4_0` (best NEON/dotprod/i8mm repacking) or `Q4_K_M`/`Q8_0`.",
            )
        )

    is_exotic_quant = (file_type_id in _EXOTIC_FILE_TYPES) or (
        total_qbytes > 0 and (exotic_bytes / total_qbytes) >= 0.30
    )
    large_quant_types: list[str] = info.get("large_quant_types", [])
    unaligned_blocks: list[str] = info.get("unaligned_block_tensors", [])
    is_fragmented = len(large_quant_types) >= 4

    if is_exotic_quant or is_fragmented or unaligned_blocks:
        sev = "medium"
        reasons: list[str] = []
        if is_exotic_quant:
            exotic_names = sorted(k for k in quant_bytes_by_type if k in _EXOTIC_TENSOR_TYPES)
            reasons.append(f"exotic lookup-heavy/ternary quant ({file_type_name or ','.join(exotic_names)})")
        if is_fragmented:
            reasons.append(f"high quant fragmentation ({len(large_quant_types)} formats: {', '.join(large_quant_types[:5])})")
        if unaligned_blocks:
            reasons.append(f"{len(unaligned_blocks)} block-unaligned quantized tensor(s)")
        findings.append(
            Finding(
                rule_id="MF202",
                rule_name="non_arm_friendly_quant_layout",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location="tensors[quant_layout]",
                target_symbol=file_type_name or ",".join(large_quant_types[:4]) or "quant_layout",
                message=(
                    f"Non-mobile-ARM-friendly quantization layout ({'; '.join(reasons)}) forfeits "
                    "ARM NEON/dotprod `Q4_0` online-repacking speedups and increases dequant CPU/thermal overhead."
                ),
                snippet=f"file_type={file_type_name}, quant_histogram={info.get('quant_histogram', {})}",
                detail=(
                    "Ultra-low-bit lookup-table i-quants (IQ1/IQ2/IQ3/TQ), unaligned blocks, or heavily mixed "
                    "quantization types incur high scalar/NEON unpack overhead on mobile ARM SoCs."
                ),
                remediation="Prefer uniform `Q4_0` (for ARM dotprod/i8mm repacking) or `Q4_K_M` for Android deployment.",
            )
        )

    # --- MF3xx: LiteRT / NPU Delegate Silent CPU Fallback Static Advisories ---
    detected_triggers: list[dict[str, str]] = []
    seen_trigger_keys: set[tuple[str, str]] = set()

    def _add_trigger(sev_lvl: str, category: str, symbol: str, desc: str) -> None:
        key = (category, symbol)
        if key not in seen_trigger_keys:
            seen_trigger_keys.add(key)
            detected_triggers.append(
                {"severity": sev_lvl, "category": category, "symbol": symbol, "detail": desc}
            )

    # 1. Explicit high-risk ops from container JSON metadata
    for src_key, op_name in info.get("declared_ops", []):
        up = op_name.upper()
        if up in _EXPLICIT_HIGH_OP_NAMES or op_name.startswith("Flex") or up.startswith("FLEX_"):
            _add_trigger(
                "high",
                "delegate_incompatible_op",
                f"{src_key}:{op_name}",
                f"Operator `{op_name}` is incompatible with NNAPI/QNN/MediaTek APU delegates and forces CPU fallback.",
            )
        elif src_key in {"custom_ops", "unsupported_ops"}:
            _add_trigger(
                "high",
                "custom_delegate_op",
                f"{src_key}:{op_name}",
                f"Declared custom/unsupported op `{op_name}` lacks native mobile NPU delegate lowering.",
            )

    # 2. High-risk binary prefix op markers scanned in LiteRT/PTE headers
    for sev_lvl, category, symbol, desc in info.get("raw_op_hits", []):
        _add_trigger(sev_lvl, category, symbol, desc)

    # 3. Dynamic-shape attention / shape_signature flags
    for flag in sorted(info.get("dynamic_shape_flags", set())):
        _add_trigger(
            "high",
            "dynamic_shape_attention",
            flag,
            "Dynamic sequence/attention tensor shape prevents static AOT NPU compilation and causes silent CPU fallback.",
        )

    # 4. Sparse MoE routing (GGUF / LiteRT / PTE)
    arch = info.get("architecture")
    expert_count = info.get("expert_count")
    if (isinstance(expert_count, int) and expert_count > 1) or (isinstance(arch, str) and arch in _MOE_ARCHITECTURES):
        moe_sym = f"arch={arch},experts={expert_count}" if expert_count else f"arch={arch}"
        _add_trigger(
            "medium",
            "unsupported_moe_routing",
            moe_sym,
            "Sparse Mixture-of-Experts dynamic top-k routing breaks static mobile NPU graph partitioning and falls back to CPU.",
        )

    # 5. Exotic RoPE scaling variants (NTK / YaRN / LongRoPE / Su / Llama3)
    rope_scaling = info.get("rope_scaling_type")
    if isinstance(rope_scaling, str) and rope_scaling in _EXOTIC_ROPE_SCALING_TYPES:
        _add_trigger(
            "medium",
            "exotic_rope_scaling",
            f"rope.scaling.type={rope_scaling}",
            f"Non-standard RoPE scaling (`{rope_scaling}`) often lacks fused QNN/APU/NNAPI kernels and degrades to CPU FP32.",
        )

    # 6. Non-INT8/INT4 activations in LiteRT/PTE metadata
    act_dtype = info.get("activation_dtype")
    if isinstance(act_dtype, str) and act_dtype in _NON_INT_ACTIVATION_DTYPES:
        _add_trigger(
            "medium",
            "non_int_activations",
            f"activation_dtype={act_dtype}",
            f"Non-integer activations (`{act_dtype}`) bypass INT8/INT16 mobile NPU acceleration, causing CPU fallback (1-2 tok/s).",
        )

    high_triggers = [t for t in detected_triggers if t["severity"] == "high"]
    med_triggers = [t for t in detected_triggers if t["severity"] == "medium"]

    if high_triggers:
        sev = "high"
        syms = ", ".join(t["symbol"] for t in high_triggers[:6])
        findings.append(
            Finding(
                rule_id="MF301",
                rule_name="npu_delegate_incompatible_ops",
                severity=sev,
                confidence="high",
                blocking=_is_blocking(sev, fail_on),
                location=f"{info['target_type']}[operators/metadata]",
                target_symbol=syms[:120],
                message=(
                    f"Detected {len(high_triggers)} mobile NPU delegate-incompatible op/shape trigger(s) "
                    f"({syms}) likely forcing silent CPU fallback (1-2 tok/s & severe thermal throttling)."
                ),
                snippet="; ".join(f"{t['category']}={t['symbol']}" for t in high_triggers[:6]),
                detail=" ".join(dict.fromkeys(t["detail"] for t in high_triggers[:4])),
                remediation=(
                    "Replace SELECT_TF_OPS/Flex/CUSTOM/GATHER_ND ops with static built-in TFLite/ExecuTorch ops "
                    "and export fixed static sequence/KV shapes before targeting NNAPI, QNN HTP, or MediaTek APU."
                ),
            )
        )

    if med_triggers:
        sev = "medium"
        syms = ", ".join(t["symbol"] for t in med_triggers[:6])
        findings.append(
            Finding(
                rule_id="MF301",
                rule_name="npu_delegate_fallback_advisory",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=f"{info['target_type']}[metadata]",
                target_symbol=syms[:120],
                message=(
                    f"Detected {len(med_triggers)} NPU delegate CPU-fallback advisory trigger(s) ({syms}) "
                    "that commonly break NNAPI/QNN/APU offload."
                ),
                snippet="; ".join(f"{t['category']}={t['symbol']}" for t in med_triggers[:6]),
                detail=" ".join(dict.fromkeys(t["detail"] for t in med_triggers[:4])),
                remediation=(
                    "Prefer dense static-shape architectures with standard RoPE and INT8/INT16 quantized activations "
                    "for mobile NPU delegates, or verify delegate partition coverage on target hardware."
                ),
            )
        )

    memory_section: dict[str, Any] = {
        "estimate_kind": "static_mobile_lmk_waterline_not_measured_rss",
        "weight_bytes": weight_bytes,
        "weight_gib": round(weight_bytes / GIB_BYTES, 4),
        "kv_cache_bytes": kv_cache_bytes,
        "kv_cache_gib": round(kv_cache_bytes / GIB_BYTES, 4) if kv_cache_bytes is not None else None,
        "kv_formula": kv_formula_note,
        "runtime_scratch_bytes": runtime_scratch_bytes,
        "runtime_scratch_gib": round(runtime_scratch_bytes / GIB_BYTES, 4),
        "total_footprint_bytes": total_footprint_bytes,
        "total_footprint_gib": round(total_footprint_bytes / GIB_BYTES, 4),
        "safe_lmk_budget_bytes": safe_lmk_budget_bytes,
        "safe_lmk_budget_gib": profile.safe_lmk_budget_gb,
        "os_baseline_gb": profile.os_baseline_gb,
        "total_ram_gb": profile.total_ram_gb,
        "headroom_bytes": headroom_bytes,
        "headroom_gib": round(headroom_bytes / GIB_BYTES, 4),
        "utilization_ratio": utilization_ratio,
        "lmk_warning_ratio": LMK_WARNING_RATIO,
        "disclaimer": "Static pre-load memory waterline estimate from header/metadata — NOT measured Android RSS.",
    }

    bandwidth_section: dict[str, Any] = {
        "estimate_kind": "theoretical_lpddr_bandwidth_ceiling_not_live_benchmark",
        "memory_tech": profile.memory_tech,
        "peak_bandwidth_gbps": profile.peak_bandwidth_gbps,
        "sustained_bw_factor": profile.sustained_bw_factor,
        "effective_bandwidth_gbps": effective_bw_gbps,
        "bytes_per_token_weight_only": bytes_per_token_weight_only,
        "bytes_per_token_at_ctx": bytes_per_token_at_ctx,
        "decode_ceiling_weight_only_tps": decode_ceiling_weight_only_tps,
        "decode_ceiling_at_ctx_tps": decode_ceiling_at_ctx_tps,
        "min_tps": min_tps,
        "formula": "effective_bw_gbps / ((weight_bytes + kv_cache_bytes) / 1e9); weight_only = effective_bw_gbps / (weight_bytes / 1e9)",
        "disclaimer": (
            "Theoretical memory-bandwidth upper bound assuming 70% sustained LPDDR utilization — "
            "NOT a live hardware benchmark; real tok/s is lower under compute and thermal limits."
        ),
    }

    npu_section: dict[str, Any] = {
        "delegate_risk_level": "high" if high_triggers else ("medium" if med_triggers else "low"),
        "trigger_count": len(detected_triggers),
        "detected_triggers": detected_triggers,
    }

    return findings, memory_section, bandwidth_section, npu_section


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


def analyze_mobile_fit(
    raw_target: str | Path,
    *,
    device_profile: str = DEFAULT_MOBILE_PROFILE_NAME,
    ctx_len: int = 2048,
    kv_quant: str = "fp16",
    min_tps: float = 5.0,
    ram_gb: float | None = None,
    bandwidth_gbps: float | None = None,
    fail_on: str = "medium",
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> dict[str, Any]:
    """Run static Android LMK memory, LPDDR bandwidth, and NPU fallback gate on a model file."""
    t0 = time.perf_counter()

    if fail_on not in SEVERITY_RANK:
        raise UnableError(
            "E_INVALID_ARGS",
            f"Invalid --fail-on value `{fail_on}`; expected one of: high, medium, low.",
        )
    if not isinstance(ctx_len, int) or isinstance(ctx_len, bool) or ctx_len <= 0 or ctx_len > 10_000_000:
        raise UnableError("E_INVALID_ARGS", f"--ctx-len must be an integer in [1, 10000000], got {ctx_len}.")
    if kv_quant not in KV_QUANT_RATIOS:
        raise UnableError("E_INVALID_ARGS", f"Invalid --kv-quant `{kv_quant}`; expected fp16, q8_0, or q4_0.")
    if not math.isfinite(min_tps) or min_tps < 0 or min_tps > 10_000:
        raise UnableError("E_INVALID_ARGS", f"--min-tps must be a finite number in [0, 10000], got {min_tps}.")
    if max_header_bytes <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-header-bytes must be positive, got {max_header_bytes}.")
    if max_entries <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-entries must be positive, got {max_entries}.")

    profile = resolve_mobile_profile(device_profile, ram_gb=ram_gb, bandwidth_gbps=bandwidth_gbps)
    target_path, file_size = validate_regular_input_file(raw_target, label="model file")
    target_type = _detect_format(target_path)
    fingerprint = fingerprint_file_header(target_path)

    if target_type == "gguf":
        info = _inspect_gguf_for_mobile_fit(target_path, file_size, max_header_bytes=max_header_bytes)
        scope_status = "gguf_mobile_fit_static"
    elif target_type == "litertlm":
        info = _inspect_litertlm_for_mobile_fit(
            target_path,
            file_size,
            max_header_bytes=max_header_bytes,
            max_entries=max_entries,
        )
        scope_status = "litertlm_mobile_fit_static"
    else:
        info = _inspect_pte_for_mobile_fit(target_path, file_size, max_header_bytes=max_header_bytes)
        scope_status = "pte_mobile_fit_static"

    findings, memory_sec, bandwidth_sec, npu_sec = _evaluate_mobile_fit_rules(
        info,
        profile,
        ctx_len=ctx_len,
        kv_quant=kv_quant,
        min_tps=min_tps,
        fail_on=fail_on,
    )

    findings.sort(key=lambda f: (-SEVERITY_RANK[f.severity], f.rule_id, f.location, f.target_symbol))
    summary = _summarize_findings(findings)
    blocking = summary["blocking_count"] > 0
    exit_code = 1 if blocking else 0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    kv_num, kv_den = KV_QUANT_RATIOS[kv_quant]
    stats: dict[str, Any] = {
        "file_size_bytes": info["file_size_bytes"],
        "header_bytes_read": info["header_bytes_read"],
        "architecture": info.get("architecture"),
        "n_layers": info.get("n_layers"),
        "n_heads": info.get("n_heads"),
        "n_kv_heads": info.get("n_kv_heads"),
        "embedding_length": info.get("embedding_length"),
        "key_length": info.get("key_length"),
        "value_length": info.get("value_length"),
        "model_context_length": info.get("model_context_length"),
        "file_type_id": info.get("file_type_id"),
        "file_type_name": info.get("file_type_name"),
        "weight_dtype": info.get("weight_dtype"),
        "activation_dtype": info.get("activation_dtype"),
        "weight_source": info.get("weight_source"),
        "is_header_only_metadata_estimate": info.get("is_header_only_metadata_estimate", False),
        "quant_histogram": info.get("quant_histogram", {}),
        "expert_count": info.get("expert_count"),
        "rope_scaling_type": info.get("rope_scaling_type"),
    }
    if target_type == "gguf":
        stats["gguf_version"] = info.get("gguf_version")
        stats["tensor_count"] = info.get("tensor_count")
        stats["metadata_kv_count"] = info.get("metadata_kv_count")
        stats["alignment"] = info.get("alignment")
    else:
        stats["format_kind"] = info.get("format_kind")
        if "member_count" in info:
            stats["member_count"] = info["member_count"]

    scope_note = (
        "Static header/metadata analysis only (model weights never loaded into RAM). "
        "LMK memory waterlines and LPDDR decode ceilings are theoretical bounds, "
        "NOT measured device RSS or live hardware benchmarks."
    )

    report: dict[str, Any] = {
        "command": "mobile-fit",
        "ggufgate_version": __version__,
        "target": format_display_path(target_path),
        "target_type": target_type,
        "device_profile": profile.name,
        "device_profile_spec": profile.to_dict(),
        "parameters": {
            "ctx_len": ctx_len,
            "kv_quant": kv_quant,
            "kv_bytes_per_elem": round(kv_num / kv_den, 4),
            "min_tps": min_tps,
        },
        "scope_status": scope_status,
        "scope_note": scope_note,
        "status": "fail" if blocking else "pass",
        "exit_code": exit_code,
        "fail_on": fail_on,
        "elapsed_ms": elapsed_ms,
        "stats": stats,
        "memory": memory_sec,
        "bandwidth": bandwidth_sec,
        "npu_advisory": npu_sec,
        "summary": summary,
        "findings": [f.to_dict() for f in findings],
        "input_fingerprints": [fingerprint],
    }
    return redact_data(report, scrub_secret_tokens=True)
