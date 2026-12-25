"""Bounded, seek-based GGUF v2/v3 header, KV metadata, and tensor table parser.

NEVER loads multi-GB tensor weight payloads into RAM: reads only bounded headers,
metadata entries, and tensor info tables via seek()/bounded read().
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Any, BinaryIO

from ggufgate.errors import UnableError
from ggufgate.models import GGML_QUANT_TYPES, GgufParseResult, TensorInfo, UINT64_MAX
from ggufgate.safety import DEFAULT_MAX_HEADER_BYTES, format_display_path

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# Safety caps against absurd/malicious header integer-overflow values.
MAX_METADATA_KV_COUNT = 1_000_000
MAX_TENSOR_COUNT = 1_000_000
MAX_KEY_LENGTH_BYTES = 4 * 1024  # 4 KiB per metadata key / tensor name
MAX_STRING_VALUE_BYTES = 16 * 1024 * 1024  # 16 MiB per string value cap
MAX_RETAINED_STRING_BYTES = 512 * 1024  # Retain up to 512 KiB in memory for inspection
MAX_ARRAY_COUNT = 1_000_000
MAX_ARRAY_DEPTH = 4
MAX_TENSOR_DIMS = 8

# GGUF metadata value type IDs (ggml spec)
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_SPECS: dict[int, tuple[str, int]] = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<B", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}

_RETAINED_KEY_SUFFIXES = (
    ".context_length",
    ".embedding_length",
    ".block_count",
    ".feed_forward_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.sliding_window",
    ".expert_count",
    ".expert_used_count",
    ".rope.scaling.type",
    ".rope.scaling.factor",
    ".rope.scaling.original_context_length",
    ".rope.scaling.yarn_log_multiplier",
    ".rope.scaling.attn_factor",
    ".rope.freq_base",
    ".rope.dimension_count",
    ".description",
)
_RETAINED_KEYS = {
    "general.architecture",
    "general.alignment",
    "general.name",
    "general.file_type",
    "general.quantization_version",
    "general.size_label",
    "general.description",
    "tokenizer.chat_template",
    "tokenizer.ggml.model",
}


class _ParseAbort(Exception):
    """Internal control-flow signal when a corrupt/overflow header cannot safely continue."""


class _BoundedReader:
    """File-backed bounded reader that counts header bytes read and refuses runaway reads."""

    def __init__(self, handle: BinaryIO, file_size: int, max_header_bytes: int) -> None:
        self._handle = handle
        self.file_size = file_size
        self.max_header_bytes = max_header_bytes
        self.pos = 0
        self.bytes_read = 0

    def _charge(self, n: int) -> None:
        if n < 0:
            raise _ParseAbort("negative_read")
        if self.bytes_read + n > self.max_header_bytes:
            raise _ParseAbort("header_cap")

    def read_exact(self, n: int, result: GgufParseResult, context: str) -> bytes:
        if n < 0 or self.pos + n > self.file_size:
            result.structural_issues.append(
                (
                    "GG101",
                    "truncated_header",
                    context,
                    f"Unexpected EOF reading {n} bytes at offset {self.pos} (file_size={self.file_size}).",
                )
            )
            raise _ParseAbort("eof")
        if self.bytes_read + n > self.max_header_bytes:
            result.structural_issues.append(
                (
                    "GG102",
                    "header_size_cap",
                    context,
                    f"Header/metadata read exceeded --max-header-bytes ({self.max_header_bytes} bytes).",
                )
            )
            raise _ParseAbort("header_cap")
        data = self._handle.read(n)
        if len(data) != n:
            result.structural_issues.append(
                (
                    "GG101",
                    "truncated_header",
                    context,
                    f"Short read at offset {self.pos}: expected {n} bytes, got {len(data)}.",
                )
            )
            raise _ParseAbort("eof")
        self.pos += n
        self.bytes_read += n
        return data

    def skip_bounded(self, n: int, result: GgufParseResult, context: str) -> None:
        if n < 0 or self.pos + n > self.file_size:
            result.structural_issues.append(
                (
                    "GG102",
                    "length_past_eof",
                    context,
                    f"Declared length {n} bytes at offset {self.pos} extends past EOF ({self.file_size}).",
                )
            )
            raise _ParseAbort("length_eof")
        self._handle.seek(n, 1)
        self.pos += n

    def read_struct(self, fmt: str, result: GgufParseResult, context: str) -> Any:
        size = struct.calcsize(fmt)
        raw = self.read_exact(size, result, context)
        return struct.unpack(fmt, raw)[0]

    def read_gguf_string(
        self,
        result: GgufParseResult,
        context: str,
        *,
        max_len: int,
        retain: bool = True,
        max_retain: int = MAX_RETAINED_STRING_BYTES,
    ) -> str | None:
        length = int(self.read_struct("<Q", result, f"{context}.length"))
        if length > max_len:
            result.structural_issues.append(
                (
                    "GG102",
                    "string_length_overflow",
                    context,
                    f"String length {length} exceeds safety cap ({max_len} bytes) at offset {self.pos - 8}.",
                )
            )
            raise _ParseAbort("str_cap")
        if self.pos + length > self.file_size:
            result.structural_issues.append(
                (
                    "GG102",
                    "string_length_past_eof",
                    context,
                    f"String length {length} at offset {self.pos} extends past EOF ({self.file_size}).",
                )
            )
            raise _ParseAbort("str_eof")
        if not retain or length > max_retain:
            self.skip_bounded(length, result, context)
            return None
        raw = self.read_exact(length, result, context)
        return raw.decode("utf-8", errors="replace")


def _should_retain_key(key: str) -> bool:
    if key in _RETAINED_KEYS or key.startswith("tokenizer.chat_template"):
        return True
    return key.endswith(_RETAINED_KEY_SUFFIXES)


def _read_metadata_value(
    reader: _BoundedReader,
    vtype: int,
    result: GgufParseResult,
    key: str,
    *,
    retain: bool,
    depth: int = 0,
) -> Any:
    if vtype in _SCALAR_SPECS:
        fmt, _ = _SCALAR_SPECS[vtype]
        val = reader.read_struct(fmt, result, f"metadata[{key}]")
        if vtype == _TYPE_BOOL:
            if val not in (0, 1):
                result.structural_issues.append(
                    (
                        "GG101",
                        "invalid_bool_value",
                        f"metadata[{key}]",
                        f"GGUF BOOL value must be 0 or 1, got {val}.",
                    )
                )
            return bool(val)
        return val

    if vtype == _TYPE_STRING:
        return reader.read_gguf_string(
            result,
            f"metadata[{key}]",
            max_len=MAX_STRING_VALUE_BYTES,
            retain=retain,
        )

    if vtype == _TYPE_ARRAY:
        if depth >= MAX_ARRAY_DEPTH:
            result.structural_issues.append(
                (
                    "GG102",
                    "array_depth_overflow",
                    f"metadata[{key}]",
                    f"Nested GGUF array depth exceeded cap ({MAX_ARRAY_DEPTH}).",
                )
            )
            raise _ParseAbort("array_depth")
        elem_type = int(reader.read_struct("<I", result, f"metadata[{key}].elem_type"))
        count = int(reader.read_struct("<Q", result, f"metadata[{key}].count"))
        if count > MAX_ARRAY_COUNT:
            result.structural_issues.append(
                (
                    "GG102",
                    "array_count_overflow",
                    f"metadata[{key}]",
                    f"GGUF array count {count} exceeds safety cap ({MAX_ARRAY_COUNT}).",
                )
            )
            raise _ParseAbort("array_cap")

        if elem_type in _SCALAR_SPECS:
            _, elem_size = _SCALAR_SPECS[elem_type]
            total_bytes = count * elem_size
            if total_bytes > reader.file_size - reader.pos:
                result.structural_issues.append(
                    (
                        "GG102",
                        "array_length_past_eof",
                        f"metadata[{key}]",
                        f"Scalar array ({count} x {elem_size} B = {total_bytes} B) extends past EOF ({reader.file_size}).",
                    )
                )
                raise _ParseAbort("array_eof")
            reader.skip_bounded(total_bytes, result, f"metadata[{key}]")
            return f"<array:type={elem_type}:len={count}>"

        if elem_type == _TYPE_STRING or elem_type == _TYPE_ARRAY:
            # Guard against huge claimed count of minimal 8-byte elements.
            min_elem_bytes = 8 if elem_type == _TYPE_STRING else 12
            if count * min_elem_bytes > reader.file_size - reader.pos:
                result.structural_issues.append(
                    (
                        "GG102",
                        "array_count_past_eof",
                        f"metadata[{key}]",
                        f"Array count {count} requires at least {count * min_elem_bytes} B, exceeding remaining {reader.file_size - reader.pos} B.",
                    )
                )
                raise _ParseAbort("array_eof")
            for idx in range(count):
                _read_metadata_value(
                    reader,
                    elem_type,
                    result,
                    f"{key}[{idx}]",
                    retain=False,
                    depth=depth + 1,
                )
            return f"<array:type={elem_type}:len={count}>"

        result.structural_issues.append(
            (
                "GG101",
                "invalid_value_type",
                f"metadata[{key}]",
                f"Unknown GGUF array element value type ID: {elem_type}.",
            )
        )
        raise _ParseAbort("bad_vtype")

    result.structural_issues.append(
        (
            "GG101",
            "invalid_value_type",
            f"metadata[{key}]",
            f"Unknown GGUF metadata value type ID: {vtype}.",
        )
    )
    raise _ParseAbort("bad_vtype")


def _compute_tensor_bytes(dimensions: tuple[int, ...], quant_type: int) -> tuple[int | None, int | None, bool]:
    """Return (n_elements, expected_bytes, overflowed) using exact integer arithmetic."""
    if not dimensions:
        return 0, 0, False
    n_elements = 1
    for dim in dimensions:
        if dim == 0:
            return 0, 0, False
        if dim > UINT64_MAX:
            return None, None, True
        n_elements *= dim
        if n_elements > UINT64_MAX:
            return None, None, True

    spec = GGML_QUANT_TYPES.get(quant_type)
    if spec is None:
        return n_elements, None, False
    if spec.block_size == 1:
        expected = n_elements * spec.type_size_bytes
    else:
        blocks = math.ceil(n_elements / spec.block_size)
        expected = blocks * spec.type_size_bytes
    if expected > UINT64_MAX:
        return n_elements, None, True
    return n_elements, expected, False


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def parse_gguf_file(
    path: Path,
    file_size: int,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> GgufParseResult:
    """Parse a GGUF file's header, KV metadata, and tensor table using bounded seek/read only."""
    if max_header_bytes <= 0:
        raise UnableError("E_INVALID_ARGS", f"--max-header-bytes must be positive, got {max_header_bytes}.")

    try:
        handle = open(path, "rb")
    except OSError as exc:
        raise UnableError(
            "E_FILE_UNREADABLE",
            f"Cannot open model file {format_display_path(path)}: {exc}",
        ) from exc

    result = GgufParseResult(file_size_bytes=file_size, header_bytes_read=0, magic=b"")
    with handle:
        reader = _BoundedReader(handle, file_size=file_size, max_header_bytes=max_header_bytes)
        try:
            if file_size < 4:
                raw_short = reader.read_exact(file_size, result, "header.magic")
                result.magic = raw_short
                result.structural_issues.append(
                    (
                        "GG101",
                        "invalid_magic",
                        "header@0",
                        f"File too small ({file_size} B) to contain a GGUF magic header.",
                    )
                )
                return result

            magic = reader.read_exact(4, result, "header.magic")
            result.magic = magic
            if magic != GGUF_MAGIC:
                result.structural_issues.append(
                    (
                        "GG101",
                        "invalid_magic",
                        "header@0",
                        f"Expected GGUF magic b'GGUF', got {magic!r}.",
                    )
                )
                return result

            version = int(reader.read_struct("<I", result, "header.version"))
            result.version = version
            if version not in SUPPORTED_VERSIONS:
                result.structural_issues.append(
                    (
                        "GG101",
                        "unsupported_version",
                        "header@4",
                        f"Unsupported GGUF version {version}; only v2 and v3 are accepted (v1/corrupt rejected).",
                    )
                )
                return result

            tensor_count = int(reader.read_struct("<Q", result, "header.tensor_count"))
            kv_count = int(reader.read_struct("<Q", result, "header.metadata_kv_count"))
            result.tensor_count = tensor_count
            result.metadata_kv_count = kv_count

            if kv_count > MAX_METADATA_KV_COUNT:
                result.structural_issues.append(
                    (
                        "GG102",
                        "metadata_kv_count_overflow",
                        "header@16",
                        f"metadata_kv_count={kv_count} exceeds safety cap ({MAX_METADATA_KV_COUNT}).",
                    )
                )
                return result
            if tensor_count > MAX_TENSOR_COUNT:
                result.structural_issues.append(
                    (
                        "GG102",
                        "tensor_count_overflow",
                        "header@8",
                        f"tensor_count={tensor_count} exceeds safety cap ({MAX_TENSOR_COUNT}).",
                    )
                )
                return result

            # Each KV entry requires at least 12 bytes (u64 key_len + u32 vtype).
            if kv_count * 12 > file_size - reader.pos:
                result.structural_issues.append(
                    (
                        "GG102",
                        "metadata_kv_count_past_eof",
                        "header@16",
                        f"metadata_kv_count={kv_count} requires >= {kv_count * 12} B, exceeding remaining {file_size - reader.pos} B.",
                    )
                )
                return result

            seen_keys: set[str] = set()
            for kv_idx in range(kv_count):
                key = reader.read_gguf_string(
                    result,
                    f"metadata[{kv_idx}].key",
                    max_len=MAX_KEY_LENGTH_BYTES,
                    retain=True,
                    max_retain=MAX_KEY_LENGTH_BYTES,
                )
                assert key is not None
                if key in seen_keys:
                    result.duplicate_metadata_keys.append(key)
                else:
                    seen_keys.add(key)
                vtype = int(reader.read_struct("<I", result, f"metadata[{key}].type"))
                retain = _should_retain_key(key)
                val = _read_metadata_value(reader, vtype, result, key, retain=retain, depth=0)
                if retain and val is not None:
                    # Preserve first seen value for conflict consistency while duplicates are flagged by GG103.
                    if key not in result.metadata:
                        result.metadata[key] = val
                    if isinstance(val, str) and (
                        key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template.")
                    ):
                        result.chat_templates.append((key, val))

            # Each tensor info entry requires at least 24 bytes (u64 name_len + u32 n_dims + u32 type + u64 offset).
            if tensor_count * 24 > file_size - reader.pos:
                result.structural_issues.append(
                    (
                        "GG102",
                        "tensor_count_past_eof",
                        "header@8",
                        f"tensor_count={tensor_count} requires >= {tensor_count * 24} B, exceeding remaining {file_size - reader.pos} B.",
                    )
                )
                return result

            seen_tensors: set[str] = set()
            for t_idx in range(tensor_count):
                name = reader.read_gguf_string(
                    result,
                    f"tensor[{t_idx}].name",
                    max_len=MAX_KEY_LENGTH_BYTES,
                    retain=True,
                    max_retain=MAX_KEY_LENGTH_BYTES,
                )
                assert name is not None
                if name in seen_tensors:
                    result.duplicate_tensor_names.append(name)
                else:
                    seen_tensors.add(name)

                n_dims = int(reader.read_struct("<I", result, f"tensor[{name}].n_dims"))
                if n_dims > MAX_TENSOR_DIMS:
                    result.structural_issues.append(
                        (
                            "GG102",
                            "tensor_dims_overflow",
                            f"tensor[{name}]",
                            f"n_dimensions={n_dims} exceeds safety cap ({MAX_TENSOR_DIMS}).",
                        )
                    )
                    raise _ParseAbort("dims_cap")

                dims: list[int] = []
                for d_idx in range(n_dims):
                    dims.append(int(reader.read_struct("<Q", result, f"tensor[{name}].dim[{d_idx}]")))
                quant_type = int(reader.read_struct("<I", result, f"tensor[{name}].type"))
                offset = int(reader.read_struct("<Q", result, f"tensor[{name}].offset"))

                n_elements, expected_bytes, overflowed = _compute_tensor_bytes(tuple(dims), quant_type)
                if overflowed:
                    result.structural_issues.append(
                        (
                            "GG102",
                            "tensor_size_overflow",
                            f"tensor[{name}]",
                            f"Tensor dimension product/byte size overflows uint64: dims={tuple(dims)}, type={quant_type}.",
                        )
                    )

                result.tensors.append(
                    TensorInfo(
                        name=name,
                        dimensions=tuple(dims),
                        quant_type=quant_type,
                        offset=offset,
                        index=t_idx,
                        n_elements=n_elements,
                        expected_bytes=expected_bytes,
                    )
                )

            result.header_end_offset = reader.pos

            if "general.alignment" in result.metadata:
                raw_align = result.metadata["general.alignment"]
                result.alignment_explicit = True
                if isinstance(raw_align, bool) or not isinstance(raw_align, int) or raw_align <= 0:
                    result.alignment = 0
                    result.tensor_data_offset = None
                else:
                    result.alignment = raw_align
                    if _is_power_of_two(raw_align):
                        pad = (raw_align - (reader.pos % raw_align)) % raw_align
                        result.tensor_data_offset = reader.pos + pad
                    else:
                        result.tensor_data_offset = None
            else:
                result.alignment = 32
                result.alignment_explicit = False
                pad = (32 - (reader.pos % 32)) % 32
                result.tensor_data_offset = reader.pos + pad

        except _ParseAbort:
            result.header_end_offset = reader.pos
        finally:
            result.header_bytes_read = reader.bytes_read

    return result
