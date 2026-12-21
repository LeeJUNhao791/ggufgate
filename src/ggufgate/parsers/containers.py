"""Fail-closed bounded container sanity parsers for .pte (ExecuTorch) and .litertlm (LiteRT-LM)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any
import zipfile

from ggufgate.errors import UnableError
from ggufgate.models import ANDROID_16K_PAGE_BYTES, ContainerParseResult, TargetProfile
from ggufgate.safety import (
    DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_HEADER_BYTES,
    MAX_TOTAL_EXTRACTED_FLOOR_BYTES,
    format_display_path,
    read_zip_member_bounded,
    validate_zip_archive_entries,
)

EXECUTORCH_MAGIC = b"ET12"
EXECUTORCH_EXT_HEADER_MAGIC = b"eh00"
LITERTLM_MAGIC = b"LITERTLM"
ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")

_META_JSON_SUFFIXES = (".json",)
_META_JINJA_SUFFIXES = (".jinja", ".jinja2", ".j2")
_MAX_JSON_MEMBER_BYTES = 8 * 1024 * 1024


def _extract_templates_from_json(obj: Any, prefix: str, out: list[tuple[str, str]], depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, str) and ("chat_template" in str(k).lower()):
                out.append((key_path, v))
            elif isinstance(v, dict) and str(k).lower() == "chat_template":
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, str):
                        out.append((f"{key_path}.{sub_k}", sub_v))
            elif isinstance(v, (dict, list)):
                _extract_templates_from_json(v, key_path, out, depth=depth + 1)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:64]):
            if isinstance(item, dict):
                _extract_templates_from_json(item, f"{prefix}[{idx}]", out, depth=depth + 1)


def parse_pte_file(
    path: Path,
    file_size: int,
    profile: TargetProfile,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> ContainerParseResult:
    """Basic fail-closed ExecuTorch .pte FlatBuffer / extended-header sanity check (bounded read)."""
    read_len = min(file_size, max(64, min(max_header_bytes, 64 * 1024)))
    try:
        with open(path, "rb") as handle:
            head = handle.read(read_len)
    except OSError as exc:
        raise UnableError(
            "E_FILE_UNREADABLE",
            f"Cannot read ExecuTorch file {format_display_path(path)}: {exc}",
        ) from exc

    res = ContainerParseResult(
        format_kind="pte",
        file_size_bytes=file_size,
        header_bytes_read=len(head),
    )

    if len(head) < 8:
        res.issues.append(
            (
                "GG303",
                "pte_truncated_header",
                "high",
                "pte@0",
                f"ExecuTorch .pte file too small ({file_size} B < 8 B minimum header).",
            )
        )
        return res

    root_offset = struct.unpack_from("<I", head, 0)[0]
    file_id = head[4:8]
    if file_id != EXECUTORCH_MAGIC:
        res.issues.append(
            (
                "GG303",
                "pte_invalid_magic",
                "high",
                "pte@4",
                f"Expected ExecuTorch FlatBuffer identifier b'ET12' at offset 4, got {file_id!r}.",
            )
        )
        return res

    if root_offset < 8 or root_offset >= file_size:
        res.issues.append(
            (
                "GG303",
                "pte_invalid_root_offset",
                "high",
                "pte@0",
                f"ExecuTorch FlatBuffer root offset {root_offset} is outside valid bounds [8, {file_size}).",
            )
        )

    # Optional ExecuTorch extended header (`eh00`) at offset 8
    if len(head) >= 16 and head[8:12] == EXECUTORCH_EXT_HEADER_MAGIC:
        eh_len = struct.unpack_from("<I", head, 12)[0]
        if eh_len < 24 or 8 + eh_len > file_size or len(head) < min(8 + eh_len, 40):
            res.issues.append(
                (
                    "GG303",
                    "pte_invalid_ext_header",
                    "high",
                    "pte@8",
                    f"ExecuTorch extended header `eh00` length {eh_len} is invalid or extends past EOF ({file_size}).",
                )
            )
            return res

        if len(head) >= 32:
            program_size = struct.unpack_from("<Q", head, 16)[0]
            segment_base_offset = struct.unpack_from("<Q", head, 24)[0]
            res.alignment_offset = int(segment_base_offset)
            if program_size == 0 or program_size > file_size:
                res.issues.append(
                    (
                        "GG303",
                        "pte_program_size_overflow",
                        "high",
                        "pte@16",
                        f"ExecuTorch `program_size` ({program_size} B) exceeds EOF ({file_size} B) or is zero.",
                    )
                )
            if segment_base_offset > file_size:
                res.issues.append(
                    (
                        "GG303",
                        "pte_segment_offset_past_eof",
                        "high",
                        "pte@24",
                        f"ExecuTorch `segment_base_offset` ({segment_base_offset} B) exceeds EOF ({file_size} B).",
                    )
                )
            elif segment_base_offset > 0 and profile.require_16k_mmap and (segment_base_offset % ANDROID_16K_PAGE_BYTES != 0):
                res.issues.append(
                    (
                        "GG303",
                        "pte_segment_unaligned_16k",
                        "medium",
                        "pte@24",
                        f"ExecuTorch `segment_base_offset` ({segment_base_offset} B) is not 16 KB (16384 B) aligned "
                        f"for profile `{profile.name}`.",
                    )
                )
            if len(head) >= 40 and eh_len >= 32:
                segment_data_size = struct.unpack_from("<Q", head, 32)[0]
                if segment_base_offset + segment_data_size > file_size:
                    res.issues.append(
                        (
                            "GG303",
                            "pte_segment_data_past_eof",
                            "high",
                            "pte@32",
                            f"ExecuTorch segment range [{segment_base_offset}, {segment_base_offset + segment_data_size}) "
                            f"exceeds EOF ({file_size} B).",
                        )
                    )

    return res


def _parse_litertlm_zip(
    path: Path,
    file_size: int,
    *,
    max_header_bytes: int,
    max_entries: int,
) -> ContainerParseResult:
    res = ContainerParseResult(
        format_kind="litertlm_zip",
        file_size_bytes=file_size,
        header_bytes_read=0,
    )
    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as exc:
        res.issues.append(
            (
                "GG303",
                "litertlm_corrupt_zip",
                "high",
                "litertlm@0",
                f"Corrupt LiteRT-LM ZIP container: {exc}",
            )
        )
        return res

    with zf:
        # Strict exit-2 guards for zip-slip, duplicate/colliding entries, symlinks, encrypted entries, zip bombs.
        entries = validate_zip_archive_entries(zf, max_entries=max_entries, archive_label=path.name)
        res.member_count = sum(1 for info, _ in entries if not info.is_dir())
        if res.member_count == 0:
            res.issues.append(
                (
                    "GG303",
                    "litertlm_empty_container",
                    "high",
                    "litertlm@zip",
                    "LiteRT-LM ZIP container contains zero file entries.",
                )
            )
            return res

        has_model_payload = False
        cumulative = 0
        max_total = max(MAX_TOTAL_EXTRACTED_FLOOR_BYTES, min(max_header_bytes, 64 * 1024 * 1024))
        for info, norm in entries:
            if info.is_dir():
                continue
            low = norm.lower()
            if low.endswith((".tflite", ".litert", ".bin", ".weights", ".task")) or "model" in low:
                has_model_payload = True

            is_json_meta = low.endswith(_META_JSON_SUFFIXES) and any(
                tok in low for tok in ("tokenizer", "metadata", "config", "manifest")
            )
            is_jinja = low.endswith(_META_JINJA_SUFFIXES) or low.endswith("chat_template")
            if not (is_json_meta or is_jinja):
                continue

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
            res.header_bytes_read = cumulative
            text = raw.decode("utf-8", errors="replace")

            if is_jinja:
                res.chat_templates.append((f"{norm}", text))
            elif is_json_meta:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    res.issues.append(
                        (
                            "GG303",
                            "litertlm_invalid_json",
                            "medium",
                            norm,
                            f"Malformed JSON metadata inside LiteRT-LM member `{norm}`: {exc.msg}.",
                        )
                    )
                    continue
                extracted: list[tuple[str, str]] = []
                _extract_templates_from_json(parsed, norm, extracted)
                res.chat_templates.extend(extracted)

        if not has_model_payload:
            res.issues.append(
                (
                    "GG303",
                    "litertlm_missing_payload",
                    "medium",
                    "litertlm@zip",
                    "LiteRT-LM ZIP container does not declare a model payload entry (.tflite/.bin/model*).",
                )
            )

    return res


def _parse_litertlm_binary(
    path: Path,
    file_size: int,
    head: bytes,
    profile: TargetProfile,
    *,
    max_header_bytes: int,
) -> ContainerParseResult:
    res = ContainerParseResult(
        format_kind="litertlm_bin",
        file_size_bytes=file_size,
        header_bytes_read=len(head),
    )
    if len(head) < 24:
        res.issues.append(
            (
                "GG303",
                "litertlm_truncated_header",
                "high",
                "litertlm@0",
                f"LiteRT-LM binary header truncated ({file_size} B < 24 B minimum).",
            )
        )
        return res

    major_ver = struct.unpack_from("<I", head, 8)[0]
    minor_ver = struct.unpack_from("<I", head, 12)[0]
    meta_offset = struct.unpack_from("<Q", head, 16)[0]
    if major_ver == 0 or major_ver > 10:
        res.issues.append(
            (
                "GG303",
                "litertlm_unexpected_version",
                "medium",
                "litertlm@8",
                f"Unexpected LiteRT-LM container version {major_ver}.{minor_ver}.",
            )
        )
    if meta_offset >= file_size:
        res.issues.append(
            (
                "GG303",
                "litertlm_metadata_past_eof",
                "high",
                "litertlm@16",
                f"LiteRT-LM metadata offset ({meta_offset} B) exceeds EOF ({file_size} B).",
            )
        )
        return res

    res.alignment_offset = int(meta_offset)
    if meta_offset > 0 and profile.require_16k_mmap and (meta_offset % ANDROID_16K_PAGE_BYTES != 0):
        res.issues.append(
            (
                "GG303",
                "litertlm_unaligned_16k",
                "medium",
                "litertlm@16",
                f"LiteRT-LM section offset ({meta_offset} B) is not 16 KB (16384 B) aligned "
                f"for profile `{profile.name}`.",
            )
        )

    if len(head) >= 32:
        meta_size = struct.unpack_from("<Q", head, 24)[0]
        if meta_size > 0:
            if meta_offset + meta_size > file_size:
                res.issues.append(
                    (
                        "GG303",
                        "litertlm_metadata_range_past_eof",
                        "high",
                        "litertlm@24",
                        f"LiteRT-LM metadata range [{meta_offset}, {meta_offset + meta_size}) exceeds EOF ({file_size} B).",
                    )
                )
            elif meta_size <= min(_MAX_JSON_MEMBER_BYTES, max_header_bytes):
                try:
                    with open(path, "rb") as handle:
                        handle.seek(meta_offset)
                        blob = handle.read(meta_size)
                    res.header_bytes_read += len(blob)
                    text = blob.decode("utf-8", errors="ignore").strip()
                    if text.startswith("{"):
                        parsed = json.loads(text)
                        extracted: list[tuple[str, str]] = []
                        _extract_templates_from_json(parsed, "litertlm.metadata", extracted)
                        res.chat_templates.extend(extracted)
                except (OSError, json.JSONDecodeError):
                    pass

    return res


def parse_litertlm_file(
    path: Path,
    file_size: int,
    profile: TargetProfile,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> ContainerParseResult:
    """Validate a .litertlm container (ZIP or `LITERTLM` binary format) with bounded reads."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(min(file_size, 64))
    except OSError as exc:
        raise UnableError(
            "E_FILE_UNREADABLE",
            f"Cannot read LiteRT-LM file {format_display_path(path)}: {exc}",
        ) from exc

    if head[:4] in ZIP_MAGICS:
        return _parse_litertlm_zip(
            path,
            file_size,
            max_header_bytes=max_header_bytes,
            max_entries=max_entries,
        )
    if head[:8] == LITERTLM_MAGIC:
        return _parse_litertlm_binary(
            path,
            file_size,
            head,
            profile,
            max_header_bytes=max_header_bytes,
        )

    res = ContainerParseResult(
        format_kind="unknown",
        file_size_bytes=file_size,
        header_bytes_read=len(head),
    )
    res.issues.append(
        (
            "GG303",
            "litertlm_invalid_magic",
            "high",
            "litertlm@0",
            f"Unrecognized .litertlm header magic {head[:8]!r}; expected ZIP (`PK..`) or `LITERTLM`.",
        )
    )
    return res
