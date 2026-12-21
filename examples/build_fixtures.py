#!/usr/bin/env python3
"""Deterministically build tiny (<100 KB) synthetic GGUF fixtures for ggufgate demos and tests.

Creates:
  - examples/poisoned-q4.gguf: triggers GG102 (tensor offset EOF overflow),
    GG104 (general.alignment=32 misaligned for 16 KB mmap), and
    GG201 (__subclasses__ SSTI gadget in tokenizer.chat_template).
  - examples/clean-q4.gguf: valid GGUF v3 with general.alignment=16384,
    padded tensor_data_offset=16384, benign chat template, clean Q4_0 tensors,
    and edge-safe RAM/KV metadata (passes exit 0 on android-8gb-16k).
"""

from __future__ import annotations

from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent

_TYPE_UINT32 = 4
_TYPE_STRING = 8
_GGML_Q4_0 = 2


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_str(key: str, val: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", _TYPE_STRING) + _pack_string(val)


def _pack_kv_u32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<I", _TYPE_UINT32) + struct.pack("<I", val)


def _pack_tensor_info(name: str, dims: tuple[int, ...], quant_type: int, offset: int) -> bytes:
    out = _pack_string(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    out += struct.pack("<IQ", quant_type, offset)
    return out


def _align_pad(buf: bytes, alignment: int) -> bytes:
    rem = len(buf) % alignment
    return b"" if rem == 0 else (b"\x00" * (alignment - rem))


def build_poisoned_q4() -> bytes:
    kv_entries = [
        _pack_kv_str("general.architecture", "llama"),
        _pack_kv_str("general.name", "synthetic-poisoned-q4"),
        _pack_kv_u32("general.alignment", 32),
        _pack_kv_u32("llama.context_length", 2048),
        _pack_kv_u32("llama.embedding_length", 512),
        _pack_kv_u32("llama.block_count", 4),
        _pack_kv_u32("llama.attention.head_count", 8),
        _pack_kv_u32("llama.attention.head_count_kv", 4),
        _pack_kv_str(
            "tokenizer.chat_template",
            "{% for m in messages %}{{ m['content'] }}{% endfor %}{{ ''.__class__.__mro__[1].__subclasses__() }}",
        ),
    ]
    # 64 * 16 = 1024 elems -> Q4_0 (32 elems / 18 B) = 576 B; offset 65536 overflows EOF.
    tensors = [
        _pack_tensor_info("blk.0.attn_q.weight", (64, 16), _GGML_Q4_0, 65536),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries))
    body = header + b"".join(kv_entries) + b"".join(tensors)
    padded = body + _align_pad(body, 32)
    # Append small synthetic weight slice so file looks non-trivial yet stays < 4 KB.
    return padded + (b"\x11" * 576)


def build_clean_q4() -> bytes:
    alignment = 16384
    kv_entries = [
        _pack_kv_str("general.architecture", "llama"),
        _pack_kv_str("general.name", "synthetic-clean-q4"),
        _pack_kv_u32("general.alignment", alignment),
        _pack_kv_u32("llama.context_length", 2048),
        _pack_kv_u32("llama.embedding_length", 512),
        _pack_kv_u32("llama.block_count", 4),
        _pack_kv_u32("llama.attention.head_count", 8),
        _pack_kv_u32("llama.attention.head_count_kv", 4),
        _pack_kv_str(
            "tokenizer.chat_template",
            "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endfor %}",
        ),
    ]
    # Two valid non-overlapping Q4_0 tensors (576 B each = 1152 B total).
    tensors = [
        _pack_tensor_info("token_embd.weight", (64, 16), _GGML_Q4_0, 0),
        _pack_tensor_info("blk.0.attn_q.weight", (64, 16), _GGML_Q4_0, 576),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries))
    body = header + b"".join(kv_entries) + b"".join(tensors)
    padded = body + _align_pad(body, alignment)
    payload = (b"\x22" * 576) + (b"\x33" * 576)
    return padded + payload


def main() -> int:
    poisoned_path = ROOT / "poisoned-q4.gguf"
    clean_path = ROOT / "clean-q4.gguf"

    poisoned = build_poisoned_q4()
    clean = build_clean_q4()

    poisoned_path.write_bytes(poisoned)
    clean_path.write_bytes(clean)

    print(f"Built {poisoned_path.name}: {len(poisoned)} bytes")
    print(f"Built {clean_path.name}: {len(clean)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
