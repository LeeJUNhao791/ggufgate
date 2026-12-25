#!/usr/bin/env python3
"""Deterministically build tiny (<20 KB) synthetic fixtures for ggufgate demos and tests.

Creates:
  - examples/poisoned-q4.gguf: triggers GG102 (tensor offset EOF overflow),
    GG104 (general.alignment=32 misaligned for 16 KB mmap), and
    GG201 (__subclasses__ SSTI gadget in tokenizer.chat_template).
  - examples/clean-q4.gguf: valid GGUF v3 with general.alignment=16384,
    padded tensor_data_offset=16384, benign chat template, clean Q4_0 tensors,
    and edge-safe RAM/KV metadata (passes exit 0 on android-8gb-16k).
  - examples/mobile-3b-q4_k_m.gguf: tiny header-only synthetic GGUF v3 declaring
    3B-scale Q4_K_M tensor descriptors (~2.29 GB / 2.13 GiB) and 26-layer MHA metadata
    (triggers MF101 + MF201 on android-6gb-lpddr4x --ctx-len 8192).
  - examples/mobile-1.5b-q4_0.gguf: tiny header-only synthetic GGUF v3 declaring
    1.5B-scale Q4_0 GQA tensor descriptors (~1.00 GB / 0.93 GiB) that passes cleanly
    with exit 0 on android-6gb-lpddr4x --ctx-len 2048.
  - examples/mobile-npu-fallback.litertlm: tiny synthetic ZIP LiteRT-LM fixture
    declaring SELECT_TF_OPS, FlexMatMul, GATHER_ND, CUSTOM, dynamic_shape, and fp32
    activations (triggers MF301 NPU delegate silent CPU fallback advisories).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import zipfile

ROOT = Path(__file__).resolve().parent

_TYPE_UINT32 = 4
_TYPE_STRING = 8
_GGML_Q4_0 = 2
_GGML_Q4_K = 12
_GGML_Q6_K = 14
_FTYPE_MOSTLY_Q4_0 = 2
_FTYPE_MOSTLY_Q4_K_M = 15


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


def build_mobile_3b_q4_k_m() -> bytes:
    """Header-only synthetic 3B Q4_K_M GGUF (~2.29 GB declared weights, ~1 KB on disk)."""
    kv_entries = [
        _pack_kv_str("general.architecture", "llama"),
        _pack_kv_str("general.name", "synthetic-3b-q4_k_m"),
        _pack_kv_u32("general.file_type", _FTYPE_MOSTLY_Q4_K_M),
        _pack_kv_u32("general.alignment", 16384),
        _pack_kv_u32("llama.context_length", 8192),
        _pack_kv_u32("llama.embedding_length", 3200),
        _pack_kv_u32("llama.block_count", 26),
        _pack_kv_u32("llama.attention.head_count", 32),
        _pack_kv_u32("llama.attention.head_count_kv", 32),
        _pack_kv_u32("llama.attention.key_length", 100),
        _pack_kv_u32("llama.attention.value_length", 100),
    ]
    # Exact tensor bytes from GGML block math:
    # token_embd (Q4_K): 57,600,000 B; blk.attn (Q4_K): 599,040,000 B;
    # blk.ffn (Q4_K): 1,545,523,200 B; output (Q6_K): 84,000,000 B -> total 2,286,163,200 B (2.29 GB / 2.13 GiB).
    tensors = [
        _pack_tensor_info("token_embd.weight", (3200, 32000), _GGML_Q4_K, 0),
        _pack_tensor_info("blk.attn.weight", (26, 4, 3200, 3200), _GGML_Q4_K, 57_600_000),
        _pack_tensor_info("blk.ffn.weight", (26, 3, 3200, 11008), _GGML_Q4_K, 656_640_000),
        _pack_tensor_info("output.weight", (3200, 32000), _GGML_Q6_K, 2_202_163_200),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries))
    body = header + b"".join(kv_entries) + b"".join(tensors)
    return body + _align_pad(body, 32)


def build_mobile_1_5b_q4_0() -> bytes:
    """Header-only synthetic 1.5B Q4_0 GQA GGUF (~1.00 GB declared weights, ~1 KB on disk)."""
    kv_entries = [
        _pack_kv_str("general.architecture", "qwen2"),
        _pack_kv_str("general.name", "synthetic-1.5b-q4_0"),
        _pack_kv_u32("general.file_type", _FTYPE_MOSTLY_Q4_0),
        _pack_kv_u32("general.alignment", 16384),
        _pack_kv_u32("qwen2.context_length", 4096),
        _pack_kv_u32("qwen2.embedding_length", 1536),
        _pack_kv_u32("qwen2.block_count", 28),
        _pack_kv_u32("qwen2.attention.head_count", 12),
        _pack_kv_u32("qwen2.attention.head_count_kv", 2),
        _pack_kv_u32("qwen2.attention.key_length", 128),
        _pack_kv_u32("qwen2.attention.value_length", 128),
    ]
    # Exact Q4_0 block bytes: 131,272,704 + 86,704,128 + 650,280,960 + 131,272,704 = 999,530,496 B (1.00 GB / 0.93 GiB).
    tensors = [
        _pack_tensor_info("token_embd.weight", (1536, 151936), _GGML_Q4_0, 0),
        _pack_tensor_info("blk.attn.weight", (28, 1536, 3584), _GGML_Q4_0, 131_272_704),
        _pack_tensor_info("blk.ffn.weight", (28, 3, 1536, 8960), _GGML_Q4_0, 217_976_832),
        _pack_tensor_info("output.weight", (1536, 151936), _GGML_Q4_0, 868_257_792),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries))
    body = header + b"".join(kv_entries) + b"".join(tensors)
    return body + _align_pad(body, 32)


def write_mobile_npu_fallback_litertlm(dest: Path) -> int:
    """Create a deterministic tiny ZIP .litertlm fixture declaring NPU delegate fallback triggers."""
    metadata = {
        "architecture": "gemma2",
        "model_size_bytes": 1_500_000_000,
        "num_hidden_layers": 26,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "hidden_size": 2304,
        "head_dim": 256,
        "max_position_embeddings": 4096,
        "weight_dtype": "int4",
        "activation_dtype": "fp32",
        "dynamic_shape": True,
        "ops": ["FULLY_CONNECTED", "SELECT_TF_OPS", "GATHER_ND", "CUSTOM"],
    }
    meta_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tflite_stub = b"TFL3\x00\x00\x00\x00FlexMatMul\x00SELECT_TF_OPS\x00GATHER_ND\x00"

    fixed_dt = (2026, 12, 25, 0, 0, 0)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zf:
        z1 = zipfile.ZipInfo("model.tflite", date_time=fixed_dt)
        zf.writestr(z1, tflite_stub)
        z2 = zipfile.ZipInfo("metadata.json", date_time=fixed_dt)
        zf.writestr(z2, meta_bytes)
    return dest.stat().st_size


def _write_if_changed(path: Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() == data:
        return
    path.write_bytes(data)


def main() -> int:
    poisoned_path = ROOT / "poisoned-q4.gguf"
    clean_path = ROOT / "clean-q4.gguf"
    heavy_3b_path = ROOT / "mobile-3b-q4_k_m.gguf"
    fit_1_5b_path = ROOT / "mobile-1.5b-q4_0.gguf"
    npu_fallback_path = ROOT / "mobile-npu-fallback.litertlm"

    poisoned = build_poisoned_q4()
    clean = build_clean_q4()
    heavy_3b = build_mobile_3b_q4_k_m()
    fit_1_5b = build_mobile_1_5b_q4_0()

    _write_if_changed(poisoned_path, poisoned)
    _write_if_changed(clean_path, clean)
    _write_if_changed(heavy_3b_path, heavy_3b)
    _write_if_changed(fit_1_5b_path, fit_1_5b)
    npu_size = write_mobile_npu_fallback_litertlm(npu_fallback_path)

    print(f"Built {poisoned_path.name}: {len(poisoned)} bytes")
    print(f"Built {clean_path.name}: {len(clean)} bytes")
    print(f"Built {heavy_3b_path.name}: {len(heavy_3b)} bytes")
    print(f"Built {fit_1_5b_path.name}: {len(fit_1_5b)} bytes")
    print(f"Built {npu_fallback_path.name}: {npu_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
