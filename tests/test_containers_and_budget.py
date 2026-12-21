"""Tests for GG3xx quantization rules, static RAM budget, and .pte / .litertlm containers."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from ggufgate.errors import UnableError
from ggufgate.scanner import scan_target


def _pstr(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pkv_u32(k: str, v: int) -> bytes:
    return _pstr(k) + struct.pack("<II", 4, v)


def _pkv_str(k: str, v: str) -> bytes:
    return _pstr(k) + struct.pack("<I", 8) + _pstr(v)


def _ptensor(name: str, dims: tuple[int, ...], qtype: int, offset: int) -> bytes:
    out = _pstr(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    out += struct.pack("<IQ", qtype, offset)
    return out


class TestContainersAndBudget(unittest.TestCase):
    def test_unknown_and_mobile_heavy_quant_types_flag_gg301(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Unknown enum ID 999
            p1 = Path(tmp) / "unk.gguf"
            kv = _pkv_u32("general.alignment", 16384)
            hdr = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + kv + _ptensor("t0", (32,), 999, 0)
            p1.write_bytes(hdr + (b"\x00" * (16384 - len(hdr))))
            rep1 = scan_target(p1, profile_name="android-8gb-16k")
            self.assertEqual(rep1["exit_code"], 1)
            self.assertIn("unknown_quant_type", {f["rule_name"] for f in rep1["findings"]})

            # F32-only weights under mobile profile trigger GG301 mobile_heavy_quant_type
            p2 = Path(tmp) / "f32.gguf"
            hdr2 = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + kv + _ptensor("t0", (32,), 0, 0)
            p2.write_bytes(hdr2 + (b"\x00" * (16384 - len(hdr2))) + (b"\x00" * 128))
            rep2 = scan_target(p2, profile_name="android-8gb-16k")
            self.assertEqual(rep2["exit_code"], 1)
            self.assertIn("mobile_heavy_quant_type", {f["rule_name"] for f in rep2["findings"]})

    def test_static_ram_kv_budget_flags_gg302_without_claiming_rss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "huge_kv_model.gguf"
            # 32 layers * 32768 ctx * 8 kv_heads * 128 head_dim * 4 bytes (K+V FP16) = 4 GiB KV cache
            kv = (
                _pkv_str("general.architecture", "llama")
                + _pkv_u32("general.alignment", 16384)
                + _pkv_u32("llama.context_length", 32768)
                + _pkv_u32("llama.embedding_length", 4096)
                + _pkv_u32("llama.block_count", 32)
                + _pkv_u32("llama.attention.head_count", 32)
                + _pkv_u32("llama.attention.head_count_kv", 8)
            )
            hdr = struct.pack("<4sIQQ", b"GGUF", 3, 0, 7) + kv
            p.write_bytes(hdr + (b"\x00" * (16384 - len(hdr))))

            rep_mobile = scan_target(p, profile_name="android-6gb-16k")
            self.assertEqual(rep_mobile["exit_code"], 1)
            self.assertIn("GG302", rep_mobile["summary"]["counts_by_rule"])
            self.assertEqual(rep_mobile["budget"]["estimate_kind"], "static_estimate_not_measured_rss")
            self.assertIn("NOT measured device RSS", rep_mobile["budget"]["kv_assumption"])

            rep_desk = scan_target(p, profile_name="desktop-16gb")
            self.assertEqual(rep_desk["exit_code"], 0)

    def test_pte_clean_vs_invalid_magic_and_unaligned_segment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Clean .pte with ET12 magic and eh00 extended header aligned to 16384
            good = Path(tmp) / "good.pte"
            eh = struct.pack("<I4s4sIQQQ", 64, b"ET12", b"eh00", 32, 4096, 16384, 512)
            good.write_bytes(eh + (b"\x00" * (16384 + 512 - len(eh))))
            rep_good = scan_target(good, profile_name="android-8gb-16k")
            self.assertEqual(rep_good["exit_code"], 0, rep_good["findings"])

            # Bad magic
            bad = Path(tmp) / "bad.pte"
            bad.write_bytes(struct.pack("<I4s", 16, b"NOPE") + b"\x00" * 32)
            rep_bad = scan_target(bad)
            self.assertEqual(rep_bad["exit_code"], 1)
            self.assertIn("GG303", rep_bad["summary"]["counts_by_rule"])

            # Unaligned segment_base_offset (4096 instead of 16384)
            unaligned = Path(tmp) / "unaligned.pte"
            eh_u = struct.pack("<I4s4sIQQQ", 64, b"ET12", b"eh00", 32, 4096, 4096, 256)
            unaligned.write_bytes(eh_u + (b"\x00" * (4096 + 256 - len(eh_u))))
            rep_u = scan_target(unaligned, profile_name="android-8gb-16k")
            self.assertEqual(rep_u["exit_code"], 1)
            self.assertIn("pte_segment_unaligned_16k", {f["rule_name"] for f in rep_u["findings"]})

    def test_litertlm_zip_clean_and_poisoned_template_and_binary_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Clean ZIP .litertlm
            clean_zip = Path(tmp) / "clean.litertlm"
            with zipfile.ZipFile(clean_zip, "w") as zf:
                zf.writestr("model.tflite", b"TFL3" + b"\x00" * 64)
                zf.writestr(
                    "tokenizer_config.json",
                    json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
                )
            rep_clean = scan_target(clean_zip)
            self.assertEqual(rep_clean["exit_code"], 0, rep_clean["findings"])

            # Poisoned ZIP .litertlm triggering GG201
            bad_zip = Path(tmp) / "bad.litertlm"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("model.tflite", b"TFL3" + b"\x00" * 64)
                zf.writestr(
                    "tokenizer_config.json",
                    json.dumps({"chat_template": "{{ ''.__class__.__subclasses__() }}"}),
                )
            rep_bad = scan_target(bad_zip)
            self.assertEqual(rep_bad["exit_code"], 1)
            self.assertIn("GG201", rep_bad["summary"]["counts_by_rule"])

            # Encrypted ZIP .litertlm must fail closed with exit 2 (UnableError)
            enc_zip = Path(tmp) / "enc.litertlm"
            with zipfile.ZipFile(enc_zip, "w") as zf:
                zf.writestr("model.tflite", b"TFL3")
            raw = bytearray(enc_zip.read_bytes())
            raw[6] |= 0x01
            cd_pos = raw.find(b"PK\x01\x02")
            raw[cd_pos + 8] |= 0x01
            enc_zip.write_bytes(bytes(raw))
            with self.assertRaises(UnableError) as ctx:
                scan_target(enc_zip)
            self.assertEqual(ctx.exception.code, "E_ZIP_ENCRYPTED")

            # Valid LITERTLM binary container with aligned embedded metadata JSON
            bin_path = Path(tmp) / "clean_bin.litertlm"
            meta = json.dumps({"chat_template": "{{ messages[0]['content'] }}"}).encode("utf-8")
            hdr = struct.pack("<8sIIQQ", b"LITERTLM", 1, 0, 16384, len(meta))
            bin_path.write_bytes(hdr + (b"\x00" * (16384 - len(hdr))) + meta)
            rep_bin = scan_target(bin_path, profile_name="android-8gb-16k")
            self.assertEqual(rep_bin["exit_code"], 0, rep_bin["findings"])

            # Corrupt magic
            bad_bin = Path(tmp) / "corrupt.litertlm"
            bad_bin.write_bytes(b"JUNKDATA" + b"\x00" * 32)
            rep_corrupt = scan_target(bad_bin)
            self.assertEqual(rep_corrupt["exit_code"], 1)
            self.assertIn("GG303", rep_corrupt["summary"]["counts_by_rule"])


if __name__ == "__main__":
    unittest.main()
