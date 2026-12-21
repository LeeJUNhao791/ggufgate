"""Tests for GG1xx GGUF v2/v3 header parsing, overflow guards, duplicates, and 16 KB mmap alignment."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest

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


class TestGgufParserRules(unittest.TestCase):
    def _scan_bytes(self, name: str, data: bytes, profile: str = "android-8gb-16k", fail_on: str = "medium") -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / name
            p.write_bytes(data)
            return scan_target(p, profile_name=profile, fail_on=fail_on)

    def test_rejects_bad_magic_and_version_1(self) -> None:
        rep_bad = self._scan_bytes("bad.gguf", b"NOPE\x03\x00\x00\x00" + b"\x00" * 16)
        self.assertEqual(rep_bad["exit_code"], 1)
        self.assertIn("GG101", rep_bad["summary"]["counts_by_rule"])

        rep_v1 = self._scan_bytes("v1.gguf", struct.pack("<4sIQQ", b"GGUF", 1, 0, 0))
        self.assertEqual(rep_v1["exit_code"], 1)
        self.assertIn("GG101", rep_v1["summary"]["counts_by_rule"])

    def test_supports_gguf_v2_clean_and_flags_truncated_header(self) -> None:
        align = 16384
        kv = _pkv_u32("general.alignment", align)
        hdr = struct.pack("<4sIQQ", b"GGUF", 2, 0, 1) + kv
        padded = hdr + (b"\x00" * (align - len(hdr)))
        rep_v2 = self._scan_bytes("v2.gguf", padded)
        self.assertEqual(rep_v2["exit_code"], 0, rep_v2["findings"])

        # Header claiming tensor_count=1 with only 2 trailing bytes flags GG102 (count past EOF).
        rep_cnt_trunc = self._scan_bytes("trunc_cnt.gguf", struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + b"\x05\x00")
        self.assertEqual(rep_cnt_trunc["exit_code"], 1)
        self.assertIn("GG102", rep_cnt_trunc["summary"]["counts_by_rule"])

        # Mid-header truncation (<24 bytes) flags GG101 truncated_header.
        rep_trunc = self._scan_bytes("trunc.gguf", b"GGUF\x03\x00\x00\x00\x00\x00")
        self.assertEqual(rep_trunc["exit_code"], 1)
        self.assertIn("GG101", rep_trunc["summary"]["counts_by_rule"])

    def test_catches_absurd_counts_and_string_length_overflow(self) -> None:
        huge_tensors = struct.pack("<4sIQQ", b"GGUF", 3, 0xFFFFFFFFFFFFFFFF, 0)
        rep1 = self._scan_bytes("huge_t.gguf", huge_tensors)
        self.assertIn("GG102", rep1["summary"]["counts_by_rule"])

        huge_kv = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2_000_000)
        rep2 = self._scan_bytes("huge_kv.gguf", huge_kv)
        self.assertIn("GG102", rep2["summary"]["counts_by_rule"])

        # String length past EOF inside metadata key
        bad_str = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + struct.pack("<Q", 500) + b"abc"
        rep3 = self._scan_bytes("bad_str.gguf", bad_str)
        self.assertIn("GG102", rep3["summary"]["counts_by_rule"])

        # Array count past EOF
        bad_arr = (
            struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
            + _pstr("k")
            + struct.pack("<IIQ", 9, 4, 500_000)
        )
        rep4 = self._scan_bytes("bad_arr.gguf", bad_arr)
        self.assertIn("GG102", rep4["summary"]["counts_by_rule"])

        # Tensor dimensions overflow product
        bad_dims = (
            struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
            + _ptensor("huge.weight", (1 << 40, 1 << 40), 1, 0)
        )
        rep5 = self._scan_bytes("bad_dims.gguf", bad_dims)
        self.assertIn("GG102", rep5["summary"]["counts_by_rule"])

    def test_catches_duplicate_metadata_keys_and_tensor_names(self) -> None:
        kv = _pkv_u32("general.alignment", 16384) + _pkv_u32("general.alignment", 16384)
        tensors = _ptensor("w.0", (32,), 2, 0) + _ptensor("w.0", (32,), 2, 18)
        hdr = struct.pack("<4sIQQ", b"GGUF", 3, 2, 2) + kv + tensors
        padded = hdr + (b"\x00" * (16384 - len(hdr))) + (b"\x00" * 36)
        rep = self._scan_bytes("dup.gguf", padded)
        self.assertEqual(rep["exit_code"], 1)
        rules = [f["rule_name"] for f in rep["findings"]]
        self.assertIn("duplicate_metadata_key", rules)
        self.assertIn("duplicate_tensor_name", rules)

    def test_catches_tensor_overlap_and_eof_overflow(self) -> None:
        kv = _pkv_u32("general.alignment", 16384)
        # Q4_0 32 elems = 18 B; tensor a=[0,18), tensor b=[10,28) -> overlap; tensor c=[50,68) -> EOF overflow
        tensors = (
            _ptensor("a", (32,), 2, 0)
            + _ptensor("b", (32,), 2, 10)
            + _ptensor("c", (32,), 2, 50)
        )
        hdr = struct.pack("<4sIQQ", b"GGUF", 3, 3, 1) + kv + tensors
        padded = hdr + (b"\x00" * (16384 - len(hdr))) + (b"\x00" * 40)
        rep = self._scan_bytes("overlap.gguf", padded)
        names = {f["rule_name"] for f in rep["findings"]}
        self.assertIn("tensor_range_overlap", names)
        self.assertIn("tensor_offset_eof_overflow", names)

    def test_alignment_16k_rule_differs_by_profile_and_rejects_non_power_of_two(self) -> None:
        kv = _pkv_u32("general.alignment", 32)
        hdr = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + kv
        padded = hdr + (b"\x00" * (32 - (len(hdr) % 32)))
        rep_android = self._scan_bytes("a32.gguf", padded, profile="android-8gb-16k", fail_on="medium")
        self.assertEqual(rep_android["exit_code"], 1)
        self.assertIn("GG104", rep_android["summary"]["counts_by_rule"])

        rep_desktop = self._scan_bytes("a32.gguf", padded, profile="desktop-16gb", fail_on="medium")
        self.assertEqual(rep_desktop["exit_code"], 0)
        self.assertEqual(rep_desktop["findings"][0]["severity"], "low")

        # Non-power-of-two alignment rejected on all profiles
        kv_bad = _pkv_u32("general.alignment", 12345)
        hdr_bad = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + kv_bad
        rep_bad = self._scan_bytes("bad_align.gguf", hdr_bad, profile="desktop-16gb")
        self.assertEqual(rep_bad["exit_code"], 1)
        self.assertIn("invalid_alignment", {f["rule_name"] for f in rep_bad["findings"]})

    def test_bounded_read_skips_huge_string_array_without_loading_weights(self) -> None:
        # Build a valid GGUF with a 200 KB non-retained vocab-like string array and 64 KB weights.
        align = 16384
        vocab_item = _pstr("token_" * 300)  # ~1800 B each
        count = 64
        vocab_kv = (
            _pstr("tokenizer.ggml.tokens")
            + struct.pack("<IIQ", 9, 8, count)
            + (vocab_item * count)
        )
        hdr = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2) + _pkv_u32("general.alignment", align) + vocab_kv
        hdr += _ptensor("w.0", (32,), 2, 0)
        pad = (align - (len(hdr) % align)) % align
        data = hdr + (b"\x00" * pad) + (b"\x42" * 65536)
        rep = self._scan_bytes("big_weights.gguf", data)
        # Weight bytes (65536) and skipped string payload (~115 KB) must NOT be counted in header_bytes_read.
        self.assertLess(rep["stats"]["header_bytes_read"], 10_000)


if __name__ == "__main__":
    unittest.main()
