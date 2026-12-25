"""Comprehensive tests for `ggufgate mobile-fit` (MF101-MF301, math, containers, CLI, safety, CSP)."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from ggufgate import __version__
from ggufgate.cli import main as cli_main
from ggufgate.errors import UnableError
from ggufgate.mobile_fit import (
    analyze_mobile_fit,
    compute_decode_ceiling_tps,
    compute_kv_cache_bytes,
    resolve_mobile_profile,
)
from ggufgate.models import GB_SI_BYTES, GIB_BYTES
from ggufgate.reporter import CSP_POLICY, render_report_html, render_report_markdown

ROOT = Path(__file__).resolve().parent.parent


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


def _build_gguf(
    kv_entries: list[bytes],
    tensors: list[bytes],
    *,
    version: int = 3,
    trailing_bytes: bytes = b"",
) -> bytes:
    hdr = struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(kv_entries))
    body = hdr + b"".join(kv_entries) + b"".join(tensors)
    rem = len(body) % 32
    pad = b"" if rem == 0 else b"\x00" * (32 - rem)
    return body + pad + trailing_bytes


class TestMobileFitMathAndProfiles(unittest.TestCase):
    def test_kv_cache_exact_math_across_quant_formats(self) -> None:
        # 2 * 28 layers * 8 kv_heads * 128 head_dim * 2048 ctx = 117,440,512 elements
        fp16 = compute_kv_cache_bytes(
            n_layers=28, n_kv_heads=8, key_dim=128, value_dim=128, ctx_len=2048, kv_quant="fp16"
        )
        self.assertEqual(fp16, 2 * 28 * 8 * 128 * 2048 * 2)

        q8 = compute_kv_cache_bytes(
            n_layers=28, n_kv_heads=8, key_dim=128, value_dim=128, ctx_len=2048, kv_quant="q8_0"
        )
        self.assertEqual(q8, (2 * 28 * 8 * 128 * 2048 // 32) * 34)

        q4 = compute_kv_cache_bytes(
            n_layers=28, n_kv_heads=8, key_dim=128, value_dim=128, ctx_len=2048, kv_quant="q4_0"
        )
        self.assertEqual(q4, (2 * 28 * 8 * 128 * 2048 // 32) * 18)

        # Asymmetric key_dim != value_dim
        asym = compute_kv_cache_bytes(
            n_layers=16, n_kv_heads=4, key_dim=192, value_dim=128, ctx_len=1024, kv_quant="fp16"
        )
        self.assertEqual(asym, 16 * 4 * (192 + 128) * 1024 * 2)

    def test_lpddr_bandwidth_ceiling_and_profiles(self) -> None:
        p6 = resolve_mobile_profile("android-6gb-lpddr4x")
        p8 = resolve_mobile_profile("android-8gb-lpddr5")
        p12 = resolve_mobile_profile("android-12gb-lpddr5x")

        self.assertEqual(p6.safe_lmk_budget_gb, 3.10)
        self.assertEqual(p6.effective_bandwidth_gbps, 23.8)
        self.assertEqual(p8.safe_lmk_budget_gb, 4.60)
        self.assertEqual(p8.effective_bandwidth_gbps, 35.7)
        self.assertEqual(p12.safe_lmk_budget_gb, 7.50)
        self.assertEqual(p12.effective_bandwidth_gbps, 47.6)

        # Exact theoretical upper bound: 23.8 GB/s / 2.38 GB = 10.0 tok/s
        self.assertEqual(compute_decode_ceiling_tps(23.8, int(2.38 * GB_SI_BYTES)), 10.0)
        self.assertEqual(compute_decode_ceiling_tps(35.7, int(3.57 * GB_SI_BYTES)), 10.0)
        self.assertIsNone(compute_decode_ceiling_tps(23.8, 0))

        # Custom profile requires both --ram-gb and --bandwidth-gbps
        custom = resolve_mobile_profile("custom", ram_gb=16.0, bandwidth_gbps=76.8)
        self.assertTrue(custom.is_custom)
        self.assertEqual(custom.total_ram_gb, 16.0)
        self.assertEqual(custom.effective_bandwidth_gbps, round(76.8 * 0.70, 4))
        self.assertGreater(custom.safe_lmk_budget_gb, 9.0)

        with self.assertRaises(UnableError) as c1:
            resolve_mobile_profile("custom", ram_gb=8.0, bandwidth_gbps=None)
        self.assertEqual(c1.exception.code, "E_INVALID_ARGS")

        with self.assertRaises(UnableError) as c2:
            resolve_mobile_profile("nonexistent-device")
        self.assertEqual(c2.exception.code, "E_INVALID_PROFILE")


class TestMobileFitRules(unittest.TestCase):
    def test_bundled_3b_q4_k_m_triggers_mf101_and_mf201_on_6gb_8192_ctx(self) -> None:
        rep = analyze_mobile_fit(
            ROOT / "examples" / "mobile-3b-q4_k_m.gguf",
            device_profile="android-6gb-lpddr4x",
            ctx_len=8192,
            kv_quant="fp16",
            min_tps=5.0,
        )
        self.assertEqual(rep["exit_code"], 1)
        self.assertEqual(rep["status"], "fail")
        rules = set(rep["summary"]["counts_by_rule"].keys())
        self.assertEqual(rules, {"MF101", "MF201"})
        self.assertGreater(rep["memory"]["total_footprint_bytes"], rep["memory"]["safe_lmk_budget_bytes"])
        self.assertLess(rep["bandwidth"]["decode_ceiling_at_ctx_tps"], 5.0)
        self.assertIn("NOT measured Android RSS", rep["memory"]["disclaimer"])
        self.assertIn("NOT a live hardware benchmark", rep["bandwidth"]["disclaimer"])

        # Same fixture passes on android-8gb-lpddr5 with shorter ctx + quantized KV cache
        rep_ok = analyze_mobile_fit(
            ROOT / "examples" / "mobile-3b-q4_k_m.gguf",
            device_profile="android-8gb-lpddr5",
            ctx_len=2048,
            kv_quant="q8_0",
            min_tps=5.0,
        )
        self.assertEqual(rep_ok["exit_code"], 0, rep_ok["findings"])
        self.assertEqual(rep_ok["summary"]["finding_count"], 0)

    def test_bundled_1_5b_q4_0_passes_cleanly_exit_0(self) -> None:
        rep = analyze_mobile_fit(
            ROOT / "examples" / "mobile-1.5b-q4_0.gguf",
            device_profile="android-6gb-lpddr4x",
            ctx_len=2048,
            kv_quant="fp16",
            min_tps=5.0,
        )
        self.assertEqual(rep["exit_code"], 0, rep["findings"])
        self.assertEqual(rep["summary"]["finding_count"], 0)
        self.assertLess(rep["memory"]["utilization_ratio"], 0.50)
        self.assertGreater(rep["bandwidth"]["decode_ceiling_at_ctx_tps"], 20.0)
        self.assertEqual(rep["npu_advisory"]["delegate_risk_level"], "low")

    def test_mf102_tight_headroom_and_ctx_exceeds_model_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Target ~2.75 GiB total on android-6gb-lpddr4x (3.10 GiB budget -> ~88.7%, in [85%, 100%])
            # Q4_0: 18 B / 32 elems = 0.5625 B/elem. 4,500,000,000 elems -> 2,531,250,000 B (~2.36 GiB).
            # Add ~0.05 GiB KV + ~0.27 GiB scratch -> ~2.68 GiB (~86.5% of 3.10 GiB).
            p = Path(tmp) / "tight.gguf"
            kv = [
                _pkv_str("general.architecture", "qwen2"),
                _pkv_u32("general.file_type", 2),
                _pkv_u32("qwen2.context_length", 1024),  # Deliberately < requested ctx_len=2048
                _pkv_u32("qwen2.embedding_length", 1536),
                _pkv_u32("qwen2.block_count", 28),
                _pkv_u32("qwen2.attention.head_count", 12),
                _pkv_u32("qwen2.attention.head_count_kv", 2),
                _pkv_u32("qwen2.attention.key_length", 128),
            ]
            tensors = [_ptensor("weights", (4_500_000_000,), 2, 0)]
            p.write_bytes(_build_gguf(kv, tensors))

            rep = analyze_mobile_fit(p, device_profile="android-6gb-lpddr4x", ctx_len=2048)
            self.assertEqual(rep["exit_code"], 1)
            names = {f["rule_name"] for f in rep["findings"]}
            self.assertIn("android_lmk_headroom_tight", names)
            self.assertIn("ctx_len_exceeds_model_metadata", names)
            self.assertTrue(all(f["rule_id"] == "MF102" and f["severity"] == "medium" for f in rep["findings"]))

            # With --fail-on high, medium MF102 findings are non-blocking -> exit 0
            rep_high = analyze_mobile_fit(p, device_profile="android-6gb-lpddr4x", ctx_len=2048, fail_on="high")
            self.assertEqual(rep_high["exit_code"], 0)
            self.assertEqual(rep_high["summary"]["blocking_count"], 0)
            self.assertEqual(rep_high["summary"]["finding_count"], 2)

    def test_mf202_unquantized_f16_and_exotic_iquant_and_fragmentation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. FP16 unquantized weights
            p_f16 = Path(tmp) / "fp16.gguf"
            kv_f16 = [
                _pkv_str("general.architecture", "llama"),
                _pkv_u32("general.file_type", 1),  # MOSTLY_F16
                _pkv_u32("llama.context_length", 4096),
                _pkv_u32("llama.embedding_length", 1024),
                _pkv_u32("llama.block_count", 12),
                _pkv_u32("llama.attention.head_count", 8),
                _pkv_u32("llama.attention.head_count_kv", 4),
            ]
            p_f16.write_bytes(_build_gguf(kv_f16, [_ptensor("w", (200_000_000,), 1, 0)]))
            rep_f16 = analyze_mobile_fit(p_f16, device_profile="android-8gb-lpddr5", ctx_len=1024)
            self.assertEqual(rep_f16["exit_code"], 1)
            self.assertIn("unquantized_mobile_weights", {f["rule_name"] for f in rep_f16["findings"]})

            # 2. Exotic IQ1_S + fragmented 4-quant layout
            p_iq = Path(tmp) / "exotic_iq.gguf"
            kv_iq = [
                _pkv_str("general.architecture", "llama"),
                _pkv_u32("general.file_type", 24),  # MOSTLY_IQ1_S
                _pkv_u32("llama.context_length", 4096),
                _pkv_u32("llama.embedding_length", 1024),
                _pkv_u32("llama.block_count", 12),
                _pkv_u32("llama.attention.head_count", 8),
                _pkv_u32("llama.attention.head_count_kv", 4),
            ]
            tensors_iq = [
                _ptensor("t1", (1_048_576,), 19, 0),  # IQ1_S
                _ptensor("t2", (1_048_576,), 16, 1000),  # IQ2_XXS
                _ptensor("t3", (1_048_576,), 12, 2000),  # Q4_K
                _ptensor("t4", (1_048_576,), 14, 3000),  # Q6_K
            ]
            p_iq.write_bytes(_build_gguf(kv_iq, tensors_iq))
            rep_iq = analyze_mobile_fit(p_iq, device_profile="android-8gb-lpddr5", ctx_len=1024)
            self.assertEqual(rep_iq["exit_code"], 1)
            mf202 = [f for f in rep_iq["findings"] if f["rule_id"] == "MF202"]
            self.assertTrue(any(f["rule_name"] == "non_arm_friendly_quant_layout" for f in mf202))
            self.assertIn("fragmentation", mf202[0]["message"])

    def test_mf301_litertlm_pte_and_gguf_moe_rope_fallback_detection(self) -> None:
        # 1. Bundled LiteRT-LM fallback fixture
        rep_lrt = analyze_mobile_fit(
            ROOT / "examples" / "mobile-npu-fallback.litertlm",
            device_profile="android-8gb-lpddr5",
        )
        self.assertEqual(rep_lrt["exit_code"], 1)
        self.assertEqual(rep_lrt["npu_advisory"]["delegate_risk_level"], "high")
        names = {f["rule_name"] for f in rep_lrt["findings"]}
        self.assertIn("npu_delegate_incompatible_ops", names)
        self.assertIn("npu_delegate_fallback_advisory", names)

        with tempfile.TemporaryDirectory() as tmp:
            # 2. GGUF MoE + YaRN RoPE scaling -> MF301 medium advisory
            p_moe = Path(tmp) / "moe_yarn.gguf"
            kv_moe = [
                _pkv_str("general.architecture", "mixtral"),
                _pkv_u32("general.file_type", 2),
                _pkv_u32("mixtral.context_length", 8192),
                _pkv_u32("mixtral.embedding_length", 1024),
                _pkv_u32("mixtral.block_count", 8),
                _pkv_u32("mixtral.attention.head_count", 8),
                _pkv_u32("mixtral.attention.head_count_kv", 4),
                _pkv_u32("mixtral.expert_count", 8),
                _pkv_str("mixtral.rope.scaling.type", "yarn"),
            ]
            p_moe.write_bytes(_build_gguf(kv_moe, [_ptensor("w", (32_768_000,), 2, 0)]))
            rep_moe = analyze_mobile_fit(p_moe, device_profile="android-8gb-lpddr5", ctx_len=2048)
            self.assertEqual(rep_moe["exit_code"], 1)
            self.assertIn("MF301", rep_moe["summary"]["counts_by_rule"])
            cats = {t["category"] for t in rep_moe["npu_advisory"]["detected_triggers"]}
            self.assertIn("unsupported_moe_routing", cats)
            self.assertIn("exotic_rope_scaling", cats)

            # 3. ExecuTorch .pte with custom op & GATHER_ND in header
            p_pte = Path(tmp) / "fallback.pte"
            payload = b"aten::_scaled_dot_product_flash_attention\x00GATHER_ND\x00" + json.dumps(
                {"architecture": "llama", "activation_dtype": "bf16", "weight_dtype": "int4"}
            ).encode("utf-8")
            seg_off = 16384
            eh = struct.pack("<I4s4sIQQQ", 64, b"ET12", b"eh00", 32, 4096, seg_off, 512)
            body = eh + payload
            p_pte.write_bytes(body + (b"\x00" * (seg_off + 512 - len(body))))
            rep_pte = analyze_mobile_fit(p_pte, device_profile="android-8gb-lpddr5")
            self.assertEqual(rep_pte["exit_code"], 1)
            self.assertEqual(rep_pte["npu_advisory"]["delegate_risk_level"], "high")
            self.assertIn("MF301", rep_pte["summary"]["counts_by_rule"])

            # 4. Binary LITERTLM container with clean INT8 activations & INT4 weights passes exit 0
            p_bin = Path(tmp) / "clean_bin.litertlm"
            meta = json.dumps(
                {
                    "architecture": "gemma2",
                    "model_size_bytes": 900_000_000,
                    "num_hidden_layers": 18,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                    "hidden_size": 1024,
                    "head_dim": 128,
                    "max_position_embeddings": 4096,
                    "weight_dtype": "int4",
                    "activation_dtype": "int8",
                }
            ).encode("utf-8")
            hdr = struct.pack("<8sIIQQ", b"LITERTLM", 1, 0, 16384, len(meta))
            p_bin.write_bytes(hdr + (b"\x00" * (16384 - len(hdr))) + meta)
            rep_bin = analyze_mobile_fit(p_bin, device_profile="android-6gb-lpddr4x", ctx_len=2048)
            self.assertEqual(rep_bin["exit_code"], 0, rep_bin["findings"])


class TestMobileFitCliSafetyAndReports(unittest.TestCase):
    def test_cli_formats_create_only_bundle_and_e_output_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mf-out"
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(
                    [
                        "mobile-fit",
                        str(ROOT / "examples" / "mobile-3b-q4_k_m.gguf"),
                        "--device-profile",
                        "android-6gb-lpddr4x",
                        "--ctx-len",
                        "8192",
                        "--out",
                        str(out_dir),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(code, 1, err.getvalue())
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["command"], "mobile-fit")
            self.assertEqual(payload["ggufgate_version"], __version__)
            for fname in ("report.json", "report.md", "report.html"):
                self.assertTrue((out_dir / fname).exists(), f"missing {fname}")

            html_text = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn(CSP_POLICY, html_text)
            self.assertNotIn("<script", html_text.lower())

            md_text = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("NOT measured Android RSS", md_text)
            self.assertIn("NOT Live Hardware Benchmark", md_text)

            # Reusing existing --out refuses with exit 2 (E_OUTPUT_EXISTS)
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                code2 = cli_main(
                    ["mobile-fit", str(ROOT / "examples" / "mobile-1.5b-q4_0.gguf"), "--out", str(out_dir)]
                )
            self.assertEqual(code2, 2)
            self.assertIn("E_OUTPUT_EXISTS", err2.getvalue())

        # All stdout formats on clean pass fixture exit 0
        for fmt, marker in (
            ("text", "[PASS] ggufgate mobile-fit"),
            ("markdown", "# ggufgate Mobile-Fit Static Gate Report"),
            ("html", "<!DOCTYPE html>"),
            ("json", '"command": "mobile-fit"'),
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                c = cli_main(
                    [
                        "mobile-fit",
                        str(ROOT / "examples" / "mobile-1.5b-q4_0.gguf"),
                        "--device-profile",
                        "android-6gb-lpddr4x",
                        "--ctx-len",
                        "2048",
                        "--format",
                        fmt,
                    ]
                )
            self.assertEqual(c, 0)
            self.assertIn(marker, buf.getvalue())

    def test_exit_2_on_malformed_missing_symlink_traversal_and_bad_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Missing model
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli_main(["mobile-fit", str(tmp_path / "missing.gguf")]), 2)

            # Path traversal
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli_main(["mobile-fit", "../escape.gguf"]), 2)

            # Malformed GGUF magic & v1
            bad_magic = tmp_path / "bad.gguf"
            bad_magic.write_bytes(b"NOPE\x03\x00\x00\x00" + b"\x00" * 16)
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli_main(["mobile-fit", str(bad_magic)]), 2)
            self.assertIn("E_MALFORMED_MODEL", err.getvalue())

            bad_v1 = tmp_path / "v1.gguf"
            bad_v1.write_bytes(struct.pack("<4sIQQ", b"GGUF", 1, 0, 0))
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli_main(["mobile-fit", str(bad_v1)]), 2)

            # Malformed .pte & .litertlm
            bad_pte = tmp_path / "bad.pte"
            bad_pte.write_bytes(b"NOPE000012345678")
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli_main(["mobile-fit", str(bad_pte)]), 2)

            # Zip bomb in .litertlm
            bomb = tmp_path / "bomb.litertlm"
            with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("model.tflite", b"A" * (1024 * 1024))
            with self.assertRaises(UnableError) as bctx:
                analyze_mobile_fit(bomb)
            self.assertEqual(bctx.exception.code, "E_ZIP_BOMB")

            # Custom without required flags / invalid ctx_len
            with contextlib.redirect_stderr(err):
                self.assertEqual(
                    cli_main(
                        ["mobile-fit", str(ROOT / "examples" / "mobile-1.5b-q4_0.gguf"), "--device-profile", "custom"]
                    ),
                    2,
                )
            with contextlib.redirect_stderr(err):
                self.assertEqual(
                    cli_main(["mobile-fit", str(ROOT / "examples" / "mobile-1.5b-q4_0.gguf"), "--ctx-len", "0"]),
                    2,
                )

            # Symlink rejection (when OS permits symlink creation)
            link = tmp_path / "sym.gguf"
            try:
                os.symlink(ROOT / "examples" / "mobile-1.5b-q4_0.gguf", link)
            except OSError:
                return
            with self.assertRaises(UnableError) as sctx:
                analyze_mobile_fit(link)
            self.assertEqual(sctx.exception.code, "E_SYMLINK_REJECTED")

    def test_mobile_fit_html_and_markdown_escape_xss_and_redact_secrets(self) -> None:
        rep = analyze_mobile_fit(
            ROOT / "examples" / "mobile-3b-q4_k_m.gguf",
            device_profile="android-6gb-lpddr4x",
            ctx_len=8192,
        )
        rep["target"] = r"C:\Users\alice\hf_secret12345678\model.gguf"
        rep["findings"][0]["location"] = "<script>alert(1)</script>"
        rep["findings"][0]["message"] = '<img src=x onerror="alert(1)"> sk-token999999 /home/bob/work'

        rendered_html = render_report_html(rep)
        self.assertIn(CSP_POLICY, rendered_html)
        self.assertNotIn("<script>alert(1)</script>", rendered_html)
        self.assertNotIn('<img src=x onerror="alert(1)">', rendered_html)
        self.assertNotIn("alice", rendered_html)
        self.assertNotIn("bob", rendered_html)
        self.assertNotIn("hf_secret12345678", rendered_html)
        self.assertNotIn("sk-token999999", rendered_html)
        self.assertIn("&lt;script&gt;", rendered_html)
        self.assertIn("&lt;USER_HOME&gt;", rendered_html)
        self.assertIn("&lt;REDACTED_SECRET&gt;", rendered_html)

        rendered_md = render_report_markdown(rep)
        self.assertNotIn("alice", rendered_md)
        self.assertNotIn("bob", rendered_md)
        self.assertNotIn("hf_secret12345678", rendered_md)
        self.assertNotIn("sk-token999999", rendered_md)
        self.assertIn("<USER_HOME>", rendered_md)
        self.assertIn("<REDACTED_SECRET>", rendered_md)

    def test_bounded_read_never_loads_weight_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "padded.gguf"
            kv = [
                _pkv_str("general.architecture", "qwen2"),
                _pkv_u32("general.file_type", 2),
                _pkv_u32("qwen2.context_length", 4096),
                _pkv_u32("qwen2.embedding_length", 1024),
                _pkv_u32("qwen2.block_count", 8),
                _pkv_u32("qwen2.attention.head_count", 8),
                _pkv_u32("qwen2.attention.head_count_kv", 2),
            ]
            # 256 KiB trailing dummy weights; bounded header read must stay < 2 KiB
            p.write_bytes(_build_gguf(kv, [_ptensor("w", (4096,), 2, 0)], trailing_bytes=b"\x77" * (256 * 1024)))
            rep = analyze_mobile_fit(p, device_profile="android-6gb-lpddr4x", ctx_len=2048)
            self.assertEqual(rep["exit_code"], 0)
            self.assertLess(rep["stats"]["header_bytes_read"], 2048)
            self.assertGreater(rep["stats"]["file_size_bytes"], 256 * 1024)

    def test_custom_profile_cli_kv_quant_q4_and_litert_unquantized_mf202(self) -> None:
        # Custom profile with --ram-gb and --bandwidth-gbps + --kv-quant q4_0 via CLI
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli_main(
                [
                    "mobile-fit",
                    str(ROOT / "examples" / "mobile-3b-q4_k_m.gguf"),
                    "--device-profile",
                    "custom",
                    "--ram-gb",
                    "10",
                    "--bandwidth-gbps",
                    "60",
                    "--ctx-len",
                    "8192",
                    "--kv-quant",
                    "q4_0",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(code, 0, out.getvalue())
        data = json.loads(out.getvalue())
        self.assertEqual(data["device_profile"], "custom")
        self.assertEqual(data["parameters"]["kv_quant"], "q4_0")
        self.assertEqual(data["parameters"]["kv_bytes_per_elem"], 0.5625)

        # `profiles --kind mobile-fit --format json` exposes the 3 named mobile profiles
        out_p = io.StringIO()
        with contextlib.redirect_stdout(out_p):
            code_p = cli_main(["profiles", "--kind", "mobile-fit", "--format", "json"])
        self.assertEqual(code_p, 0)
        mp = json.loads(out_p.getvalue())
        self.assertEqual(set(mp.keys()), {"android-6gb-lpddr4x", "android-8gb-lpddr5", "android-12gb-lpddr5x"})

        # Unquantized fp16 weight_dtype in .litertlm triggers MF202
        with tempfile.TemporaryDirectory() as tmp:
            fp16_lrt = Path(tmp) / "fp16.litertlm"
            with zipfile.ZipFile(fp16_lrt, "w") as zf:
                zf.writestr("model.tflite", b"TFL3\x00\x00\x00\x00")
                zf.writestr(
                    "metadata.json",
                    json.dumps(
                        {
                            "architecture": "gemma2",
                            "model_size_bytes": 1_200_000_000,
                            "num_hidden_layers": 18,
                            "num_attention_heads": 8,
                            "num_key_value_heads": 2,
                            "head_dim": 128,
                            "max_position_embeddings": 4096,
                            "weight_dtype": "fp16",
                            "activation_dtype": "int8",
                        }
                    ),
                )
            rep = analyze_mobile_fit(fp16_lrt, device_profile="android-8gb-lpddr5", ctx_len=2048)
            self.assertEqual(rep["exit_code"], 1)
            self.assertIn("MF202", rep["summary"]["counts_by_rule"])


if __name__ == "__main__":
    unittest.main()
