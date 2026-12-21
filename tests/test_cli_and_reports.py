"""End-to-end CLI tests covering exit codes 0/1/2, profiles, formats, CSP HTML escaping, and redaction."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from ggufgate import __version__
from ggufgate.cli import main as cli_main
from ggufgate.reporter import CSP_POLICY, render_report_html

ROOT = Path(__file__).resolve().parent.parent


class TestCliAndReports(unittest.TestCase):
    def test_version_and_profiles_exit_0(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli_main(["--version"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), f"ggufgate {__version__}")

        out_p = io.StringIO()
        with contextlib.redirect_stdout(out_p):
            code_p = cli_main(["profiles", "--format", "json"])
        self.assertEqual(code_p, 0)
        profiles = json.loads(out_p.getvalue())
        self.assertIn("android-6gb-16k", profiles)
        self.assertIn("android-8gb-16k", profiles)
        self.assertIn("android-12gb-16k", profiles)
        self.assertIn("desktop-16gb", profiles)

    def test_poisoned_fixture_exits_1_and_writes_all_three_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out-report"
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(
                    [
                        "scan",
                        str(ROOT / "examples" / "poisoned-q4.gguf"),
                        "--profile",
                        "android-8gb-16k",
                        "--out",
                        str(out_dir),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(code, 1, err.getvalue())
            payload = json.loads(out.getvalue())
            self.assertTrue({"GG102", "GG104", "GG201"}.issubset(payload["summary"]["counts_by_rule"]))
            for fname in ("report.json", "report.md", "report.html"):
                self.assertTrue((out_dir / fname).exists(), f"missing {fname}")

            html_text = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:;", html_text)
            self.assertIn(CSP_POLICY, html_text)
            self.assertNotIn("<script", html_text.lower())

            md_text = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("NOT measured device RSS", md_text)

            # Reusing existing --out must refuse with exit 2
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                code2 = cli_main(["scan", str(ROOT / "examples" / "clean-q4.gguf"), "--out", str(out_dir)])
            self.assertEqual(code2, 2)
            self.assertIn("E_OUTPUT_EXISTS", err2.getvalue())

    def test_clean_fixture_exits_0_in_all_formats(self) -> None:
        for fmt, marker in (("all", "[PASS]"), ("md", "# ggufgate"), ("html", "<!DOCTYPE html>")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli_main(
                    [
                        "scan",
                        str(ROOT / "examples" / "clean-q4.gguf"),
                        "--profile",
                        "android-8gb-16k",
                        "--format",
                        fmt,
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn(marker, out.getvalue())

    def test_html_report_escapes_xss_and_redacts_secrets(self) -> None:
        fake_report = {
            "ggufgate_version": __version__,
            "target": r"C:\Users\alice\sk-secret123456\model.gguf",
            "target_type": "gguf",
            "profile": "android-8gb-16k",
            "scope_status": "gguf_header_audited",
            "status": "fail",
            "exit_code": 1,
            "fail_on": "medium",
            "elapsed_ms": 0.9,
            "stats": {
                "header_bytes_read": 128,
                "file_size_bytes": 4096,
                "alignment": 32,
                "tensor_data_offset": 128,
            },
            "budget": {
                "total_bytes_estimated": 64 * 1024 * 1024,
                "foreground_budget_bytes": 3584 * 1024 * 1024,
            },
            "summary": {"blocking_count": 1, "finding_count": 1},
            "findings": [
                {
                    "rule_id": "GG201",
                    "rule_name": "jinja2_ssti_gadget",
                    "severity": "high",
                    "confidence": "high",
                    "location": "<script>alert(1)</script>",
                    "message": '<img src=x onerror="alert(1)">',
                    "snippet": "ghp_secret999999",
                    "detail": "ok",
                    "remediation": "fix",
                }
            ],
            "input_fingerprints": [],
        }
        rendered = render_report_html(fake_report)
        self.assertNotIn("<script>alert(1)</script>", rendered)
        self.assertNotIn('<img src=x onerror="alert(1)">', rendered)
        self.assertNotIn("alice", rendered)
        self.assertNotIn("sk-secret123456", rendered)
        self.assertNotIn("ghp_secret999999", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&lt;USER_HOME&gt;", rendered)
        self.assertIn("<REDACTED_SECRET>", rendered.replace("&lt;", "<").replace("&gt;", ">"))

    def test_invalid_cli_args_and_unknown_profile_exit_2(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli_main(["scan", "does-not-exist.gguf"]), 2)
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli_main(["scan", str(ROOT / "examples" / "clean-q4.gguf"), "--profile", "bad-prof"]), 2)
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli_main([]), 2)


if __name__ == "__main__":
    unittest.main()
