"""Tests for fail-closed safety guards: traversal, symlinks, zip-slip, zip-bomb, redaction, create-only."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
import zipfile

from ggufgate.errors import UnableError
from ggufgate.safety import (
    create_output_dir,
    redact_text,
    reject_path_traversal,
    validate_zip_member_name,
    write_create_only_file,
)
from ggufgate.scanner import scan_target


class TestSafetyGuards(unittest.TestCase):
    def test_redacts_host_paths_and_secrets(self) -> None:
        raw = r"err at C:\Users\alice\models and /home/bob/work with sk-test123456 hf_abcdef123456 ghp_abc123def456"
        red = redact_text(raw)
        self.assertNotIn("alice", red)
        self.assertNotIn("bob", red)
        self.assertNotIn("sk-test123456", red)
        self.assertNotIn("hf_abcdef123456", red)
        self.assertNotIn("ghp_abc123def456", red)
        self.assertIn("<USER_HOME>", red)
        self.assertIn("<REDACTED_SECRET>", red)

    def test_rejects_traversal_and_zip_slip(self) -> None:
        with self.assertRaises(UnableError) as ctx:
            reject_path_traversal("../escape.gguf")
        self.assertEqual(ctx.exception.code, "E_PATH_TRAVERSAL")

        for bad in ("../evil.json", "/etc/passwd", "C:\\Windows\\a.bin", "a\x00b"):
            with self.assertRaises(UnableError) as zctx:
                validate_zip_member_name(bad)
            self.assertEqual(zctx.exception.code, "E_ZIP_SLIP")

    def test_rejects_zip_bomb_duplicate_and_symlink_members(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bomb = tmp_path / "bomb.litertlm"
            with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("model.tflite", b"A" * (1024 * 1024))
            with self.assertRaises(UnableError) as bctx:
                scan_target(bomb)
            self.assertEqual(bctx.exception.code, "E_ZIP_BOMB")

            dup = tmp_path / "dup.litertlm"
            with zipfile.ZipFile(dup, "w") as zf:
                zf.writestr("tokenizer.json", b"{}")
                zf.writestr("Tokenizer.json", b"{}")
            with self.assertRaises(UnableError) as dctx:
                scan_target(dup)
            self.assertEqual(dctx.exception.code, "E_ZIP_DUPLICATE_MEMBER")

            sym = tmp_path / "sym.litertlm"
            with zipfile.ZipFile(sym, "w") as zf:
                info = zipfile.ZipInfo("tokenizer.json")
                info.external_attr = 0o120777 << 16
                zf.writestr(info, b"/etc/passwd")
            with self.assertRaises(UnableError) as sctx:
                scan_target(sym)
            self.assertEqual(sctx.exception.code, "E_SYMLINK_REJECTED")

    def test_rejects_empty_unsupported_and_symlink_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.gguf"
            empty.write_bytes(b"")
            with self.assertRaises(UnableError) as ectx:
                scan_target(empty)
            self.assertEqual(ectx.exception.code, "E_EMPTY_FILE")

            other = Path(tmp) / "notes.txt"
            other.write_text("hi", encoding="utf-8")
            with self.assertRaises(UnableError) as uctx:
                scan_target(other)
            self.assertEqual(uctx.exception.code, "E_UNSUPPORTED_FORMAT")

            real = Path(tmp) / "real.gguf"
            real.write_bytes(b"GGUF\x03\x00\x00\x00")
            link = Path(tmp) / "link.gguf"
            try:
                os.symlink(real, link)
            except OSError:
                return  # Unprivileged Windows accounts may disallow symlink creation.
            with self.assertRaises(UnableError) as lctx:
                scan_target(link)
            self.assertEqual(lctx.exception.code, "E_SYMLINK_REJECTED")

    def test_create_only_output_refuses_existing_dir_and_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "already"
            existing.mkdir()
            with self.assertRaises(UnableError) as ctx:
                create_output_dir(existing)
            self.assertEqual(ctx.exception.code, "E_OUTPUT_EXISTS")

            target_file = existing / "report.json"
            write_create_only_file(target_file, "{}")
            with self.assertRaises(UnableError) as fctx:
                write_create_only_file(target_file, "{}")
            self.assertEqual(fctx.exception.code, "E_OUTPUT_EXISTS")


if __name__ == "__main__":
    unittest.main()
