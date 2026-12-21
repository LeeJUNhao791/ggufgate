#!/usr/bin/env python3
"""Offline end-to-end demo for ggufgate.

Runs the real `ggufgate` CLI on tiny synthetic bundled GGUF fixtures:
  1. `ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out <new-dir> --format json`
     - Catches GG102 (tensor offset EOF overflow), GG104 (alignment=32 misaligned for 16 KB mmap),
       and GG201 (__subclasses__ SSTI gadget in tokenizer.chat_template) -> exit 1.
     - Writes create-only report.json, report.md, and zero-script CSP report.html.
  2. `ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k --format json`
     - Passes cleanly (exit 0, 0 findings).
  3. Create-only guard check: reusing an existing --out directory refuses with exit 2 (E_OUTPUT_EXISTS).

Pass `--write-assets` (requires Pillow locally) to refresh docs/assets/ggufgate-demo-*.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ggufgate import __version__
from ggufgate.cli import main as cli_main


def _run_cli_json(argv: list[str]) -> tuple[int, dict[str, Any], str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        code = cli_main(argv)
    payload = json.loads(out_buf.getvalue()) if out_buf.getvalue().strip() else {}
    return code, payload, err_buf.getvalue().strip()


def _build_svg(poisoned_rep: dict[str, Any], clean_rep: dict[str, Any]) -> str:
    p_hits = poisoned_rep["summary"]["finding_count"]
    p_rules = len(poisoned_rep["summary"]["counts_by_rule"])
    p_ms = poisoned_rep["elapsed_ms"]
    c_ms = clean_rep["elapsed_ms"]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="440" viewBox="0 0 960 440" role="img" aria-label="ggufgate catches GGUF overflow, 16 KB mmap misalignment, and Jinja2 SSTI vs clean pass">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="100%" stop-color="#111933"/>
    </linearGradient>
    <linearGradient id="accentGreen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="accentRed" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ef4444"/>
      <stop offset="100%" stop-color="#f97316"/>
    </linearGradient>
  </defs>

  <rect width="960" height="440" rx="16" fill="url(#bg)"/>
  <rect x="1.5" y="1.5" width="957" height="437" rx="15" fill="none" stroke="#253252" stroke-width="2"/>

  <!-- Header -->
  <text x="36" y="48" fill="#f8fafc" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="24" font-weight="700">ggufgate</text>
  <rect x="172" y="27" width="144" height="26" rx="13" fill="#1e293b" stroke="#334155"/>
  <text x="244" y="44" text-anchor="middle" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12" font-weight="600">v{__version__}</text>
  <text x="36" y="76" fill="#94a3b8" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14">Offline pre-load security, integer-overflow, and 16 KB mmap gate for on-device LLM model files</text>

  <!-- Left Panel: Poisoned GGUF -->
  <rect x="36" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#7f1d1d" stroke-width="1.5"/>
  <rect x="52" y="118" width="256" height="24" rx="6" fill="#450a0a"/>
  <text x="180" y="134" text-anchor="middle" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="11.5" font-weight="700">POISONED-Q4.GGUF (16K PROFILE)</text>
  <text x="52" y="170" fill="#f87171" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">FAIL (exit 1)</text>
  <rect x="278" y="146" width="162" height="28" rx="8" fill="#7f1d1d"/>
  <text x="359" y="165" text-anchor="middle" fill="#fee2e2" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">{p_rules} rules / {p_hits} hits</text>
  <text x="52" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">poisoned-q4.gguf ({p_ms:.2f} ms, bounded header read)</text>

  <rect x="52" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="52" y="210" width="388" height="12" rx="6" fill="url(#accentRed)"/>

  <text x="52" y="246" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">GG102: tensor offset past EOF (JNI SIGSEGV risk)</text>
  <text x="52" y="270" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">GG104: alignment=32 misaligned for 16 KB mmap</text>
  <text x="52" y="294" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">GG201: __subclasses__() SSTI in chat_template</text>
  <text x="52" y="318" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">Emits report.json, report.md, CSP report.html</text>

  <!-- Center Arrow -->
  <polygon points="468,214 494,226 468,238" fill="#38bdf8"/>

  <!-- Right Panel: Clean GGUF -->
  <rect x="504" y="102" width="420" height="248" rx="12" fill="#0f172a" stroke="#134e4a" stroke-width="1.5"/>
  <rect x="520" y="118" width="234" height="24" rx="6" fill="#064e3b"/>
  <text x="637" y="134" text-anchor="middle" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">CLEAN-Q4.GGUF (16K PROFILE)</text>
  <text x="520" y="170" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">PASS (exit 0)</text>
  <rect x="772" y="146" width="136" height="28" rx="8" fill="#065f46"/>
  <text x="840" y="165" text-anchor="middle" fill="#ecfdf5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">0 findings</text>
  <text x="520" y="192" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">clean-q4.gguf ({c_ms:.2f} ms, weights never loaded)</text>

  <rect x="520" y="210" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="520" y="210" width="388" height="12" rx="6" fill="url(#accentGreen)"/>

  <text x="520" y="246" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">GGUF v3 header valid, 0 duplicate keys/tensors</text>
  <text x="520" y="270" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">general.alignment=16384 (data_off % 16384 == 0)</text>
  <text x="520" y="294" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">Clean chat_template (no SSTI / BiDi / override)</text>
  <text x="520" y="318" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">Q4_0 extents in-bounds; static RAM estimate OK</text>

  <!-- Footer Metrics Strip -->
  <rect x="36" y="370" width="888" height="46" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="56" y="398" fill="#38bdf8" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Pure Python 3.11+ stdlib</text>
  <text x="246" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="266" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">Bounded seek/read only</text>
  <text x="456" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="476" y="398" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">.gguf / .pte / .litertlm</text>
  <text x="700" y="398" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="720" y="398" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Exit codes: 0 / 1 / 2</text>
</svg>
"""


def _write_demo_gif(
    gif_path: Path,
    poisoned_rep: dict[str, Any],
    clean_rep: dict[str, Any],
    existing_out_exit: int,
) -> None:
    """Render a crisp 15-second terminal demo GIF (1000x480, 12 frames = 15,000 ms) via Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1000, 480
    font_candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    bold_candidates = [
        "C:/Windows/Fonts/consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]

    def load_font(paths: list[str], size: int) -> Any:
        for fp in paths:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    font = load_font(font_candidates, 14)
    font_bold = load_font(bold_candidates, 14)
    font_title = load_font(bold_candidates, 14)
    font_small = load_font(font_candidates, 13)

    p_ms = poisoned_rep["elapsed_ms"]
    p_hits = poisoned_rep["summary"]["finding_count"]
    p_blk = poisoned_rep["summary"]["blocking_count"]
    p_read = poisoned_rep["stats"]["header_bytes_read"]
    p_size = poisoned_rep["stats"]["file_size_bytes"]
    c_ms = clean_rep["elapsed_ms"]
    c_read = clean_rep["stats"]["header_bytes_read"]
    c_size = clean_rep["stats"]["file_size_bytes"]
    c_align = clean_rep["stats"]["alignment"]
    counts = poisoned_rep["summary"]["counts_by_rule"]

    c_bg = "#0b1020"
    c_chrome = "#111933"
    c_border = "#253252"
    c_text = "#e2e8f0"
    c_muted = "#94a3b8"
    c_cyan = "#38bdf8"
    c_green = "#34d399"
    c_red = "#f87171"
    c_amber = "#fbbf24"

    scene1_cmd: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out ./report"),
    ]
    scene1_body: list[tuple[str, bool, str]] = [
        (
            c_red,
            True,
            f"[FAIL] ggufgate scan ({p_ms:.2f} ms) | read={p_read}/{p_size} B | blocking={p_blk}/{p_hits} (exit 1)",
        ),
        (c_red, False, f"  - GG102 [HIGH] x{counts.get('GG102', 0)}: tensor blk.0.attn_q.weight extends past EOF (SIGSEGV risk)"),
        (c_red, False, f"  - GG104 [HIGH] x{counts.get('GG104', 0)}: general.alignment=32 misaligned for 16 KB (16384 B) mmap"),
        (c_red, True, f"  - GG201 [HIGH] x{counts.get('GG201', 0)}: SSTI __class__/__subclasses__ in tokenizer.chat_template"),
        (c_muted, False, "    (weights never loaded into RAM; bounded header/table seek & read only)"),
        (c_muted, False, "    (static RAM estimate only — NOT measured device RSS)"),
        (c_cyan, False, "  [OUT] report.json, report.md, report.html (zero-script CSP)"),
        (c_red, True, "$ echo $?  -> 1  (Blocked unsafe GGUF before on-device load!)"),
    ]

    scene2: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k"),
        (
            c_green,
            True,
            f"[PASS] ggufgate scan ({c_ms:.2f} ms) | read={c_read}/{c_size} B | blocking=0/0 (exit 0)",
        ),
        (c_text, False, f"  - GGUF v3 valid | general.alignment={c_align} B (data_off % 16384 == 0)"),
        (c_text, False, "  - 2 Q4_0 tensors verified non-overlapping and in-bounds"),
        (c_text, False, "  - tokenizer.chat_template clean (no SSTI, BiDi, or override)"),
        (c_green, True, "$ echo $?  -> 0"),
        (c_muted, False, ""),
        (c_cyan, True, "$ ggufgate scan examples/clean-q4.gguf --out ./report"),
        (c_amber, True, f"[UNABLE] E_OUTPUT_EXISTS: Refusing existing output path (exit {existing_out_exit})"),
        (c_muted, False, ""),
        (c_cyan, False, "Synthetic offline fixtures | Pure Python 3.11+ stdlib | 0 deps | Exit 0 / 1 / 2"),
    ]

    # 12 frames totaling exactly 15,000 ms
    frame_specs: list[tuple[str, list[tuple[str, bool, str]], int, float]] = [
        ("1/2 Poisoned GGUF (16 KB)", scene1_cmd, 700, 0.08),
        ("1/2 Poisoned GGUF (16 KB)", scene1_cmd + scene1_body[:2], 1000, 0.18),
        ("1/2 Poisoned GGUF (16 KB)", scene1_cmd + scene1_body[:4], 1200, 0.30),
        ("1/2 Poisoned GGUF (16 KB)", scene1_cmd + scene1_body[:7], 1300, 0.42),
        ("1/2 Poisoned GGUF (16 KB)", scene1_cmd + scene1_body, 2800, 0.56),
        ("2/2 Clean Pass + Safety Guard", scene2[:2], 900, 0.68),
        ("2/2 Clean Pass + Safety Guard", scene2[:5], 1100, 0.78),
        ("2/2 Clean Pass + Safety Guard", scene2[:6], 900, 0.84),
        ("2/2 Clean Pass + Safety Guard", scene2[:8], 1000, 0.90),
        ("2/2 Clean Pass + Safety Guard", scene2[:9], 1100, 0.94),
        ("2/2 Clean Pass + Safety Guard", scene2[:10], 1000, 0.97),
        ("2/2 Clean Pass + Safety Guard", scene2, 2000, 1.00),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for stage_label, lines, duration_ms, progress in frame_specs:
        img = Image.new("RGB", (width, height), c_bg)
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle([(8, 8), (width - 9, height - 9)], radius=14, fill=c_bg, outline=c_border, width=2)
        draw.rounded_rectangle([(10, 10), (width - 11, 48)], radius=12, fill=c_chrome)
        draw.rectangle([(10, 34), (width - 11, 48)], fill=c_chrome)
        draw.line([(10, 48), (width - 11, 48)], fill=c_border, width=1)

        draw.ellipse([(26, 23), (38, 35)], fill="#ef4444")
        draw.ellipse([(46, 23), (58, 35)], fill="#f59e0b")
        draw.ellipse([(66, 23), (78, 35)], fill="#10b981")

        draw.text((96, 21), f"ggufgate v{__version__} — On-Device LLM Pre-Load Gate", fill=c_text, font=font_title)
        pill_w = 278
        draw.rounded_rectangle([(width - pill_w - 22, 17), (width - 22, 41)], radius=10, fill="#1e293b", outline="#334155")
        draw.text((width - pill_w - 10, 22), stage_label, fill=c_cyan, font=font_small)

        y = 66
        line_h = 28
        for color, is_bold, text in lines:
            fnt = font_bold if is_bold else font
            draw.text((28, y), text, fill=color, font=fnt)
            y += line_h

        bar_y = height - 28
        draw.rounded_rectangle([(28, bar_y), (width - 28, bar_y + 8)], radius=4, fill="#1e293b")
        fill_w = max(12, int((width - 56) * progress))
        bar_color = c_green if progress >= 0.72 else c_red
        draw.rounded_rectangle([(28, bar_y), (28 + fill_w, bar_y + 8)], radius=4, fill=bar_color)

        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=64))
        durations.append(duration_ms)

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    write_assets = "--write-assets" in args

    out_lines: list[str] = []

    def emit(line: str = "") -> None:
        out_lines.append(line)
        print(line)

    prev_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        emit("=== ggufgate offline on-device LLM pre-load gate demo ===\n")

        with tempfile.TemporaryDirectory(prefix="ggufgate_demo_") as tmp:
            report_dir = Path(tmp) / "ggufgate-report"
            p_exit, poisoned_rep, p_err = _run_cli_json(
                [
                    "scan",
                    "examples/poisoned-q4.gguf",
                    "--profile",
                    "android-8gb-16k",
                    "--out",
                    str(report_dir),
                    "--format",
                    "json",
                ]
            )
            assert p_exit == 1, f"Expected poisoned GGUF exit 1, got {p_exit} stderr={p_err}"
            expected_rules = {"GG102", "GG104", "GG201"}
            triggered = set(poisoned_rep["summary"]["counts_by_rule"].keys())
            assert expected_rules.issubset(triggered), f"Missing rules: {expected_rules - triggered}"

            written_names = sorted(Path(p).name for p in poisoned_rep["reports_written"].values())
            emit(
                "[1/3] ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out <new-dir> "
                f"({poisoned_rep['elapsed_ms']:.2f} ms)"
            )
            emit(
                f"      Result          : FAIL (exit {p_exit}) | "
                f"read={poisoned_rep['stats']['header_bytes_read']}/{poisoned_rep['stats']['file_size_bytes']} B | "
                f"blocking={poisoned_rep['summary']['blocking_count']}/{poisoned_rep['summary']['finding_count']}"
            )
            emit(f"      Rule counts     : {json.dumps(poisoned_rep['summary']['counts_by_rule'])}")
            for f in poisoned_rep["findings"]:
                emit(
                    f"      - {f['rule_id']} [{f['severity'].upper()}] (conf={f['confidence']}) "
                    f"{f['target_symbol']} @ {f['location']}"
                )
            emit(f"      Reports written : {', '.join(written_names)} (create-only, zero-script CSP HTML)\n")

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                existing_out_exit = cli_main(["scan", "examples/clean-q4.gguf", "--out", str(report_dir)])
            assert existing_out_exit == 2, f"Expected exit 2 for existing --out, got {existing_out_exit}"
            err_code = err_buf.getvalue().strip().split(":", 1)[0]

        c_exit, clean_rep, c_err = _run_cli_json(
            [
                "scan",
                "examples/clean-q4.gguf",
                "--profile",
                "android-8gb-16k",
                "--format",
                "json",
            ]
        )
        assert c_exit == 0 and clean_rep["summary"]["finding_count"] == 0, (
            f"Expected clean GGUF pass, got exit={c_exit} err={c_err} findings={clean_rep.get('findings')}"
        )
        emit(
            f"[2/3] ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k "
            f"({clean_rep['elapsed_ms']:.2f} ms)"
        )
        emit(
            f"      Result          : PASS (exit {c_exit}) | "
            f"align={clean_rep['stats']['alignment']} B | "
            f"read={clean_rep['stats']['header_bytes_read']}/{clean_rep['stats']['file_size_bytes']} B | findings=0\n"
        )

        emit("[3/3] ggufgate scan examples/clean-q4.gguf --out <existing-dir>")
        emit(
            f"      Result          : UNABLE (exit {existing_out_exit}) | {err_code} — "
            "create-only guard refused existing directory"
        )

        total_ms = poisoned_rep["elapsed_ms"] + clean_rep["elapsed_ms"]
        emit(
            f"\nTotal offline scan time: {total_ms:.2f} ms "
            "(synthetic offline fixtures, weights never loaded into RAM, zero network calls)"
        )
    finally:
        os.chdir(prev_cwd)

    if write_assets:
        assets_dir = ROOT / "docs" / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "ggufgate-demo-transcript.txt").write_text(
            "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n"
        )
        (assets_dir / "ggufgate-demo.svg").write_text(
            _build_svg(poisoned_rep, clean_rep), encoding="utf-8", newline="\n"
        )
        _write_demo_gif(assets_dir / "ggufgate-demo.gif", poisoned_rep, clean_rep, existing_out_exit)
        print(f"\n[ASSETS] Refreshed transcript, SVG, and GIF in {assets_dir.as_posix()}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
