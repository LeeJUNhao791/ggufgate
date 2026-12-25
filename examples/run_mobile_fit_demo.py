#!/usr/bin/env python3
"""Offline end-to-end demo for `ggufgate mobile-fit` (v0.2.0).

Runs the real `ggufgate mobile-fit` CLI on tiny (<1 KB) synthetic bundled fixtures:
  1. `ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf --device-profile android-6gb-lpddr4x --ctx-len 8192 --out <new-dir>`
     - Catches MF101 (5.11 GiB > 3.10 GiB safe Android LMK budget) and
       MF201 (4.75 tok/s theoretical LPDDR4X decode ceiling < 5.0 tok/s) -> exit 1.
     - Writes create-only report.json, report.md, and zero-script CSP report.html.
  2. `ggufgate mobile-fit examples/mobile-npu-fallback.litertlm --device-profile android-8gb-lpddr5`
     - Catches MF301 (SELECT_TF_OPS / FlexMatMul / GATHER_ND / CUSTOM / dynamic_shape / fp32 activations) -> exit 1.
  3. `ggufgate mobile-fit examples/mobile-1.5b-q4_0.gguf --device-profile android-6gb-lpddr4x --ctx-len 2048`
     - Passes cleanly (exit 0, 0 findings; 1.26 / 3.10 GiB LMK waterline, 22.49 tok/s ceiling).
  4. Create-only guard check: reusing an existing `--out` directory refuses with exit 2 (`E_OUTPUT_EXISTS`).

Pass `--write-assets` (requires Pillow locally) to refresh docs/assets/mobile-fit-demo-*.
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


def _build_svg(
    heavy_rep: dict[str, Any],
    npu_rep: dict[str, Any],
    fit_rep: dict[str, Any],
) -> str:
    h_mem = heavy_rep["memory"]
    h_bw = heavy_rep["bandwidth"]
    f_mem = fit_rep["memory"]
    f_bw = fit_rep["bandwidth"]
    n_trig = npu_rep["npu_advisory"]["trigger_count"]

    h_tot = h_mem["total_footprint_gib"]
    h_bgt = h_mem["safe_lmk_budget_gib"]
    h_pct = h_mem["utilization_ratio"] * 100.0
    h_tps = h_bw["decode_ceiling_at_ctx_tps"]
    h_hits = heavy_rep["summary"]["finding_count"]

    f_tot = f_mem["total_footprint_gib"]
    f_bgt = f_mem["safe_lmk_budget_gib"]
    f_pct = f_mem["utilization_ratio"] * 100.0
    f_tps = f_bw["decode_ceiling_at_ctx_tps"]
    f_bar_w = max(24, min(388, int(388 * min(1.0, f_mem["utilization_ratio"]))))

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="960" height="460" viewBox="0 0 960 460" role="img" aria-label="ggufgate mobile-fit Android LMK memory waterline, LPDDR bandwidth ceiling, and NPU fallback gate">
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

  <rect width="960" height="460" rx="16" fill="url(#bg)"/>
  <rect x="1.5" y="1.5" width="957" height="457" rx="15" fill="none" stroke="#253252" stroke-width="2"/>

  <!-- Header -->
  <text x="36" y="48" fill="#f8fafc" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="24" font-weight="700">ggufgate mobile-fit</text>
  <rect x="322" y="27" width="92" height="26" rx="13" fill="#1e293b" stroke="#334155"/>
  <text x="368" y="44" text-anchor="middle" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12" font-weight="600">v{__version__}</text>
  <text x="36" y="76" fill="#94a3b8" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="14">Static Android LMK memory waterline, LPDDR decode ceiling &amp; LiteRT/NPU fallback gate (zero weights loaded)</text>

  <!-- Left Panel: 3B Q4_K_M @ 8192 ctx on 6GB LPDDR4X -->
  <rect x="36" y="100" width="420" height="252" rx="12" fill="#0f172a" stroke="#7f1d1d" stroke-width="1.5"/>
  <rect x="52" y="116" width="296" height="24" rx="6" fill="#450a0a"/>
  <text x="200" y="132" text-anchor="middle" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="11.5" font-weight="700">3B Q4_K_M @ 8192 CTX (6 GB LPDDR4X)</text>
  <text x="52" y="168" fill="#f87171" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">FAIL (exit 1)</text>
  <rect x="276" y="144" width="164" height="28" rx="8" fill="#7f1d1d"/>
  <text x="358" y="163" text-anchor="middle" fill="#fee2e2" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">MF101 + MF201 ({h_hits} hits)</text>
  <text x="52" y="190" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">LMK waterline: {h_tot:.2f} / {h_bgt:.2f} GiB ({h_pct:.1f}% OOM risk)</text>

  <rect x="52" y="206" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="52" y="206" width="388" height="12" rx="6" fill="url(#accentRed)"/>

  <text x="52" y="242" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">MF101: 2.13 GiB wt + 2.54 GiB KV + 0.45 GiB scratch</text>
  <text x="52" y="266" fill="#fca5a5" font-family="ui-monospace, Consolas, monospace" font-size="12">MF201: {h_tps:.2f} tok/s ceiling &lt; 5.00 tok/s min-tps</text>
  <text x="52" y="290" fill="#fbbf24" font-family="ui-monospace, Consolas, monospace" font-size="12">MF301 (.litertlm): {n_trig} NPU fallback triggers caught</text>
  <text x="52" y="314" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11.5">Static bounds only (NOT live RSS / device benchmark)</text>
  <text x="52" y="336" fill="#38bdf8" font-family="ui-monospace, Consolas, monospace" font-size="11.5">Emits report.json, report.md, zero-script CSP HTML</text>

  <!-- Center Arrow -->
  <polygon points="468,214 494,226 468,238" fill="#38bdf8"/>

  <!-- Right Panel: 1.5B Q4_0 @ 2048 ctx on 6GB LPDDR4X -->
  <rect x="504" y="100" width="420" height="252" rx="12" fill="#0f172a" stroke="#134e4a" stroke-width="1.5"/>
  <rect x="520" y="116" width="290" height="24" rx="6" fill="#064e3b"/>
  <text x="665" y="132" text-anchor="middle" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="11.5" font-weight="700">1.5B Q4_0 @ 2048 CTX (6 GB LPDDR4X)</text>
  <text x="520" y="168" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="22" font-weight="700">PASS (exit 0)</text>
  <rect x="772" y="144" width="136" height="28" rx="8" fill="#065f46"/>
  <text x="840" y="163" text-anchor="middle" fill="#ecfdf5" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="700">0 findings</text>
  <text x="520" y="190" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="12">LMK waterline: {f_tot:.2f} / {f_bgt:.2f} GiB ({f_pct:.1f}% safe)</text>

  <rect x="520" y="206" width="388" height="12" rx="6" fill="#1e293b"/>
  <rect x="520" y="206" width="{f_bar_w}" height="12" rx="6" fill="url(#accentGreen)"/>

  <text x="520" y="242" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">Weights: 0.93 GiB (Q4_0 ARM NEON/dotprod ready)</text>
  <text x="520" y="266" fill="#cbd5e1" font-family="ui-monospace, Consolas, monospace" font-size="12">KV cache (fp16, GQA 2kv): 0.05 GiB + 0.27 GiB scr</text>
  <text x="520" y="290" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">LPDDR4X decode ceiling: {f_tps:.2f} tok/s (&gt;= 5.0)</text>
  <text x="520" y="314" fill="#6ee7b7" font-family="ui-monospace, Consolas, monospace" font-size="12">NPU delegate risk: LOW (0 fallback triggers)</text>
  <text x="520" y="336" fill="#94a3b8" font-family="ui-monospace, Consolas, monospace" font-size="11.5">Header-only synthetic fixtures (&lt;1 KB each on disk)</text>

  <!-- Footer Metrics Strip -->
  <rect x="36" y="376" width="888" height="58" rx="10" fill="#0f172a" stroke="#1e293b"/>
  <text x="56" y="401" fill="#38bdf8" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Pure Python 3.11+ stdlib</text>
  <text x="242" y="401" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="260" y="401" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">MF1xx LMK &middot; MF2xx LPDDR &middot; MF3xx NPU</text>
  <text x="572" y="401" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="590" y="401" fill="#e2e8f0" font-family="ui-monospace, Consolas, monospace" font-size="12">.gguf / .litertlm / .pte</text>
  <text x="772" y="401" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="12">|</text>
  <text x="790" y="401" fill="#34d399" font-family="ui-monospace, Consolas, monospace" font-size="12" font-weight="600">Exit: 0 / 1 / 2</text>
  <text x="56" y="423" fill="#64748b" font-family="ui-monospace, Consolas, monospace" font-size="11">Disclosure: Rendered from real offline CLI runs on synthetic &lt;1 KB metadata fixtures; static bounds != live device telemetry.</text>
</svg>
"""


def _write_demo_gif(
    gif_path: Path,
    heavy_rep: dict[str, Any],
    npu_rep: dict[str, Any],
    fit_rep: dict[str, Any],
    existing_out_exit: int,
) -> None:
    """Render a crisp 15-second terminal demo GIF (1020x500, 12 frames = 15,000 ms) via Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1020, 500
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

    h_mem = heavy_rep["memory"]
    h_bw = heavy_rep["bandwidth"]
    h_ms = heavy_rep["elapsed_ms"]
    h_read = heavy_rep["stats"]["header_bytes_read"]
    h_size = heavy_rep["stats"]["file_size_bytes"]

    n_ms = npu_rep["elapsed_ms"]
    n_trig = npu_rep["npu_advisory"]["trigger_count"]

    f_mem = fit_rep["memory"]
    f_bw = fit_rep["bandwidth"]
    f_ms = fit_rep["elapsed_ms"]
    f_read = fit_rep["stats"]["header_bytes_read"]
    f_size = fit_rep["stats"]["file_size_bytes"]

    c_bg = "#0b1020"
    c_chrome = "#111933"
    c_border = "#253252"
    c_text = "#e2e8f0"
    c_muted = "#94a3b8"
    c_cyan = "#38bdf8"
    c_green = "#34d399"
    c_red = "#f87171"
    c_amber = "#fbbf24"

    scene1: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf \\"),
        (c_cyan, True, "    --device-profile android-6gb-lpddr4x --ctx-len 8192 --out ./mf-report"),
        (
            c_red,
            True,
            f"[FAIL] ggufgate mobile-fit ({h_ms:.2f} ms) | read={h_read}/{h_size} B | blocking=2/2 (exit 1)",
        ),
        (
            c_text,
            False,
            f"  LMK Waterline (static, NOT RSS): {h_mem['total_footprint_gib']:.2f} / {h_mem['safe_lmk_budget_gib']:.2f} GiB "
            f"({h_mem['utilization_ratio'] * 100:.1f}%) [wt=2.13, kv=2.54, scr=0.45]",
        ),
        (
            c_text,
            False,
            f"  LPDDR4X Ceiling (theoretical, NOT benchmark): {h_bw['decode_ceiling_at_ctx_tps']:.2f} tok/s "
            f"(eff_bw=23.8 GB/s, min-tps=5.0)",
        ),
        (c_red, False, "  - MF101 [HIGH]: Peak 5.11 GiB exceeds 3.10 GiB Android LMK budget (OOM risk)"),
        (c_red, False, f"  - MF201 [HIGH]: Ceiling {h_bw['decode_ceiling_at_ctx_tps']:.2f} tok/s < 5.00 tok/s on android-6gb-lpddr4x"),
        (c_cyan, False, "  [OUT] report.json, report.md, report.html (create-only, zero-script CSP)"),
        (c_red, True, "$ echo $?  -> 1  (Caught Android LMK OOM & LPDDR bottleneck before ship!)"),
    ]

    scene2: list[tuple[str, bool, str]] = [
        (c_cyan, True, "$ ggufgate mobile-fit examples/mobile-npu-fallback.litertlm \\"),
        (c_cyan, True, "    --device-profile android-8gb-lpddr5"),
        (
            c_amber,
            True,
            f"[FAIL] ggufgate mobile-fit ({n_ms:.2f} ms) | NPU Delegate Risk: HIGH ({n_trig} triggers, exit 1)",
        ),
        (c_red, False, "  - MF301 [HIGH]: SELECT_TF_OPS, FlexMatMul, GATHER_ND, CUSTOM, dynamic_shape"),
        (c_amber, False, "  - MF301 [MEDIUM]: activation_dtype=fp32 bypasses INT8/INT16 NPU offload"),
        (c_muted, False, "    -> Likely silent CPU fallback (1-2 tok/s & severe thermal throttling)"),
        (c_muted, False, ""),
        (c_cyan, True, "$ ggufgate mobile-fit examples/mobile-1.5b-q4_0.gguf \\"),
        (c_cyan, True, "    --device-profile android-6gb-lpddr4x --ctx-len 2048"),
        (
            c_green,
            True,
            f"[PASS] ({f_ms:.2f} ms) | read={f_read}/{f_size} B | "
            f"{f_mem['total_footprint_gib']:.2f}/{f_mem['safe_lmk_budget_gib']:.2f} GiB | "
            f"{f_bw['decode_ceiling_at_ctx_tps']:.2f} tok/s | 0 hits (exit 0)",
        ),
        (c_amber, False, f"  Create-only guard (--out ./mf-report): E_OUTPUT_EXISTS -> exit {existing_out_exit}"),
        (c_cyan, False, "Synthetic <1 KB metadata fixtures | Pure Python 3.11+ stdlib | 0 deps | Exit 0/1/2"),
    ]

    # 12 frames totaling exactly 15,000 ms
    frame_specs: list[tuple[str, list[tuple[str, bool, str]], int, float]] = [
        ("1/3 3B Q4_K_M (6 GB LPDDR4X)", scene1[:2], 800, 0.08),
        ("1/3 3B Q4_K_M (6 GB LPDDR4X)", scene1[:5], 1100, 0.20),
        ("1/3 3B Q4_K_M (6 GB LPDDR4X)", scene1[:7], 1300, 0.32),
        ("1/3 3B Q4_K_M (6 GB LPDDR4X)", scene1, 2600, 0.48),
        ("2/3 LiteRT NPU Fallback", scene2[:3], 1000, 0.58),
        ("2/3 LiteRT NPU Fallback", scene2[:6], 2000, 0.70),
        ("3/3 1.5B Q4_0 Pass + Guard", scene2[:9], 1000, 0.80),
        ("3/3 1.5B Q4_0 Pass + Guard", scene2[:10], 1400, 0.88),
        ("3/3 1.5B Q4_0 Pass + Guard", scene2[:11], 1400, 0.94),
        ("3/3 1.5B Q4_0 Pass + Guard", scene2, 2400, 1.00),
    ]
    # Total = 800+1100+1300+2600+1000+2000+1000+1400+1400+2400 = 15,000 ms!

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

        draw.text((96, 21), f"ggufgate v{__version__} — mobile-fit Android LMK & NPU Gate", fill=c_text, font=font_title)
        pill_w = 278
        draw.rounded_rectangle([(width - pill_w - 22, 17), (width - 22, 41)], radius=10, fill="#1e293b", outline="#334155")
        draw.text((width - pill_w - 10, 22), stage_label, fill=c_cyan, font=font_small)

        y = 66
        line_h = 30
        for color, is_bold, text in lines:
            fnt = font_bold if is_bold else font
            draw.text((28, y), text, fill=color, font=fnt)
            y += line_h

        bar_y = height - 28
        draw.rounded_rectangle([(28, bar_y), (width - 28, bar_y + 8)], radius=4, fill="#1e293b")
        fill_w = max(12, int((width - 56) * progress))
        bar_color = c_green if progress >= 0.80 else (c_amber if progress >= 0.55 else c_red)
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
        emit("=== ggufgate mobile-fit offline Android LMK & NPU static gate demo ===\n")

        with tempfile.TemporaryDirectory(prefix="ggufgate_mf_demo_") as tmp:
            report_dir = Path(tmp) / "mf-report"
            h_exit, heavy_rep, h_err = _run_cli_json(
                [
                    "mobile-fit",
                    "examples/mobile-3b-q4_k_m.gguf",
                    "--device-profile",
                    "android-6gb-lpddr4x",
                    "--ctx-len",
                    "8192",
                    "--out",
                    str(report_dir),
                    "--format",
                    "json",
                ]
            )
            assert h_exit == 1, f"Expected heavy 3B exit 1, got {h_exit} stderr={h_err}"
            h_rules = set(heavy_rep["summary"]["counts_by_rule"].keys())
            assert {"MF101", "MF201"}.issubset(h_rules), f"Missing MF101/MF201: {h_rules}"

            written_names = sorted(Path(p).name for p in heavy_rep["reports_written"].values())
            h_mem = heavy_rep["memory"]
            h_bw = heavy_rep["bandwidth"]
            emit(
                "[1/4] ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf "
                "--device-profile android-6gb-lpddr4x --ctx-len 8192 --out <new-dir> "
                f"({heavy_rep['elapsed_ms']:.2f} ms)"
            )
            emit(
                f"      Result          : FAIL (exit {h_exit}) | "
                f"read={heavy_rep['stats']['header_bytes_read']}/{heavy_rep['stats']['file_size_bytes']} B | "
                f"blocking={heavy_rep['summary']['blocking_count']}/{heavy_rep['summary']['finding_count']}"
            )
            emit(
                f"      LMK Waterline   : {h_mem['total_footprint_gib']:.2f} / {h_mem['safe_lmk_budget_gib']:.2f} GiB "
                f"({h_mem['utilization_ratio'] * 100:.1f}%) [static estimate, NOT measured RSS]"
            )
            emit(
                f"      LPDDR Ceiling   : {h_bw['decode_ceiling_at_ctx_tps']:.2f} tok/s at ctx=8192 "
                f"(weight-only={h_bw['decode_ceiling_weight_only_tps']:.2f} tok/s; theoretical bound, NOT benchmark)"
            )
            emit(f"      Rule counts     : {json.dumps(heavy_rep['summary']['counts_by_rule'])}")
            for f in heavy_rep["findings"]:
                emit(
                    f"      - {f['rule_id']} [{f['severity'].upper()}] (conf={f['confidence']}) "
                    f"{f['target_symbol']} @ {f['location']}"
                )
            emit(f"      Reports written : {', '.join(written_names)} (create-only, zero-script CSP HTML)\n")

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                existing_out_exit = cli_main(
                    ["mobile-fit", "examples/mobile-1.5b-q4_0.gguf", "--out", str(report_dir)]
                )
            assert existing_out_exit == 2, f"Expected exit 2 for existing --out, got {existing_out_exit}"
            err_code = err_buf.getvalue().strip().split(":", 1)[0]

        n_exit, npu_rep, n_err = _run_cli_json(
            [
                "mobile-fit",
                "examples/mobile-npu-fallback.litertlm",
                "--device-profile",
                "android-8gb-lpddr5",
                "--format",
                "json",
            ]
        )
        assert n_exit == 1, f"Expected LiteRT NPU fallback exit 1, got {n_exit} err={n_err}"
        assert "MF301" in npu_rep["summary"]["counts_by_rule"], npu_rep["summary"]
        emit(
            "[2/4] ggufgate mobile-fit examples/mobile-npu-fallback.litertlm "
            f"--device-profile android-8gb-lpddr5 ({npu_rep['elapsed_ms']:.2f} ms)"
        )
        emit(
            f"      Result          : FAIL (exit {n_exit}) | "
            f"NPU risk={npu_rep['npu_advisory']['delegate_risk_level'].upper()} "
            f"({npu_rep['npu_advisory']['trigger_count']} triggers) | "
            f"rules={json.dumps(npu_rep['summary']['counts_by_rule'])}"
        )
        for f in npu_rep["findings"]:
            emit(f"      - {f['rule_id']} [{f['severity'].upper()}] ({f['rule_name']}) @ {f['location']}")
        emit("")

        f_exit, fit_rep, f_err = _run_cli_json(
            [
                "mobile-fit",
                "examples/mobile-1.5b-q4_0.gguf",
                "--device-profile",
                "android-6gb-lpddr4x",
                "--ctx-len",
                "2048",
                "--format",
                "json",
            ]
        )
        assert f_exit == 0 and fit_rep["summary"]["finding_count"] == 0, (
            f"Expected 1.5B Q4_0 pass, got exit={f_exit} err={f_err} findings={fit_rep.get('findings')}"
        )
        f_mem = fit_rep["memory"]
        f_bw = fit_rep["bandwidth"]
        emit(
            "[3/4] ggufgate mobile-fit examples/mobile-1.5b-q4_0.gguf "
            f"--device-profile android-6gb-lpddr4x --ctx-len 2048 ({fit_rep['elapsed_ms']:.2f} ms)"
        )
        emit(
            f"      Result          : PASS (exit {f_exit}) | "
            f"LMK={f_mem['total_footprint_gib']:.2f}/{f_mem['safe_lmk_budget_gib']:.2f} GiB "
            f"({f_mem['utilization_ratio'] * 100:.1f}%) | "
            f"ceiling={f_bw['decode_ceiling_at_ctx_tps']:.2f} tok/s | findings=0\n"
        )

        emit("[4/4] ggufgate mobile-fit examples/mobile-1.5b-q4_0.gguf --out <existing-dir>")
        emit(
            f"      Result          : UNABLE (exit {existing_out_exit}) | {err_code} — "
            "create-only guard refused existing directory"
        )

        total_ms = heavy_rep["elapsed_ms"] + npu_rep["elapsed_ms"] + fit_rep["elapsed_ms"]
        emit(
            f"\nTotal offline mobile-fit time: {total_ms:.2f} ms "
            "(synthetic <1 KB metadata fixtures, weights never loaded into RAM, zero network calls; "
            "static bounds != live Android RSS or hardware benchmark)"
        )
    finally:
        os.chdir(prev_cwd)

    if write_assets:
        assets_dir = ROOT / "docs" / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "mobile-fit-demo-transcript.txt").write_text(
            "\n".join(out_lines) + "\n", encoding="utf-8", newline="\n"
        )
        (assets_dir / "mobile-fit-demo.svg").write_text(
            _build_svg(heavy_rep, npu_rep, fit_rep), encoding="utf-8", newline="\n"
        )
        _write_demo_gif(
            assets_dir / "mobile-fit-demo.gif",
            heavy_rep,
            npu_rep,
            fit_rep,
            existing_out_exit,
        )
        print(f"\n[ASSETS] Refreshed mobile-fit transcript, SVG, and GIF in {assets_dir.as_posix()}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
