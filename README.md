# ggufgate

[![CI](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/ggufgate)](https://github.com/LeeJUNhao791/ggufgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

**Offline pre-load security, 16 KB `mmap`, and Android LPDDR / NPU `mobile-fit` static gate for on-device LLM model files (`.gguf`, `.pte`, `.litertlm`) — zero weight loading, zero runtime dependencies.**

> Install `v0.2.0` via PyPI once published (`pip install ggufgate` / `uvx ggufgate`) or from source in a fresh virtual environment (`pip install .`). GitHub tag `v0.2.0` matches `pyproject.toml` `0.2.0`; `ggufgate --version` prints `ggufgate 0.2.0`.

*Pure Python 3.11+ standard library &middot; Zero third-party runtime dependencies &middot; Bounded `seek()`/`read()` header parsing &middot; Cross-platform (Linux, macOS, Windows)*

### New in `v0.2.0`: `ggufgate mobile-fit` (Android LMK Memory Waterline, LPDDR Ceiling & NPU Fallback Gate)

[Mobile-fit offline transcript](docs/assets/mobile-fit-demo-transcript.txt) &middot; [Synthetic fixture builder](examples/build_fixtures.py) — *15-second terminal GIF and overview SVG are rendered from real offline CLI runs on tiny (<1 KB) synthetic metadata fixtures, not real multi-GB weights, live Android RSS, or hardware benchmarks.*

![ggufgate v0.2.0 mobile-fit 15-second offline Android LMK & NPU static gate demo](docs/assets/mobile-fit-demo.gif)

![ggufgate mobile-fit compares 3B Q4_K_M OOM/bandwidth fail vs 1.5B Q4_0 clean pass on Android 6 GB LPDDR4X](docs/assets/mobile-fit-demo.svg)

### Pre-Load Security & 16 KB `mmap` Gate: `ggufgate scan`

[Scan offline transcript](docs/assets/ggufgate-demo-transcript.txt) &middot; [Synthetic fixture builder](examples/build_fixtures.py) — *15-second terminal GIF and overview SVG are rendered from real offline CLI executions on tiny synthetic bundled GGUF fixtures (<20 KB).*

![ggufgate 15-second offline on-device LLM pre-load gate demo](docs/assets/ggufgate-demo.gif)

![ggufgate catches GGUF overflow, 16 KB mmap misalignment, and Jinja2 SSTI vs clean pass](docs/assets/ggufgate-demo.svg)

---

## Why `ggufgate`?

On-device LLM engines (`llama.cpp`, ExecuTorch, LiteRT-LM) parse untrusted model headers directly in C++ JNI code, `mmap()` multi-GB tensor regions straight into process memory, feed `tokenizer.chat_template` into Jinja2-like formatters, and compete with Android's Low Memory Killer (LMK), tight LPDDR memory bandwidth, and brittle mobile NPU delegates (NNAPI / Qualcomm QNN HTP / MediaTek APU). Shipping an unchecked model can trigger a `SIGSEGV`, fail Android 16 KB (`16384 B`) `mmap`, execute SSTI gadgets like `__subclasses__()`, crash under Android LMK OOM at 8K context, crawl below usable tok/s on LPDDR4X, or silently fall back from NPU to CPU at `1–2 tok/s`.

`ggufgate` runs a deterministic, read-only offline gate using only bounded header reads and the Python standard library:

1. **`MF1xx` Android LMK OOM & Memory Waterline (`mobile-fit`)** — Computes exact KV-cache footprints at `--ctx-len` & `--kv-quant` (`fp16`, `q8_0`, `q4_0`), tensor-table weight working sets, and static runtime/activation scratch against transparent Android safe LMK budgets (`android-6gb-lpddr4x`, `android-8gb-lpddr5`, `android-12gb-lpddr5x`, or `custom`).
2. **`MF2xx` LPDDR Bandwidth Decode Ceiling & Mobile ARM Quant Fit (`mobile-fit`)** — Estimates theoretical memory-bandwidth-bound decode ceilings at 70% sustained LPDDR utilization (honestly labeled as a theoretical upper bound, not a hardware benchmark) and flags unquantized FP32/FP16/BF16 or exotic/fragmented i-quants forfeiting ARM NEON/dotprod `Q4_0` online repacking.
3. **`MF3xx` LiteRT / NPU Delegate Silent CPU Fallback Advisories (`mobile-fit`)** — Statically inspects `.litertlm`, `.pte`, and `.gguf` operator/metadata keys for `SELECT_TF_OPS`/`Flex*`, `CUSTOM` ops, `GATHER_ND`/`SCATTER_ND`/`UNIQUE`, dynamic-shape attention, sparse MoE routing, exotic RoPE scaling (`yarn`/`ntk`/`longrope`), and non-INT8/INT4 activations.
4. **`GG1xx` GGUF binary header, overflow & 16 KB `mmap` guard (`scan`)** — Accepts GGUF v2/v3 (rejects v1/bad magic/truncated headers), caps `tensor_count`/`metadata_kv_count`/string/array/dimension lengths against integer overflow, flags duplicate keys/tensors, detects tensor byte-range overlap or EOF overflow, and validates `general.alignment` & computed `tensor_data_offset` against Android 16 KB (`16384 B`) pages.
5. **`GG2xx` `tokenizer.chat_template` SSTI & hidden directive audit (`scan`)** — Statically scans GGUF and `.litertlm` chat templates (without ever executing Jinja2) for dunder/reflection SSTI gadgets (`__class__`, `__subclasses__`, `__globals__`, `os.popen`, `eval(`, `lipsum`, `cycler`, `joiner`, `namespace(`, `attr(`), zero-width/BiDi/Unicode-tag smuggling, and hidden prompt-override or rogue `<tool_call>` payloads.
6. **`GG3xx` edge quantization, static RAM budget & container sanity (`scan`)** — Checks GGML quant enum IDs (`F32`, `F16`, `Q4_0`, `Q4_K`, `IQ4_XS`, etc.), estimates static weights + FP16 KV-cache RAM against `scan` device profiles, and runs fail-closed header/ZIP safety validation for `.pte` and `.litertlm`.

---

## 15-Second Quickstart

### Install from PyPI (once published)

```bash
# Install into a virtual environment, or run ephemerally with uvx
pip install ggufgate
uvx ggufgate --version
```

### Run without installing

```bash
PYTHONPATH=src python -B -m ggufgate --version
python -B examples/run_mobile_fit_demo.py
python -B examples/run_demo.py
```

### Source / editable install

```bash
python -m pip install --no-deps -e .
ggufgate --version
```

### Core CLI Workflow

```bash
# 1. Catch Android 6 GB LMK OOM + LPDDR4X decode bottleneck at 8K ctx (exits 1) + create-only reports
ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf --device-profile android-6gb-lpddr4x --ctx-len 8192 --out ./mf-report

# 2. Catch LiteRT-LM NPU delegate silent CPU fallback triggers (exits 1)
ggufgate mobile-fit examples/mobile-npu-fallback.litertlm --device-profile android-8gb-lpddr5

# 3. Verify a 1.5B Q4_0 GGUF fits cleanly on Android 6 GB LPDDR4X at 2K ctx (exits 0)
ggufgate mobile-fit examples/mobile-1.5b-q4_0.gguf --device-profile android-6gb-lpddr4x --ctx-len 2048

# 4. Run custom hardware bounds or quantize KV cache to q8_0 / q4_0
ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf --device-profile custom --ram-gb 10 --bandwidth-gbps 60 --ctx-len 8192 --kv-quant q4_0

# 5. Run v0.1.0 pre-load security, overflow & 16 KB mmap scan (100% backward compatible)
ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out ./ggufgate-report
ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k
ggufgate profiles
```

---

## Deterministic Rule Tables

### `mobile-fit` Rules (`MF101`–`MF301`)

| Rule ID | Family | Severity | Confidence | What It Catches |
| :---: | :---: | :---: | :---: | :--- |
| `MF101` | `MF1xx` | high | heuristic | Projected peak footprint (`weights + KV(ctx, kv_quant) + runtime/activation scratch`) exceeds target device safe Android LMK budget (high OOM kill risk). |
| `MF102` | `MF1xx` | medium | heuristic / high | Projected peak footprint sits in the `>= 85%` warning headroom zone of safe LMK budget, or requested `--ctx-len` exceeds model declared `context_length`. |
| `MF201` | `MF2xx` | high | heuristic | Theoretical LPDDR memory-bandwidth decode ceiling (`effective_bw_gbps / ((weights + kv) / 1e9)`) drops below `--min-tps` (default `5.0 tok/s`). |
| `MF202` | `MF2xx` | medium | high / heuristic | Unquantized FP32/FP16/BF16 weights or exotic/high-fragmentation/unaligned i-quant & ternary layouts that forfeit ARM NEON/dotprod `Q4_0` online-repacking speedups. |
| `MF301` | `MF3xx` | high / medium | high / heuristic | Mobile NPU delegate (NNAPI / QNN HTP / MediaTek APU) silent CPU fallback triggers: `SELECT_TF_OPS`/`Flex*`, `CUSTOM`, `GATHER_ND`/`SCATTER_ND`, dynamic shapes (`high`), plus sparse MoE routing, exotic RoPE scaling, or FP32/BF16 activations (`medium`). |

### `scan` Rules (`GG101`–`GG303`)

| Rule ID | Family | Severity | Confidence | What It Catches |
| :---: | :---: | :---: | :---: | :--- |
| `GG101` | `GG1xx` | high | high | Invalid GGUF magic, unsupported/corrupt version (v1 rejected; v2/v3 accepted), invalid bool/value type, or truncated header. |
| `GG102` | `GG1xx` | high | high | Absurd `tensor_count`/`metadata_kv_count`/string/array/dimension caps, uint64 overflow, overlapping tensor ranges, or offsets extending past EOF (`SIGSEGV` risk). |
| `GG103` | `GG1xx` | high | high | Duplicate GGUF metadata keys or duplicate tensor names creating parser-confusion or weight-shadowing risk. |
| `GG104` | `GG1xx` | high / low | high | Non-power-of-two `general.alignment` (`high`), `tensor_data_offset` past EOF (`high`), or misalignment vs 16 KB (`16384 B`) `mmap` (`high` on `android-*-16k`, `low` on `desktop-16gb`). |
| `GG201` | `GG2xx` | high / medium | high / heuristic | Jinja2 SSTI/RCE gadgets (`__class__`, `__subclasses__`, `__globals__`, `os.popen`, `eval(`, `exec(`, `lipsum`, `cycler`, `joiner`, `attr(` dunders, `namespace(`) in `tokenizer.chat_template`. |
| `GG202` | `GG2xx` | medium | heuristic | Zero-width, invisible formatting, BiDi override, or Unicode Tag (`U+E0000`–`U+E007F`) smuggling characters inside templates or description metadata. |
| `GG203` | `GG2xx` | high / medium | heuristic | Hidden imperative system-prompt overrides, `curl`/`wget` URLs, exfiltration directives, or rogue `<tool_call>` payloads in templates/comments/metadata. |
| `GG301` | `GG3xx` | high / medium | high / heuristic | Unknown or deprecated `ggml_type` enum IDs (`high`), unaligned quantized tensor block counts (`high`), or mobile-heavy `F32`/`F64`/`I32`/`I64` weights under mobile profiles (`medium`). |
| `GG302` | `GG3xx` | high / medium | heuristic | Static weights + FP16 KV-cache + overhead estimate exceeds (`high`) or consumes >85% (`medium`) of the `scan` target profile foreground RAM budget (*NOT measured device RSS*). |
| `GG303` | `GG3xx` | high / medium | high | Fail-closed container sanity failures for `.pte` (`ET12`/`eh00` bounds & 16 KB segment alignment) and `.litertlm` (ZIP payload/JSON validity or `LITERTLM` binary bounds/alignment). |

---

## CLI Reference & Three-State Exit Contract

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `ggufgate mobile-fit <model>` | Static Android LMK memory waterline, LPDDR ceiling & NPU fallback gate | `--device-profile android-6gb-lpddr4x\|android-8gb-lpddr5\|android-12gb-lpddr5x\|custom`, `--ctx-len 2048`, `--kv-quant fp16\|q8_0\|q4_0`, `--min-tps 5.0`, `--ram-gb N`, `--bandwidth-gbps N`, `--format text\|json\|markdown\|html`, `--out <new-dir>`, `--fail-on high\|medium\|low` |
| `ggufgate scan <target>` | Read-only bounded security, overflow & 16 KB `mmap` gate of `.gguf`, `.pte`, `.litertlm` | `--profile <name>`, `--out <new-dir>`, `--format json\|md\|html\|all`, `--fail-on high\|medium\|low`, `--max-header-bytes N`, `--max-entries N` |
| `ggufgate profiles` | List built-in `scan` and `mobile-fit` device profiles | `--format text\|json`, `--kind scan\|mobile-fit\|all` |
| `ggufgate --version` | Print installed version (`ggufgate 0.2.0`) and exit `0` | — |

### Three-State Exit Contract

| Exit | Status | Meaning |
| :---: | :---: | :--- |
| `0` | `pass` | No blocking findings at or above `--fail-on` (default `medium`), `profiles` succeeded, or `--version` succeeded. |
| `1` | `fail` | Target inspected; at least one `MF101`–`MF301` (`mobile-fit`) or `GG101`–`GG303` (`scan`) finding met or exceeded `--fail-on`. |
| `2` | `unable` | Invalid CLI args, unknown profile, missing/empty/unsupported/unreadable file, malformed header (`mobile-fit`), path traversal (`..`), symlink/Windows reparse point, encrypted/zip-slip/duplicate/symlink/bomb ZIP members, or existing `--out` refused (`E_OUTPUT_EXISTS`). |

---

## Target Device Profiles (Static Bounds, NOT Measured RSS or Live Benchmarks)

### `mobile-fit` Android LPDDR Profiles

| Device Profile | Total RAM | OS+App+WebView Baseline | Safe LMK Budget | Peak LPDDR BW | Effective BW (70%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `android-6gb-lpddr4x` | `6.0 GB` | `2.90 GB` | `3.10 GiB` | `34.0 GB/s` | `23.8 GB/s` |
| `android-8gb-lpddr5` *(default)* | `8.0 GB` | `3.40 GB` | `4.60 GiB` | `51.0 GB/s` | `35.7 GB/s` |
| `android-12gb-lpddr5x` | `12.0 GB` | `4.50 GB` | `7.50 GiB` | `68.0 GB/s` | `47.6 GB/s` |
| `custom` | `--ram-gb N` | `min(0.48R, 1.70 + 0.22R)` | `R - baseline` | `--bandwidth-gbps N` | `0.70 * peak` |

- **Exact KV Cache formula**: `2 * n_layers * n_kv_heads * head_dim * ctx_len * bytes_per_kv_elem` (generalized to `key_dim + value_dim` when asymmetric), with exact GGML block ratios: `fp16 = 2.0 B/elem`, `q8_0 = 34/32 (1.0625) B/elem`, `q4_0 = 18/32 (0.5625) B/elem`.
- **Theoretical LPDDR decode ceiling**: `effective_bw_gbps / ((weight_bytes + kv_cache_bytes) / 1e9)` (plus `weight-only = effective_bw_gbps / (weight_bytes / 1e9)`), assuming 70% sustained mobile LPDDR utilization. This is an **upper bound on memory-bandwidth-limited decode, NOT a live hardware benchmark** — real tok/s is lower under compute overhead and thermal throttling.

### `scan` Profiles

| Profile | Foreground Budget | Assumed Overhead | `mmap` Page | Enforce 16 KB |
| :--- | :---: | :---: | :---: | :---: |
| `android-6gb-16k` | `2,560 MiB` | `512 MiB` | `16,384 B` | Yes |
| `android-8gb-16k` *(default)* | `3,584 MiB` | `640 MiB` | `16,384 B` | Yes |
| `android-12gb-16k` | `5,632 MiB` | `768 MiB` | `16,384 B` | Yes |
| `desktop-16gb` | `12,288 MiB` | `1,024 MiB` | `4,096 B` | Advisory (`low`) |

---

## Honest Offline Provenance & Boundaries

`ggufgate` is intentionally lightweight, offline, and deterministic. Know its exact boundaries:

- **Synthetic bundled demos**: All bundled fixtures (`examples/poisoned-q4.gguf`, `examples/clean-q4.gguf`, `examples/mobile-3b-q4_k_m.gguf`, `examples/mobile-1.5b-q4_0.gguf`, `examples/mobile-npu-fallback.litertlm`), transcripts, SVGs, and 15-second GIFs are built deterministically by `examples/build_fixtures.py` and rendered from real local CLI runs via `examples/run_demo.py` and `examples/run_mobile_fit_demo.py` — never proprietary weights, private host paths, or network calls.
- **Static estimates vs live Android telemetry**: Both `mobile-fit` (`MF1xx`/`MF2xx`) and `scan` (`GG302`) compute static pre-load waterlines and theoretical LPDDR ceilings purely from header/tensor metadata. They are **NOT measured Android RSS and NOT live hardware benchmarks**, and do not replace on-device profiling for LoRA adapters, thermal throttling, or vendor NPU driver bugs.
- **Bounded reads & fail-closed guards**: Never loads multi-GB weights into RAM; reads only bounded header/metadata/tensor tables (and bounded <=256 KiB op prefixes for LiteRT/PTE) via `seek()`/`read()`. `--out <new-dir>` writes `report.json`, `report.md`, and `report.html` strictly create-only (`O_CREAT | O_EXCL`). Rejects `..`, symlinks/reparse points, and unsafe ZIP members (`exit 2`).
- **Mandatory redaction & zero-script CSP HTML**: Redacts OS home paths (`C:\Users\*`, `D:/Users/*`, `/Users/*`, `/home/*`) to `<USER_HOME>` and secret prefixes (`sk-`, `hf_`, `ghp_`, `github_pat_`, `AKIA`, `ASIA`, `AIza`, `xoxb-`) to `<REDACTED_SECRET>` across stdout, stderr, JSON, Markdown, and zero-script CSP-hardened HTML (`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; script-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';`).

---

## Verification

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
python -B examples/run_mobile_fit_demo.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).
