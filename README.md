# ggufgate

[![CI](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/ggufgate)](https://github.com/LeeJUNhao791/ggufgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

**Offline pre-load security, integer-overflow, and 16 KB `mmap` contract gate for on-device LLM model files (`.gguf`, `.pte`, `.litertlm`) — zero weight loading, zero runtime dependencies.**

> Install `v0.1.0` via PyPI once published (`pip install ggufgate` / `uvx ggufgate`) or from source in a fresh virtual environment (`pip install .`). GitHub tag `v0.1.0` matches `pyproject.toml` `0.1.0`; `ggufgate --version` prints `ggufgate 0.1.0`.

*Pure Python 3.11+ standard library &middot; Zero third-party runtime dependencies &middot; Bounded `seek()`/`read()` header parsing &middot; Cross-platform (Linux, macOS, Windows)*

[Offline demo output](docs/assets/ggufgate-demo-transcript.txt) &middot; [Synthetic fixture builder](examples/build_fixtures.py) — *15-second terminal GIF and overview SVG are rendered from real offline CLI executions on tiny synthetic bundled GGUF fixtures (<20 KB), not real multi-GB LLM weights or device runs.*

![ggufgate 15-second offline on-device LLM pre-load gate demo](docs/assets/ggufgate-demo.gif)

![ggufgate catches GGUF overflow, 16 KB mmap misalignment, and Jinja2 SSTI vs clean pass](docs/assets/ggufgate-demo.svg)

---

## Why `ggufgate`?

On-device LLM engines (`llama.cpp`, ExecuTorch, LiteRT-LM) parse untrusted model headers directly in C++ JNI code, `mmap()` multi-GB tensor regions straight into process memory, and frequently feed `tokenizer.chat_template` into Jinja2-like formatters. A single malformed model can trigger a `SIGSEGV`/heap overflow from an out-of-bounds tensor offset, fail Android 16 KB (`16384 B`) page-aligned `mmap` due to default `general.alignment=32`, execute SSTI gadgets like `__subclasses__()` in a template engine, hide invisible BiDi/zero-width overrides, or blow past foreground mobile RAM budgets.

`ggufgate` runs a deterministic, read-only offline gate using only bounded header reads and the Python standard library:

1. **`GG1xx` GGUF binary header, overflow & 16 KB `mmap` guard** — Accepts GGUF v2/v3 (rejects v1/bad magic/truncated headers), caps `tensor_count`/`metadata_kv_count`/string/array/dimension lengths against integer overflow, flags duplicate keys/tensors, detects tensor byte-range overlap or EOF overflow, and validates `general.alignment` & computed `tensor_data_offset` against Android 16 KB (`16384 B`) pages.
2. **`GG2xx` `tokenizer.chat_template` SSTI & hidden directive audit** — Statically scans GGUF and `.litertlm` chat templates (without ever executing Jinja2) for dunder/reflection SSTI gadgets (`__class__`, `__mro__`, `__subclasses__`, `__globals__`, `os.popen`, `eval(`, `lipsum`, `cycler`, `joiner`, `namespace(`, `attr(`), zero-width/BiDi/Unicode-tag smuggling, and hidden imperative prompt-override or rogue `<tool_call>` payloads.
3. **`GG3xx` edge quantization, static RAM budget & container sanity** — Checks GGML quant enum IDs (`F32`, `F16`, `Q4_0`, `Q4_K`, `IQ4_XS`, etc., flagging unknown/deprecated IDs & mobile-heavy tensors), estimates static weights + FP16 KV-cache RAM against device profiles (`android-6gb-16k`, `android-8gb-16k`, `android-12gb-16k`, `desktop-16gb`), and runs fail-closed header/ZIP safety validation for `.pte` and `.litertlm`.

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
python -B examples/run_demo.py
```

### Source / editable install

```bash
python -m pip install --no-deps -e .
ggufgate --version
```

### Core CLI Workflow

```bash
# 1. Catch EOF overflow, 16 KB misalignment & SSTI gadget (exits 1) + create-only reports
ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out ./ggufgate-report

# 2. Verify a 16 KB-aligned clean GGUF passes (exits 0)
ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k

# 3. Inspect target profiles or emit JSON/Markdown/HTML directly to stdout
ggufgate profiles
ggufgate scan path/to/model.litertlm --profile android-6gb-16k --format json --fail-on high
```

---

## Deterministic Rule Table (`GG101`–`GG303`)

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
| `GG302` | `GG3xx` | high / medium | heuristic | Static weights + FP16 KV-cache + overhead estimate exceeds (`high`) or consumes >85% (`medium`) of the target profile foreground RAM budget (*NOT measured device RSS*). |
| `GG303` | `GG3xx` | high / medium | high | Fail-closed container sanity failures for `.pte` (`ET12`/`eh00` bounds & 16 KB segment alignment) and `.litertlm` (ZIP payload/JSON validity or `LITERTLM` binary bounds/alignment). |

---

## CLI Reference & Three-State Exit Contract

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `ggufgate scan <target>` | Read-only bounded gate scan of `.gguf`, `.pte`, or `.litertlm` | `--profile <name>`, `--out <new-dir>`, `--format json\|md\|html\|all`, `--fail-on high\|medium\|low`, `--max-header-bytes N`, `--max-entries N` |
| `ggufgate profiles` | List built-in target RAM budget & `mmap` alignment profiles | `--format text\|json` |
| `ggufgate --version` | Print installed version (`ggufgate 0.1.0`) and exit `0` | — |

### Three-State Exit Contract

| Exit | Status | Meaning |
| :---: | :---: | :--- |
| `0` | `pass` | No blocking findings at or above `--fail-on` (default `medium`), `profiles` succeeded, or `--version` succeeded. |
| `1` | `fail` | Target inspected; at least one `GG101`–`GG303` finding met or exceeded `--fail-on` (includes corrupt/poisoned `.gguf` headers, misaligned `mmap`, SSTI gadgets, and `.pte`/`.litertlm` sanity failures). |
| `2` | `unable` | Invalid CLI args, unknown profile, missing/empty/unsupported/unreadable file, path traversal (`..`), symlink/Windows reparse point, encrypted/zip-slip/duplicate/symlink/bomb ZIP members in `.litertlm`, or existing `--out` path refused (`E_OUTPUT_EXISTS`). |

---

## Target Profiles (Static Budgets, NOT Measured RSS)

| Profile | Foreground Budget | Assumed Overhead | `mmap` Page | Enforce 16 KB |
| :--- | :---: | :---: | :---: | :---: |
| `android-6gb-16k` | `2,560 MiB` | `512 MiB` | `16,384 B` | Yes |
| `android-8gb-16k` *(default)* | `3,584 MiB` | `640 MiB` | `16,384 B` | Yes |
| `android-12gb-16k` | `5,632 MiB` | `768 MiB` | `16,384 B` | Yes |
| `desktop-16gb` | `12,288 MiB` | `1,024 MiB` | `4,096 B` | Advisory (`low`) |

---

## Honest Offline Provenance & Boundaries

`ggufgate` is intentionally lightweight, offline, and deterministic. Know its exact boundaries:

- **Synthetic bundled demo**: `examples/poisoned-q4.gguf` and `examples/clean-q4.gguf` (<20 KB each), the transcript, SVG, and 15-second GIF are built deterministically by `examples/build_fixtures.py` and rendered from real local CLI runs via `examples/run_demo.py` — never proprietary weights, private host paths, or network calls.
- **Static estimates vs measured runtime**: `GG302` computes `weights + 2 * layers * ctx * kv_heads * head_dim * 2 (FP16) + overhead` purely from header metadata. It is a **static pre-load estimate, NOT measured device RSS**, and does not model LoRA adapters, speculative drafts, or quantized KV caches. Always benchmark peak memory on real target hardware.
- **Bounded reads & fail-closed guards**: Never loads multi-GB weights into RAM; reads only bounded header/metadata/tensor tables via `seek()`/`read()`. `--out <new-dir>` writes `report.json`, `report.md`, and `report.html` strictly create-only (`O_CREAT | O_EXCL`). Rejects `..`, symlinks/reparse points, and unsafe ZIP members (`exit 2`).
- **Mandatory redaction & zero-script CSP HTML**: Redacts OS home paths (`C:\Users\*`, `D:/Users/*`, `/Users/*`, `/home/*`) to `<USER_HOME>` and secret prefixes (`sk-`, `hf_`, `ghp_`, `github_pat_`, `AKIA`, `ASIA`, `AIza`, `xoxb-`) to `<REDACTED_SECRET>` across stdout, stderr, JSON, Markdown, and zero-script CSP-hardened HTML (`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; script-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';`).

---

## Verification

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).
