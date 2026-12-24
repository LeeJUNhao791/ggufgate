# Changelog

All notable changes to `ggufgate` are documented in this file.

## [v0.1.0] - 2026-12-24

First stable release (`0.1.0` in `pyproject.toml`; `ggufgate --version` outputs `ggufgate 0.1.0`).

### Changed
- Promoted `v0.1.0-preview.1` to stable `v0.1.0` after full unit-test (26/26), three-state exit contract (`0`/`1`/`2`), bounded header-only GGUF/PTE/LiteRT-LM parsing, `<USER_HOME>`/`<REDACTED_SECRET>` redaction, and zero-script CSP HTML report verification.
- Updated release badges, SVG version badge, and packaging metadata (`pyproject.toml` `0.1.0`, `Development Status :: 4 - Beta`).

## [v0.1.0-preview.1] - 2026-12-21

### Added
- **Pure-stdlib offline CLI (`ggufgate`)** with strict 3-state exit contract (`0` pass, `1` blocking findings at/above `--fail-on`, `2` invalid args/unsafe input/container bomb/refuse-overwrite), `ggufgate profiles`, and `ggufgate --version` (`ggufgate 0.1.0-preview.1`).
- **Bounded header-only `.gguf` parser (`GG1xx`)**: Rejects invalid magic/v1/corrupt headers (`GG101`), catches `tensor_count`/`metadata_kv_count`/string/array/dimension integer overflows and tensor range overlaps or past-EOF extents (`GG102`), flags duplicate metadata keys and tensor names (`GG103`), and enforces `general.alignment` & computed `tensor_data_offset` alignment for Android 16 KB (`16384 B`) `mmap` (`GG104`).
- **Static `tokenizer.chat_template` audit (`GG2xx`)**: Detects Jinja2 SSTI/sandbox-escape gadgets (`GG201`), zero-width/BiDi/Unicode-tag smuggling characters (`GG202`), and hidden imperative prompt-override or rogue `<tool_call>` directives (`GG203`) without ever evaluating Jinja2.
- **Edge quantization, static RAM budget & container checks (`GG3xx`)**: Supports `android-6gb-16k`, `android-8gb-16k`, `android-12gb-16k`, and `desktop-16gb` profiles checking GGML quant enum IDs & mobile-heavy types (`GG301`), static weights + FP16 KV-cache budget estimates (`GG302`, explicitly labeled non-RSS), and fail-closed header/ZIP sanity checks for `.pte` and `.litertlm` (`GG303`).
- **Create-only redacted report bundle (`--out <new-dir>`)**: `report.json`, PR-ready `report.md`, and zero-script CSP-hardened `report.html` (`--format json|md|html|all`).
- **Synthetic offline fixtures, demo assets & CI**: `examples/build_fixtures.py` (`poisoned-q4.gguf` and `clean-q4.gguf`, both <100 KB), `examples/run_demo.py`, `docs/assets/ggufgate-demo.{gif,svg}` + transcript, unit tests across all rule families and safety guards, and GitHub Actions matrix (Linux, macOS, Windows; Python 3.11–3.13).
