# Changelog

All notable changes to `ggufgate` are documented in this file.

## [v0.2.0] - 2026-12-25

Adds the **`ggufgate mobile-fit`** static Android LPDDR memory waterline, theoretical decode bandwidth ceiling, and LiteRT/NPU delegate fallback gate (`0.2.0` in `pyproject.toml`; `ggufgate --version` outputs `ggufgate 0.2.0`), preserving 100% backward compatibility with all `v0.1.0` `scan` / `profiles` commands and rules.

### Added
- **New `ggufgate mobile-fit` subcommand** (pure Python 3.11+ stdlib, zero runtime dependencies, 100% offline, strictly read-only, never loads model weights into RAM) with `--device-profile android-6gb-lpddr4x|android-8gb-lpddr5|android-12gb-lpddr5x|custom`, `--ctx-len`, `--kv-quant fp16|q8_0|q4_0`, `--min-tps`, `--ram-gb`, `--bandwidth-gbps`, `--format text|json|markdown|html`, `--out <new-dir>`, and `--fail-on high|medium|low`.
- **`MF1xx` Android LMK OOM & Memory Waterline Gate**: Computes exact KV cache footprints (`2 * n_layers * n_kv_heads * head_dim * ctx_len * bytes_per_kv_elem` with exact GGML ratios `fp16=2.0`, `q8_0=34/32`, `q4_0=18/32`), tensor-table weight working sets, and static runtime/activation scratch against documented Android safe LMK budgets (`3.10 GiB` on 6 GB, `4.60 GiB` on 8 GB, `7.50 GiB` on 12 GB, or `custom`). Flags LMK budget overrun (`MF101`, `high`) and `>=85%` warning headroom or `--ctx-len` exceeding model `context_length` (`MF102`, `medium`).
- **`MF2xx` LPDDR Bandwidth Theoretical Decode Ceiling & Mobile ARM Quant Kernel Fit**: Computes transparent theoretical memory-bandwidth decode ceilings using a 70% sustained LPDDR utilization factor (`android-6gb-lpddr4x` 34 GB/s -> 23.8 GB/s, `android-8gb-lpddr5` 51 GB/s -> 35.7 GB/s, `android-12gb-lpddr5x` 68 GB/s -> 47.6 GB/s) — explicitly labeled as a theoretical upper bound, NOT a live hardware benchmark. Flags ceilings below `--min-tps` (`MF201`, `high`) and unquantized `F32`/`F16`/`BF16` or exotic/fragmented i-quant/ternary layouts forfeiting ARM NEON/dotprod `Q4_0` repacking (`MF202`, `medium`).
- **`MF3xx` LiteRT / NPU Delegate Silent CPU Fallback Advisories (`MF301`)**: Statically scans `.litertlm` / `.pte` operator/metadata sections and `.gguf` architecture keys for `SELECT_TF_OPS`/`Flex*`, `CUSTOM` ops, `GATHER_ND`/`SCATTER_ND`/`UNIQUE`, dynamic-shape attention (`high`), plus sparse MoE routing, exotic RoPE scaling (`yarn`/`ntk`/`longrope`/`dynamic`/`su`/`llama3`), and non-INT8/INT4 activations (`medium`).
- **Create-only `mobile-fit` report bundle & strict `0`/`1`/`2` exit contract**: Emits redacted `report.json`, PR-ready `report.md`, and zero-script CSP-hardened `report.html`, refusing existing `--out` directories (`E_OUTPUT_EXISTS`), symlinks, traversal, and malformed headers with exit `2`.
- **Tiny synthetic fixtures, 15-second demo assets & unit tests**: Added `<1 KB` header-only fixtures (`examples/mobile-3b-q4_k_m.gguf`, `examples/mobile-1.5b-q4_0.gguf`, `examples/mobile-npu-fallback.litertlm`), `examples/run_mobile_fit_demo.py`, `docs/assets/mobile-fit-demo.{gif,svg}` + verbatim transcript, `ggufgate profiles --kind mobile-fit`, and `tests/test_mobile_fit.py`.
- **PyPI OIDC Trusted Publishing & Packaging Alignment (carried from `aefbf9b`)**: Added `.github/workflows/publish-pypi.yml` with GitHub Actions OIDC Trusted Publishing + build/twine/wheel smoke verification and attestations, migrated `pyproject.toml` to PEP 639 `license` / `license-files`, and streamlined the macOS CI matrix alongside Ubuntu/Windows Python 3.11–3.13.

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
