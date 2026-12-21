# Contributing to ggufgate

Thank you for helping catch unsafe, overflowing, and misaligned on-device LLM model files before they crash or compromise user devices.

## Ground Rules

1. **Zero third-party runtime dependencies**: keep `src/ggufgate/` strictly on the Python 3.11+ standard library (no `llama.cpp`, `jinja2`, `numpy`, or pip runtime packages).
2. **Never load tensor weights into RAM**: parse `.gguf`, `.pte`, and `.litertlm` files strictly with bounded `read()` and `seek()` operations (`--max-header-bytes`, `--max-entries`).
3. **Fail-closed safety guards**: reject `..` traversal, symlinks/Windows reparse points, encrypted/zip-slip/duplicate/symlink/bomb ZIP members (`exit 2`), and refuse any existing `--out` path (`E_OUTPUT_EXISTS`).
4. **Honest static estimates & compact synthetic fixtures**: clearly label RAM/KV figures as static formula estimates (never measured device RSS). Keep bundled fixtures tiny (<100 KB) and reproducible via `examples/build_fixtures.py` with zero real host paths, secrets, or proprietary models.

## Running Verification Locally

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```
