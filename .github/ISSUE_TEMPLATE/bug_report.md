---
name: Bug report
about: Report a reproducible parser bug, false positive/negative, or safety issue in ggufgate
title: "[bug] "
labels: bug
---

## Summary
A concise description of the unexpected behavior.

## Minimal Synthetic Reproduction
Provide a minimal synthetic `.gguf`, `.pte`, or `.litertlm` snippet (no proprietary models, credentials, or private host paths) and exact `ggufgate` command:

```bash
PYTHONPATH=src python -B -m ggufgate scan ...
```

## Expected vs Actual Behavior
- **Expected** (including exit code `0` / `1` / `2` and rule IDs `GG101`–`GG303`):
- **Actual**:

## Environment
- OS:
- Python version:
- `ggufgate --version`:
