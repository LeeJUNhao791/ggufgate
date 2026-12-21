---
name: Feature request
about: Suggest a new on-device LLM model gate rule or safety enhancement aligned with ggufgate's zero-dependency design
title: "[feat] "
labels: enhancement
---

## Problem Statement
Describe the `.gguf`, `.pte`, or `.litertlm` security, overflow, alignment, or RAM-budget gap.

## Proposed CLI / Rule Design
Include proposed rule ID (`GG1xx` / `GG2xx` / `GG3xx`), severity, confidence level, exit codes (`0` / `1` / `2`), and remediation wording.

## Scope Check
- [ ] Works 100% offline with Python 3.11+ standard library only (no `llama.cpp`, `jinja2`, or pip runtime deps).
- [ ] Never loads multi-GB tensor weights into RAM (bounded header/seek reads only).
- [ ] Preserves fail-closed bounds, symlink/zip-slip/zip-bomb rejection, create-only `--out` safety, and `<USER_HOME>` + `<REDACTED_SECRET>` redaction.
