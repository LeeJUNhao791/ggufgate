# Security Policy

## Scope

`ggufgate` is an offline, deterministic pre-load gate for on-device LLM model files (`.gguf`, `.pte`, and `.litertlm`). It never executes model code, never renders untrusted Jinja2 templates, never loads multi-GB tensor weights into RAM, never mutates input artifacts, and makes zero network calls.

### Security Guarantees & Known Boundaries

- **Bounded header-only reads**: GGUF parsing reads only headers, metadata KV entries, and tensor info tables using `seek()` and bounded `read()` capped by `--max-header-bytes` (default 64 MiB). Non-retained string arrays (such as huge token vocabularies) are skipped via `seek()` after length bounds validation.
- **Fail-closed container & path guards**: Rejects `..` path traversal, POSIX symlinks, Windows reparse points/junctions, empty/unsupported files, unknown profiles, and existing `--out` directories (`exit 2`). For `.litertlm` ZIP containers, rejects zip-slip, absolute/drive paths, duplicate/case-colliding member names, symlink entries, encrypted entries, and decompression-amplification bombs (`exit 2`).
- **Mandatory redaction & zero-script CSP HTML**: All outputs (`stdout`, `stderr`, `report.json`, `report.md`, `report.html`) redact OS user home paths (`C:\Users\*`, `D:/Users/*`, `/Users/*`, `/home/*`) to `<USER_HOME>`, scrub recognized secret prefixes (`sk-`, `hf_`, `ghp_`, `github_pat_`, `AKIA`, `ASIA`, `AIza`, `xoxb-`) to `<REDACTED_SECRET>`, escape HTML entities, and enforce `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; script-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';` in `report.html`.
- **Static analysis boundary**: `GG2xx` template scans detect known SSTI/smuggling/override patterns statically without executing Jinja2. `GG302` RAM/KV budget figures are static formula estimates from metadata, not measured device RSS. `.pte` and `.litertlm` checks perform header/container sanity validation rather than full graph deserialization. Always validate final builds on target hardware.

## Reporting a Vulnerability

Please report parser crashes, integer-overflow bypasses, ZIP/path-traversal escapes, or redaction leaks via GitHub Security Advisories with a minimal synthetic reproduction containing no proprietary models, credentials, or host paths.
