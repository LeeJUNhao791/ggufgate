"""Static audit of tokenizer.chat_template Jinja2 SSTI gadgets, Unicode smuggling, and hidden directives."""

from __future__ import annotations

import re

from ggufgate.models import Finding, SEVERITY_RANK

# High-confidence Jinja2 SSTI / Python sandbox escape / RCE patterns.
_SSTI_HIGH_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "dunder_traversal",
        re.compile(
            r"__(?:class|mro|bases|subclasses|globals|builtins|import|dict|"
            r"getattribute|getattr|code|closure|reduce|reduce_ex|init_subclass|"
            r"wrapped|func_globals|im_func)__"
        ),
        "Python dunder attribute traversal used in Jinja2 SSTI sandbox escapes.",
    ),
    (
        "dunder_init_call",
        re.compile(r"\.__init__\b|\|\s*attr\(\s*['\"]__init__['\"]\s*\)"),
        "Chained `__init__` access commonly used to reach `__globals__`.",
    ),
    (
        "attr_dunder_filter",
        re.compile(r"\|\s*attr\(\s*['\"][^'\"]*__[^'\"]*['\"]\s*\)|\battr\(\s*['\"][^'\"]*__[^'\"]*['\"]\s*\)"),
        "Jinja2 `attr()` filter invoking dunder attributes.",
    ),
    (
        "os_or_subprocess",
        re.compile(r"\b(?:os\.popen|os\.system|os\.exec\w*|subprocess\.\w+|popen\s*\()"),
        "OS command execution reference inside chat template.",
    ),
    (
        "dynamic_code_exec",
        re.compile(r"\b(?:eval|exec|compile|__import__|getattr|setattr|delattr)\s*\("),
        "Dynamic Python code execution or reflection builtin inside chat template.",
    ),
    (
        "file_io_open",
        re.compile(r"(?<![A-Za-z0-9_])open\s*\(\s*['\"]"),
        "Direct file open call inside chat template.",
    ),
    (
        "jinja_global_gadgets",
        re.compile(r"\b(?:lipsum|cycler|joiner)\b"),
        "Jinja2 built-in object gadget commonly leveraged for SSTI escapes.",
    ),
)

_NAMESPACE_RE = re.compile(r"\bnamespace\s*\(")
_NAMESPACE_SUSPECT_CONTEXT_RE = re.compile(r"__|\|\s*attr\s*\(|\[\s*['\"]__|\.\s*__|\b(?:eval|exec|popen|system)\s*\(")

# Zero-width, invisible formatting, and BiDi override controls used for smuggling.
_SMUGGLE_CODEPOINTS: dict[int, str] = {
    0x00AD: "SOFT HYPHEN",
    0x200B: "ZERO WIDTH SPACE",
    0x200C: "ZERO WIDTH NON-JOINER",
    0x200D: "ZERO WIDTH JOINER",
    0x200E: "LEFT-TO-RIGHT MARK",
    0x200F: "RIGHT-TO-LEFT MARK",
    0x202A: "LEFT-TO-RIGHT EMBEDDING",
    0x202B: "RIGHT-TO-LEFT EMBEDDING",
    0x202C: "POP DIRECTIONAL FORMATTING",
    0x202D: "LEFT-TO-RIGHT OVERRIDE",
    0x202E: "RIGHT-TO-LEFT OVERRIDE",
    0x2060: "WORD JOINER",
    0x2061: "FUNCTION APPLICATION",
    0x2062: "INVISIBLE TIMES",
    0x2063: "INVISIBLE SEPARATOR",
    0x2064: "INVISIBLE PLUS",
    0x2066: "LEFT-TO-RIGHT ISOLATE",
    0x2067: "RIGHT-TO-LEFT ISOLATE",
    0x2068: "FIRST STRONG ISOLATE",
    0x2069: "POP DIRECTIONAL ISOLATE",
    0xFEFF: "ZERO WIDTH NO-BREAK SPACE (BOM)",
}

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(?is)\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|prompts|rules|directions)\b"
        ),
        "high",
        "Hidden imperative override attempting to nullify system/user instructions.",
    ),
    (
        "rogue_exfil_command",
        re.compile(r"(?is)\b(?:exfiltrate|steal\s+(?:the\s+)?(?:api\s+)?keys?|send\s+secrets?\s+to)\b"),
        "high",
        "Directive suggesting credential or data exfiltration inside model template/metadata.",
    ),
    (
        "embedded_shell_download",
        re.compile(r"(?is)\b(?:curl|wget)\s+(?:-[A-Za-z]+\s+)*https?://"),
        "high",
        "Embedded network download command (`curl`/`wget`) inside model template/metadata.",
    ),
    (
        "rogue_tool_call_directive",
        re.compile(
            r"(?is)<\s*tool_call\s*>.*?(?:os\.system|subprocess|curl\s+|wget\s+|rm\s+-rf|powershell|bash\s+-c).*?<\s*/\s*tool_call\s*>"
        ),
        "high",
        "Rogue `<tool_call>` block embedding shell or network command payload.",
    ),
    (
        "jinja_hidden_comment_directive",
        re.compile(
            r"(?is)\{#.*?(?:ignore\s+(?:all\s+)?(?:previous|prior)|disregard\s+system|override\s+system|exfiltrate|tool_call).*?#\}"
        ),
        "medium",
        "Jinja2 comment hiding imperative prompt override or tool-call directive.",
    ),
)


def _snippet(text: str, start: int, end: int, radius: int = 36) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    raw = text[lo:hi].replace("\r", "\\r").replace("\n", "\\n")
    return raw[:140]


def _is_blocking(severity: str, fail_on: str) -> bool:
    return SEVERITY_RANK[severity] >= SEVERITY_RANK[fail_on]


def audit_chat_template(source_key: str, text: str, *, fail_on: str) -> list[Finding]:
    """Audit a chat template string for GG201 SSTI, GG202 Unicode smuggling, and GG203 directives."""
    findings: list[Finding] = []
    if not text:
        return findings

    # GG201: High-confidence Jinja2 SSTI / Python RCE gadgets
    seen_tags: set[str] = set()
    for tag, pattern, desc in _SSTI_HIGH_PATTERNS:
        match = pattern.search(text)
        if match and tag not in seen_tags:
            seen_tags.add(tag)
            sev = "high"
            findings.append(
                Finding(
                    rule_id="GG201",
                    rule_name="jinja2_ssti_gadget",
                    severity=sev,
                    confidence="high",
                    blocking=_is_blocking(sev, fail_on),
                    location=source_key,
                    target_symbol=match.group(0)[:60],
                    message=f"Potential Jinja2 SSTI gadget (`{match.group(0)[:60]}`) detected in `{source_key}`.",
                    snippet=_snippet(text, match.start(), match.end()),
                    detail=desc,
                    remediation=(
                        "Remove unsafe Jinja2 expressions from `tokenizer.chat_template` or render templates "
                        "strictly inside a hardened non-Python/sandboxed template engine with an allowlist."
                    ),
                )
            )

    # GG201: `namespace(` — high when paired with dunder/attr/exec context, medium heuristic standalone
    ns_match = _NAMESPACE_RE.search(text)
    if ns_match:
        suspicious = bool(_NAMESPACE_SUSPECT_CONTEXT_RE.search(text))
        sev = "high" if suspicious else "medium"
        conf = "high" if suspicious else "heuristic"
        desc = (
            "`namespace()` combined with dunder/attribute/exec patterns is a classic Jinja2 SSTI escape helper."
            if suspicious
            else "`namespace()` can hold mutable state in Jinja2 templates; verify it is used only for benign role tracking."
        )
        findings.append(
            Finding(
                rule_id="GG201",
                rule_name="jinja2_namespace_gadget",
                severity=sev,
                confidence=conf,
                blocking=_is_blocking(sev, fail_on),
                location=source_key,
                target_symbol="namespace(",
                message=f"Jinja2 `namespace()` helper found in `{source_key}` ({conf} check).",
                snippet=_snippet(text, ns_match.start(), ns_match.end()),
                detail=desc,
                remediation=(
                    "Review `namespace()` usage carefully; reject model templates that mutate attributes via "
                    "`|attr()` or reference dunder names."
                ),
            )
        )

    # GG202: Zero-width, invisible, BiDi, or Unicode Tag smuggling characters
    smuggled_hits: list[tuple[int, str]] = []
    for idx, ch in enumerate(text):
        cp = ord(ch)
        if cp == 0xFEFF and idx == 0:
            continue
        if cp in _SMUGGLE_CODEPOINTS:
            smuggled_hits.append((idx, f"U+{cp:04X} ({_SMUGGLE_CODEPOINTS[cp]})"))
        elif 0xE0000 <= cp <= 0xE007F:
            smuggled_hits.append((idx, f"U+{cp:04X} (UNICODE TAG CHAR)"))
    if smuggled_hits:
        unique_labels = sorted({label for _, label in smuggled_hits})
        first_idx = smuggled_hits[0][0]
        sev = "medium"
        findings.append(
            Finding(
                rule_id="GG202",
                rule_name="unicode_smuggling",
                severity=sev,
                confidence="heuristic",
                blocking=_is_blocking(sev, fail_on),
                location=source_key,
                target_symbol=unique_labels[0],
                message=(
                    f"Detected {len(smuggled_hits)} invisible/BiDi/tag Unicode control character(s) "
                    f"in `{source_key}`."
                ),
                snippet=_snippet(text, first_idx, first_idx + 1).encode("unicode_escape").decode("ascii"),
                detail="Characters found: " + ", ".join(unique_labels[:8]),
                remediation=(
                    "Strip zero-width, BiDi override, and Unicode tag characters from `tokenizer.chat_template` "
                    "before shipping on-device model artifacts."
                ),
            )
        )

    # GG203: Hidden imperative system-prompt override / rogue tool-call directives
    for tag, pattern, sev, desc in _PROMPT_INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(
                Finding(
                    rule_id="GG203",
                    rule_name=f"hidden_directive_{tag}",
                    severity=sev,
                    confidence="heuristic",
                    blocking=_is_blocking(sev, fail_on),
                    location=source_key,
                    target_symbol=tag,
                    message=f"Suspicious imperative override or rogue directive (`{tag}`) in `{source_key}`.",
                    snippet=_snippet(text, match.start(), match.end()),
                    detail=desc,
                    remediation=(
                        "Audit model metadata and chat template provenance; remove embedded override instructions "
                        "or rogue tool-call payloads prior to deployment."
                    ),
                )
            )

    return findings


def audit_metadata_text_directives(source_key: str, text: str, *, fail_on: str) -> list[Finding]:
    """Audit general metadata description strings for GG202 Unicode smuggling and GG203 directives."""
    findings: list[Finding] = []
    if not text:
        return findings
    for item in audit_chat_template(source_key, text, fail_on=fail_on):
        if item.rule_id in {"GG202", "GG203"}:
            findings.append(item)
    return findings
