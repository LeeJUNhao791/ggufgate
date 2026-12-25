"""Shared data models, target device profiles, and GGML quantization metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}

ANDROID_16K_PAGE_BYTES = 16_384
UINT64_MAX = (1 << 64) - 1


@dataclass(frozen=True)
class TargetProfile:
    """Static deployment profile defining RAM budget, runtime overhead, and mmap alignment rules."""

    name: str
    description: str
    total_ram_bytes: int
    foreground_budget_bytes: int
    runtime_overhead_bytes: int
    mmap_page_bytes: int
    require_16k_mmap: bool
    is_mobile: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mib(value: int) -> int:
    return value * 1024 * 1024


TARGET_PROFILES: dict[str, TargetProfile] = {
    "android-6gb-16k": TargetProfile(
        name="android-6gb-16k",
        description="Android 6 GB RAM device with 16 KB kernel page size (foreground LLM budget estimate).",
        total_ram_bytes=_mib(6144),
        foreground_budget_bytes=_mib(2560),
        runtime_overhead_bytes=_mib(512),
        mmap_page_bytes=ANDROID_16K_PAGE_BYTES,
        require_16k_mmap=True,
        is_mobile=True,
    ),
    "android-8gb-16k": TargetProfile(
        name="android-8gb-16k",
        description="Android 8 GB RAM device with 16 KB kernel page size (default profile).",
        total_ram_bytes=_mib(8192),
        foreground_budget_bytes=_mib(3584),
        runtime_overhead_bytes=_mib(640),
        mmap_page_bytes=ANDROID_16K_PAGE_BYTES,
        require_16k_mmap=True,
        is_mobile=True,
    ),
    "android-12gb-16k": TargetProfile(
        name="android-12gb-16k",
        description="Android 12 GB RAM device with 16 KB kernel page size.",
        total_ram_bytes=_mib(12288),
        foreground_budget_bytes=_mib(5632),
        runtime_overhead_bytes=_mib(768),
        mmap_page_bytes=ANDROID_16K_PAGE_BYTES,
        require_16k_mmap=True,
        is_mobile=True,
    ),
    "desktop-16gb": TargetProfile(
        name="desktop-16gb",
        description="Desktop/laptop 16 GB RAM target with 4 KB pages (16 KB mmap advisory only).",
        total_ram_bytes=_mib(16384),
        foreground_budget_bytes=_mib(12288),
        runtime_overhead_bytes=_mib(1024),
        mmap_page_bytes=4096,
        require_16k_mmap=False,
        is_mobile=False,
    ),
}

DEFAULT_PROFILE_NAME = "android-8gb-16k"

GIB_BYTES = 1024 * 1024 * 1024
GB_SI_BYTES = 1_000_000_000


@dataclass(frozen=True)
class MobileDeviceProfile:
    """Android mobile RAM/LMK waterline and LPDDR bandwidth profile for `ggufgate mobile-fit`."""

    name: str
    description: str
    total_ram_gb: float
    os_baseline_gb: float
    safe_lmk_budget_gb: float
    peak_bandwidth_gbps: float
    sustained_bw_factor: float
    memory_tech: str
    is_custom: bool = False

    @property
    def safe_lmk_budget_bytes(self) -> int:
        return int(round(self.safe_lmk_budget_gb * GIB_BYTES))

    @property
    def total_ram_bytes(self) -> int:
        return int(round(self.total_ram_gb * GIB_BYTES))

    @property
    def os_baseline_bytes(self) -> int:
        return int(round(self.os_baseline_gb * GIB_BYTES))

    @property
    def effective_bandwidth_gbps(self) -> float:
        return round(self.peak_bandwidth_gbps * self.sustained_bw_factor, 4)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["safe_lmk_budget_bytes"] = self.safe_lmk_budget_bytes
        data["effective_bandwidth_gbps"] = self.effective_bandwidth_gbps
        return data


MOBILE_FIT_PROFILES: dict[str, MobileDeviceProfile] = {
    "android-6gb-lpddr4x": MobileDeviceProfile(
        name="android-6gb-lpddr4x",
        description="Entry/mid Android 6 GB LPDDR4X device (~2.90 GB OS+App+WebView baseline -> 3.10 GB safe LMK budget).",
        total_ram_gb=6.0,
        os_baseline_gb=2.90,
        safe_lmk_budget_gb=3.10,
        peak_bandwidth_gbps=34.0,
        sustained_bw_factor=0.70,
        memory_tech="LPDDR4X",
    ),
    "android-8gb-lpddr5": MobileDeviceProfile(
        name="android-8gb-lpddr5",
        description="Mainstream Android 8 GB LPDDR5 device (~3.40 GB OS+App+WebView baseline -> 4.60 GB safe LMK budget).",
        total_ram_gb=8.0,
        os_baseline_gb=3.40,
        safe_lmk_budget_gb=4.60,
        peak_bandwidth_gbps=51.0,
        sustained_bw_factor=0.70,
        memory_tech="LPDDR5",
    ),
    "android-12gb-lpddr5x": MobileDeviceProfile(
        name="android-12gb-lpddr5x",
        description="Flagship Android 12 GB LPDDR5X device (~4.50 GB OS+App+WebView baseline -> 7.50 GB safe LMK budget).",
        total_ram_gb=12.0,
        os_baseline_gb=4.50,
        safe_lmk_budget_gb=7.50,
        peak_bandwidth_gbps=68.0,
        sustained_bw_factor=0.70,
        memory_tech="LPDDR5X",
    ),
}

DEFAULT_MOBILE_PROFILE_NAME = "android-8gb-lpddr5"

# Exact per-element KV-cache storage ratios (numerator_bytes, block_elems) matching GGML block layouts:
# fp16 = 2.0 B/elem, q8_0 = 34/32 = 1.0625 B/elem, q4_0 = 18/32 = 0.5625 B/elem.
KV_QUANT_RATIOS: dict[str, tuple[int, int]] = {
    "fp16": (2, 1),
    "q8_0": (34, 32),
    "q4_0": (18, 32),
}

# Standard GGUF `general.file_type` enum names (llama.cpp `llama_ftype`).
GGUF_FILE_TYPES: dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
}


@dataclass(frozen=True)
class QuantTypeSpec:
    """GGML quantization type metadata: (name, block_size_elems, type_size_bytes, mobile_heavy)."""

    type_id: int
    name: str
    block_size: int
    type_size_bytes: int
    mobile_heavy: bool = False


# Based on ggml_type enum values in llama.cpp / ggml (legacy removed IDs 4, 5, 31-33 omitted).
GGML_QUANT_TYPES: dict[int, QuantTypeSpec] = {
    0: QuantTypeSpec(0, "F32", 1, 4, mobile_heavy=True),
    1: QuantTypeSpec(1, "F16", 1, 2, mobile_heavy=False),
    2: QuantTypeSpec(2, "Q4_0", 32, 18, mobile_heavy=False),
    3: QuantTypeSpec(3, "Q4_1", 32, 20, mobile_heavy=False),
    6: QuantTypeSpec(6, "Q5_0", 32, 22, mobile_heavy=False),
    7: QuantTypeSpec(7, "Q5_1", 32, 24, mobile_heavy=False),
    8: QuantTypeSpec(8, "Q8_0", 32, 34, mobile_heavy=False),
    9: QuantTypeSpec(9, "Q8_1", 32, 36, mobile_heavy=False),
    10: QuantTypeSpec(10, "Q2_K", 256, 84, mobile_heavy=False),
    11: QuantTypeSpec(11, "Q3_K", 256, 110, mobile_heavy=False),
    12: QuantTypeSpec(12, "Q4_K", 256, 144, mobile_heavy=False),
    13: QuantTypeSpec(13, "Q5_K", 256, 176, mobile_heavy=False),
    14: QuantTypeSpec(14, "Q6_K", 256, 210, mobile_heavy=False),
    15: QuantTypeSpec(15, "Q8_K", 256, 292, mobile_heavy=False),
    16: QuantTypeSpec(16, "IQ2_XXS", 256, 66, mobile_heavy=False),
    17: QuantTypeSpec(17, "IQ2_XS", 256, 74, mobile_heavy=False),
    18: QuantTypeSpec(18, "IQ3_XXS", 256, 98, mobile_heavy=False),
    19: QuantTypeSpec(19, "IQ1_S", 256, 50, mobile_heavy=False),
    20: QuantTypeSpec(20, "IQ4_NL", 32, 18, mobile_heavy=False),
    21: QuantTypeSpec(21, "IQ3_S", 256, 110, mobile_heavy=False),
    22: QuantTypeSpec(22, "IQ2_S", 256, 82, mobile_heavy=False),
    23: QuantTypeSpec(23, "IQ4_XS", 256, 136, mobile_heavy=False),
    24: QuantTypeSpec(24, "I8", 1, 1, mobile_heavy=False),
    25: QuantTypeSpec(25, "I16", 1, 2, mobile_heavy=False),
    26: QuantTypeSpec(26, "I32", 1, 4, mobile_heavy=True),
    27: QuantTypeSpec(27, "I64", 1, 8, mobile_heavy=True),
    28: QuantTypeSpec(28, "F64", 1, 8, mobile_heavy=True),
    29: QuantTypeSpec(29, "IQ1_M", 256, 56, mobile_heavy=False),
    30: QuantTypeSpec(30, "BF16", 1, 2, mobile_heavy=False),
    34: QuantTypeSpec(34, "TQ1_0", 256, 54, mobile_heavy=False),
    35: QuantTypeSpec(35, "TQ2_0", 256, 66, mobile_heavy=False),
}


@dataclass(frozen=True)
class Finding:
    """Deterministic finding emitted by GG1xx, GG2xx, or GG3xx rules."""

    rule_id: str
    rule_name: str
    severity: str  # high | medium | low
    confidence: str  # high | medium | heuristic
    blocking: bool
    location: str
    target_symbol: str
    message: str
    snippet: str
    detail: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TensorInfo:
    """Parsed GGUF tensor table entry."""

    name: str
    dimensions: tuple[int, ...]
    quant_type: int
    offset: int
    index: int
    n_elements: int | None = None
    expected_bytes: int | None = None


@dataclass
class GgufParseResult:
    """Bounded GGUF header, metadata, and tensor table parse summary."""

    file_size_bytes: int
    header_bytes_read: int
    magic: bytes
    version: int | None = None
    tensor_count: int = 0
    metadata_kv_count: int = 0
    alignment: int = 32
    alignment_explicit: bool = False
    header_end_offset: int = 0
    tensor_data_offset: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    duplicate_metadata_keys: list[str] = field(default_factory=list)
    tensors: list[TensorInfo] = field(default_factory=list)
    duplicate_tensor_names: list[str] = field(default_factory=list)
    chat_templates: list[tuple[str, str]] = field(default_factory=list)
    structural_issues: list[tuple[str, str, str, str]] = field(default_factory=list)
    # tuple: (rule_id, rule_name, location, message_and_detail)


@dataclass
class ContainerParseResult:
    """Bounded container parse summary for .pte (ExecuTorch) or .litertlm (LiteRT-LM)."""

    format_kind: str  # pte | litertlm_zip | litertlm_bin | unknown
    file_size_bytes: int
    header_bytes_read: int
    member_count: int = 0
    alignment_offset: int | None = None
    metadata_strings: list[tuple[str, str]] = field(default_factory=list)
    chat_templates: list[tuple[str, str]] = field(default_factory=list)
    issues: list[tuple[str, str, str, str, str]] = field(default_factory=list)
    # tuple: (rule_id, rule_name, severity, location, message)
