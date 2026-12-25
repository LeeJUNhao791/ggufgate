# ggufgate

[![CI](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/ggufgate)](https://github.com/LeeJUNhao791/ggufgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**面向端侧大模型文件（`.gguf`、`.pte`、`.litertlm`）的离线加载前安全、16 KB `mmap` 与 Android LPDDR / NPU `mobile-fit` 静态门禁 — 零权重载入内存，零第三方运行时依赖。**

> 发布至 PyPI 后可直接安装 `v0.2.0`（`pip install ggufgate` / `uvx ggufgate`），也可在全新虚拟环境中从源码安装（`pip install .`）。GitHub 标签 `v0.2.0` 与 `pyproject.toml` 中的 `0.2.0` 一致；`ggufgate --version` 输出 `ggufgate 0.2.0`。

*纯 Python 3.11+ 标准库 &middot; 零第三方运行时依赖 &middot; 有界 `seek()`/`read()` 头部解析 &middot; 跨平台（Linux / macOS / Windows）*

### `v0.2.0` 重磅新增：`ggufgate mobile-fit`（Android LMK 内存水位线、LPDDR 带宽上限与 NPU 回退静态门禁）

[mobile-fit 离线演示输出](docs/assets/mobile-fit-demo-transcript.txt) &middot; [合成样例生成脚本](examples/build_fixtures.py) — *15 秒终端 GIF 与概览 SVG 均由本地极小（<1 KB）合成元数据样例的真实离线 CLI 运行结果渲染，并非真实多 GB 权重、真机实测 RSS 或硬件跑分。*

![ggufgate v0.2.0 mobile-fit 15 秒离线 Android LMK 与 NPU 静态门禁演示](docs/assets/mobile-fit-demo.gif)

![ggufgate mobile-fit 对比 Android 6 GB LPDDR4X 上 3B Q4_K_M 爆内存/降速失败与 1.5B Q4_0 干净通过](docs/assets/mobile-fit-demo.svg)

### 加载前安全与 16 KB `mmap` 门禁：`ggufgate scan`

[scan 离线演示输出](docs/assets/ggufgate-demo-transcript.txt) &middot; [合成样例生成脚本](examples/build_fixtures.py) — *15 秒终端 GIF 与概览 SVG 均由本地极小合成 GGUF 样例（<20 KB）的真实离线 CLI 运行结果渲染。*

![ggufgate 15 秒离线端侧大模型加载前门禁演示](docs/assets/ggufgate-demo.gif)

![ggufgate 捕获 GGUF 溢出、16 KB mmap 未对齐与 Jinja2 SSTI vs 干净通过对比](docs/assets/ggufgate-demo.svg)

---

## 为什么需要 `ggufgate`？

端侧大模型推理引擎（`llama.cpp`、ExecuTorch、LiteRT-LM）会直接在 C++ JNI 中解析不受信任的模型头部，将数 GB 的张量区域 `mmap()` 映射进进程内存，把 `tokenizer.chat_template` 交给类 Jinja2 引擎渲染，同时还要面对 Android 低内存杀手（LMK）、紧张的 LPDDR 带宽以及脆弱的端侧 NPU 代理（NNAPI / 高通 QNN HTP / 联发科 APU）。单个未经检查的模型就可能触发 `SIGSEGV`、违背 Android 16 KB（`16384 B`）`mmap` 对齐、执行 `__subclasses__()` SSTI 链、在 8K 上下文下触发 Android LMK OOM 强杀、在 LPDDR4X 上慢到不可用，或从 NPU 静默回退至 CPU 导致 `1–2 tok/s` 卡顿发热。

`ggufgate` 仅使用 Python 标准库与有界头部读取，执行只读、确定性的离线门禁扫描：

1. **`MF1xx` Android LMK OOM 与内存水位线（`mobile-fit`）** — 按 `--ctx-len` 与 `--kv-quant`（`fp16`、`q8_0`、`q4_0`）精确计算 KV 缓存体积、张量表权重工作集及静态运行时/激活开销，并与透明的 Android 安全 LMK 预算（`android-6gb-lpddr4x`、`android-8gb-lpddr5`、`android-12gb-lpddr5x` 或 `custom`）比对。
2. **`MF2xx` LPDDR 带宽理论解码上限与 ARM 量化核适配（`mobile-fit`）** — 按 70% 持续 LPDDR 利用率估算内存带宽受限的理论解码上限（明确标注为理论上限而非真机实测跑分），并标记未量化 FP32/FP16/BF16 或丧失 ARM NEON/dotprod `Q4_0` 在线重排加速的冷门/碎片化量化布局。
3. **`MF3xx` LiteRT / NPU 代理静默 CPU 回退静态预警（`mobile-fit`）** — 静态扫描 `.litertlm`、`.pte` 与 `.gguf` 算子/元数据键，检出 `SELECT_TF_OPS`/`Flex*`、`CUSTOM` 算子、`GATHER_ND`/`SCATTER_ND`/`UNIQUE`、动态形状注意力、稀疏 MoE 路由、冷门 RoPE 缩放（`yarn`/`ntk`/`longrope`）及非 INT8/INT4 激活。
4. **`GG1xx` GGUF 二进制头、整数溢出与 16 KB `mmap` 护栏（`scan`）** — 支持 GGUF v2/v3（拒绝 v1、坏魔数与截断头），限制 `tensor_count`/`metadata_kv_count`/字符串/数组/维度长度以防整数溢出，检出重复键或重复张量名、张量范围重叠或越过 EOF，并校验 `general.alignment` 与计算后的 `tensor_data_offset` 是否满足 Android 16 KB（`16384 B`）页对齐。
5. **`GG2xx` `tokenizer.chat_template` SSTI 与隐藏指令审计（`scan`）** — 在绝不执行 Jinja2 的前提下，静态扫描 GGUF 与 `.litertlm` 聊天模板中的双下划线/反射 SSTI 链（`__class__`、`__subclasses__`、`__globals__`、`os.popen`、`eval(`、`lipsum`、`cycler`、`joiner`、`namespace(`、`attr(`）、零宽/BiDi/Unicode 标签隐写，以及隐藏的提示词覆盖或恶意 `<tool_call>` 载荷。
6. **`GG3xx` 端侧量化、静态内存预算与容器契约（`scan`）** — 校验 GGML 量化枚举 ID（`F32`、`F16`、`Q4_0`、`Q4_K`、`IQ4_XS` 等），按 `scan` 目标设备配置估算静态权重 + FP16 KV 缓存内存占用，并对 `.pte` 与 `.litertlm` 执行失败关闭的头部/ZIP 安全校验。

---

## 15 秒快速上手

### 从 PyPI 安装（发布后可用）

```bash
# 安装到虚拟环境，或通过 uvx 临时运行
pip install ggufgate
uvx ggufgate --version
```

### 免安装直接运行

```bash
PYTHONPATH=src python -B -m ggufgate --version
python -B examples/run_mobile_fit_demo.py
python -B examples/run_demo.py
```

### 源码 / 可编辑安装

```bash
python -m pip install --no-deps -e .
ggufgate --version
```

### 核心工作流示例

```bash
# 1. 捕获 Android 6 GB LMK OOM 与 8K 上下文 LPDDR4X 带宽瓶颈（退出码 1）并生成只创建报告包
ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf --device-profile android-6gb-lpddr4x --ctx-len 8192 --out ./mf-report

# 2. 捕获 LiteRT-LM NPU 代理静默 CPU 回退触发项（退出码 1）
ggufgate mobile-fit examples/mobile-npu-fallback.litertlm --device-profile android-8gb-lpddr5

# 3. 验证 1.5B Q4_0 GGUF 在 Android 6 GB LPDDR4X 2K 上下文下干净通过（退出码 0）
ggufgate mobile-fit examples/mobile-1.5b-q4_0.gguf --device-profile android-6gb-lpddr4x --ctx-len 2048

# 4. 使用自定义硬件规格或开启 q8_0 / q4_0 KV 缓存量化
ggufgate mobile-fit examples/mobile-3b-q4_k_m.gguf --device-profile custom --ram-gb 10 --bandwidth-gbps 60 --ctx-len 8192 --kv-quant q4_0

# 5. 运行 v0.1.0 加载前安全、溢出与 16 KB mmap 扫描（100% 向后兼容）
ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out ./ggufgate-report
ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k
ggufgate profiles
```

---

## 确定性检测规则表

### `mobile-fit` 规则表（`MF101`–`MF301`）

| 规则编号 | 规则族 | 严重级别 | 置信度 | 检测内容 |
| :---: | :---: | :---: | :---: | :--- |
| `MF101` | `MF1xx` | high | heuristic | 预估峰值占用（`权重 + KV(ctx, kv_quant) + 运行时/激活开销`）超出目标设备 Android 安全 LMK 预算（高 OOM 强杀风险）。 |
| `MF102` | `MF1xx` | medium | heuristic / high | 预估峰值占用进入安全 LMK 预算 `>= 85%` 警戒区，或请求的 `--ctx-len` 超过模型声明的 `context_length`。 |
| `MF201` | `MF2xx` | high | heuristic | 理论 LPDDR 内存带宽解码上限（`effective_bw_gbps / ((weights + kv) / 1e9)`）低于 `--min-tps`（默认 `5.0 tok/s`）。 |
| `MF202` | `MF2xx` | medium | high / heuristic | 未量化 FP32/FP16/BF16 权重，或冷门/高碎片化/块未对齐的 i-quant/三值量化布局，导致丧失 ARM NEON/dotprod `Q4_0` 在线重排加速。 |
| `MF301` | `MF3xx` | high / medium | high / heuristic | 端侧 NPU 代理（NNAPI / QNN HTP / 联发科 APU）静默 CPU 回退风险：`SELECT_TF_OPS`/`Flex*`、`CUSTOM`、`GATHER_ND`/`SCATTER_ND`、动态形状（`high`），以及稀疏 MoE 路由、冷门 RoPE 缩放或 FP32/BF16 激活（`medium`）。 |

### `scan` 规则表（`GG101`–`GG303`）

| 规则编号 | 规则族 | 严重级别 | 置信度 | 检测内容 |
| :---: | :---: | :---: | :---: | :--- |
| `GG101` | `GG1xx` | high | high | 非法 GGUF 魔数、不支持或损坏的版本（拒绝 v1；仅支持 v2/v3）、非法布尔/值类型或头部截断。 |
| `GG102` | `GG1xx` | high | high | `tensor_count`/`metadata_kv_count`/字符串/数组/维度越界、uint64 溢出、张量范围重叠或偏移超出 EOF（`SIGSEGV` 风险）。 |
| `GG103` | `GG1xx` | high | high | 重复的 GGUF 元数据键或重复张量名，存在解析歧义与权重遮蔽风险。 |
| `GG104` | `GG1xx` | high / low | high | 非 2 的幂 `general.alignment`（`high`）、`tensor_data_offset` 超出 EOF（`high`），或未按 16 KB（`16384 B`）对齐（`android-*-16k` 为 `high`，`desktop-16gb` 为 `low`）。 |
| `GG201` | `GG2xx` | high / medium | high / heuristic | `tokenizer.chat_template` 中的 Jinja2 SSTI/RCE 小工具（`__class__`、`__subclasses__`、`__globals__`、`os.popen`、`eval(`、`exec(`、`lipsum`、`cycler`、`joiner`、`attr(` 双下划线、`namespace(`）。 |
| `GG202` | `GG2xx` | medium | heuristic | 模板或描述元数据中的零宽字符、不可见格式符、BiDi 覆盖符或 Unicode 标签字符（`U+E0000`–`U+E007F`）隐写。 |
| `GG203` | `GG2xx` | high / medium | heuristic | 模板/注释/元数据中隐藏的系统提示词覆盖指令、`curl`/`wget` 外联 URL、泄密引导或恶意 `<tool_call>` 载荷。 |
| `GG301` | `GG3xx` | high / medium | high / heuristic | 未知或废弃的 `ggml_type` 枚举 ID（`high`）、未按量化块对齐的元素数（`high`），或移动配置下出现的重型 `F32`/`F64`/`I32`/`I64` 张量（`medium`）。 |
| `GG302` | `GG3xx` | high / medium | heuristic | 静态权重 + FP16 KV 缓存 + 运行时开销超出（`high`）或超过 85%（`medium`）`scan` 目标配置前台内存预算（*非真机实测 RSS*）。 |
| `GG303` | `GG3xx` | high / medium | high | `.pte`（`ET12`/`eh00` 边界与 16 KB 段对齐）与 `.litertlm`（ZIP 载荷/JSON 合法性或 `LITERTLM` 二进制边界/对齐）的失败关闭容器校验失败。 |

---

## CLI 参考与三态退出码契约

| 命令 | 用途 | 关键参数 |
| --- | --- | --- |
| `ggufgate mobile-fit <model>` | Android LMK 内存水位线、LPDDR 带宽上限与 NPU 回退静态门禁 | `--device-profile android-6gb-lpddr4x\|android-8gb-lpddr5\|android-12gb-lpddr5x\|custom`, `--ctx-len 2048`, `--kv-quant fp16\|q8_0\|q4_0`, `--min-tps 5.0`, `--ram-gb N`, `--bandwidth-gbps N`, `--format text\|json\|markdown\|html`, `--out <new-dir>`, `--fail-on high\|medium\|low` |
| `ggufgate scan <target>` | 对 `.gguf`、`.pte`、`.litertlm` 执行只读有界安全、溢出与 16 KB `mmap` 扫描 | `--profile <name>`, `--out <new-dir>`, `--format json\|md\|html\|all`, `--fail-on high\|medium\|low`, `--max-header-bytes N`, `--max-entries N` |
| `ggufgate profiles` | 列出内置 `scan` 与 `mobile-fit` 目标设备配置 | `--format text\|json`, `--kind scan\|mobile-fit\|all` |
| `ggufgate --version` | 输出已安装版本号（`ggufgate 0.2.0`）并退出 `0` | — |

### 三态退出码契约

| 退出码 | 状态 | 含义 |
| :---: | :---: | :--- |
| `0` | `pass` | 未触发达到 `--fail-on` 阈值（默认 `medium`）的阻塞问题，或 `profiles`/`--version` 成功执行。 |
| `1` | `fail` | 目标已检查；至少一条 `MF101`–`MF301`（`mobile-fit`）或 `GG101`–`GG303`（`scan`）问题达到或超过 `--fail-on`。 |
| `2` | `unable` | 参数无效、未知配置、文件缺失/为空/不支持/不可读、头部损坏（`mobile-fit`）、路径穿越（`..`）、软链接/Windows 重解析点、加密/zip-slip/重名/软链接/zip 炸弹成员，或已存在的 `--out` 被拒（`E_OUTPUT_EXISTS`）。 |

---

## 目标设备配置表（静态估算，非真机 RSS 或硬件跑分）

### `mobile-fit` Android LPDDR 设备配置

| 设备配置 | 总内存 | OS+App+WebView 基线 | 安全 LMK 预算 | 峰值 LPDDR 带宽 | 有效持续带宽 (70%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `android-6gb-lpddr4x` | `6.0 GB` | `2.90 GB` | `3.10 GiB` | `34.0 GB/s` | `23.8 GB/s` |
| `android-8gb-lpddr5` *（默认）* | `8.0 GB` | `3.40 GB` | `4.60 GiB` | `51.0 GB/s` | `35.7 GB/s` |
| `android-12gb-lpddr5x` | `12.0 GB` | `4.50 GB` | `7.50 GiB` | `68.0 GB/s` | `47.6 GB/s` |
| `custom` | `--ram-gb N` | `min(0.48R, 1.70 + 0.22R)` | `R - 基线` | `--bandwidth-gbps N` | `0.70 * 峰值` |

- **精确 KV 缓存公式**：`2 * n_layers * n_kv_heads * head_dim * ctx_len * bytes_per_kv_elem`（若 K/V 维度不对称则按 `key_dim + value_dim` 计算），采用精确 GGML 块比例：`fp16 = 2.0 B/elem`、`q8_0 = 34/32 (1.0625) B/elem`、`q4_0 = 18/32 (0.5625) B/elem`。
- **理论 LPDDR 解码上限**：`effective_bw_gbps / ((weight_bytes + kv_cache_bytes) / 1e9)`（并附带 `weight-only = effective_bw_gbps / (weight_bytes / 1e9)`），按保守的 70% 移动端持续 LPDDR 利用率计算。该数值仅为**内存带宽受限的理论上限，绝非真机跑分** — 实际 tok/s 会因算力开销与热节流而更低。

### `scan` 目标配置

| 配置名称 | 前台预算 | 假设运行时开销 | `mmap` 页大小 | 强制 16 KB |
| :--- | :---: | :---: | :---: | :---: |
| `android-6gb-16k` | `2,560 MiB` | `512 MiB` | `16,384 B` | 是 |
| `android-8gb-16k` *（默认）* | `3,584 MiB` | `640 MiB` | `16,384 B` | 是 |
| `android-12gb-16k` | `5,632 MiB` | `768 MiB` | `16,384 B` | 是 |
| `desktop-16gb` | `12,288 MiB` | `1,024 MiB` | `4,096 B` | 仅提示（`low`） |

---

## 诚实离线来源说明与边界

`ggufgate` 刻意保持轻量、离线与确定性，请了解其明确边界：

- **纯合成离线演示样例**：所有内置样例（`examples/poisoned-q4.gguf`、`examples/clean-q4.gguf`、`examples/mobile-3b-q4_k_m.gguf`、`examples/mobile-1.5b-q4_0.gguf`、`examples/mobile-npu-fallback.litertlm`）、文本记录、概览 SVG 与 15 秒 GIF 均通过 `examples/build_fixtures.py`、`examples/run_demo.py` 与 `examples/run_mobile_fit_demo.py` 在本地真实离线 CLI 运行生成，不包含任何私有权重、宿主机路径或网络调用。
- **静态估算与真机遥测的区别**：`mobile-fit`（`MF1xx`/`MF2xx`）与 `scan`（`GG302`）均仅依据头部/张量元数据计算静态加载前水位线与理论 LPDDR 上限，属于**非真机实测 RSS、非硬件跑分**，不能替代目标真机对 LoRA 适配器、温控降频或厂商 NPU 驱动缺陷的实测。
- **有界读取与失败关闭护栏**：绝不将数 GB 权重读入内存，仅通过 `seek()`/`read()` 读取有界头部、元数据、张量表（以及 LiteRT/PTE 最多 256 KiB 的算子前缀）。`--out <new-dir>` 以严格只创建模式（`O_CREAT | O_EXCL`）写入 `report.json`、`report.md` 与 `report.html`。拒绝 `..`、软链接/重解析点与危险 ZIP 成员（`exit 2`）。
- **强制脱敏与零脚本 CSP HTML**：跨 stdout、stderr、JSON、Markdown 与零脚本 CSP 加固版 HTML（`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; script-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';`）自动将宿主机用户路径（`C:\Users\*`、`D:/Users/*`、`/Users/*`、`/home/*`）脱敏为 `<USER_HOME>`，并将密钥前缀（`sk-`、`hf_`、`ghp_`、`github_pat_`、`AKIA`、`ASIA`、`AIza`、`xoxb-`）擦除为 `<REDACTED_SECRET>`。

---

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
python -B examples/run_mobile_fit_demo.py
```

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。
