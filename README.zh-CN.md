# ggufgate

[![CI](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeeJUNhao791/ggufgate/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LeeJUNhao791/ggufgate)](https://github.com/LeeJUNhao791/ggufgate/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

**面向端侧大模型文件（`.gguf`、`.pte`、`.litertlm`）的离线加载前安全、整数溢出与 16 KB `mmap` 契约门禁 — 零权重载入内存，零第三方运行时依赖。**

> 发布至 PyPI 后可直接安装 `v0.1.0`（`pip install ggufgate` / `uvx ggufgate`），也可在全新虚拟环境中从源码安装（`pip install .`）。GitHub 标签 `v0.1.0` 与 `pyproject.toml` 中的 `0.1.0` 一致；`ggufgate --version` 输出 `ggufgate 0.1.0`。

*纯 Python 3.11+ 标准库 &middot; 零第三方运行时依赖 &middot; 有界 `seek()`/`read()` 头部解析 &middot; 跨平台（Linux / macOS / Windows）*

[离线演示输出](docs/assets/ggufgate-demo-transcript.txt) &middot; [合成样例生成脚本](examples/build_fixtures.py) — *15 秒终端 GIF 与概览 SVG 均由本地极小合成 GGUF 样例（<20 KB）的真实离线 CLI 运行结果渲染，并非真实多 GB 权重或真机录屏。*

![ggufgate 15 秒离线端侧大模型加载前门禁演示](docs/assets/ggufgate-demo.gif)

![ggufgate 捕获 GGUF 溢出、16 KB mmap 未对齐与 Jinja2 SSTI vs 干净通过对比](docs/assets/ggufgate-demo.svg)

---

## 为什么需要 `ggufgate`？

端侧大模型推理引擎（`llama.cpp`、ExecuTorch、LiteRT-LM）会直接在 C++ JNI 中解析不受信任的模型头部，将数 GB 的张量区域 `mmap()` 映射进进程内存，并常把 `tokenizer.chat_template` 交给类 Jinja2 引擎渲染。单个恶意或损坏的模型文件就可能因张量偏移越界导致 `SIGSEGV`/堆溢出，因默认 `general.alignment=32` 违背 Android 16 KB（`16384 B`）页对齐 `mmap` 契约，利用 `__subclasses__()` 等模板小工具触发 SSTI，夹带不可见 BiDi/零宽字符覆盖提示词，或静态超出移动端前台内存预算。

`ggufgate` 仅使用 Python 标准库与有界头部读取，执行只读、确定性的离线门禁扫描：

1. **`GG1xx` GGUF 二进制头、整数溢出与 16 KB `mmap` 护栏** — 支持 GGUF v2/v3（拒绝 v1、坏魔数与截断头），限制 `tensor_count`/`metadata_kv_count`/字符串/数组/维度长度以防整数溢出，检出重复键或重复张量名、张量范围重叠或越过 EOF，并校验 `general.alignment` 与计算后的 `tensor_data_offset` 是否满足 Android 16 KB（`16384 B`）页对齐。
2. **`GG2xx` `tokenizer.chat_template` SSTI 与隐藏指令审计** — 在绝不执行 Jinja2 的前提下，静态扫描 GGUF 与 `.litertlm` 聊天模板中的双下划线/反射 SSTI 链（`__class__`、`__mro__`、`__subclasses__`、`__globals__`、`os.popen`、`eval(`、`lipsum`、`cycler`、`joiner`、`namespace(`、`attr(`）、零宽/BiDi/Unicode 标签隐写，以及隐藏的提示词覆盖或恶意 `<tool_call>` 载荷。
3. **`GG3xx` 端侧量化、静态内存预算与容器契约** — 校验 GGML 量化枚举 ID（`F32`、`F16`、`Q4_0`、`Q4_K`、`IQ4_XS` 等，标出未知/废弃 ID 与移动端重型张量），按目标设备配置（`android-6gb-16k`、`android-8gb-16k`、`android-12gb-16k`、`desktop-16gb`）估算静态权重 + FP16 KV 缓存内存占用，并对 `.pte` 与 `.litertlm` 执行失败关闭的头部/ZIP 安全校验。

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
python -B examples/run_demo.py
```

### 源码 / 可编辑安装

```bash
python -m pip install --no-deps -e .
ggufgate --version
```

### 核心工作流示例

```bash
# 1. 捕获 EOF 越界、16 KB 未对齐与 SSTI 漏洞（退出码 1）并生成只创建报告包
ggufgate scan examples/poisoned-q4.gguf --profile android-8gb-16k --out ./ggufgate-report

# 2. 验证 16 KB 对齐的干净 GGUF 通过门禁（退出码 0）
ggufgate scan examples/clean-q4.gguf --profile android-8gb-16k

# 3. 查看目标配置或直接向 stdout 输出 JSON/Markdown/HTML
ggufgate profiles
ggufgate scan path/to/model.litertlm --profile android-6gb-16k --format json --fail-on high
```

---

## 确定性检测规则表（`GG101`–`GG303`）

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
| `GG302` | `GG3xx` | high / medium | heuristic | 静态权重 + FP16 KV 缓存 + 运行时开销超出（`high`）或超过 85%（`medium`）目标配置前台内存预算（*非真机实测 RSS*）。 |
| `GG303` | `GG3xx` | high / medium | high | `.pte`（`ET12`/`eh00` 边界与 16 KB 段对齐）与 `.litertlm`（ZIP 载荷/JSON 合法性或 `LITERTLM` 二进制边界/对齐）的失败关闭容器校验失败。 |

---

## CLI 参考与三态退出码契约

| 命令 | 用途 | 关键参数 |
| --- | --- | --- |
| `ggufgate scan <target>` | 对 `.gguf`、`.pte` 或 `.litertlm` 执行只读有界门禁扫描 | `--profile <name>`, `--out <new-dir>`, `--format json\|md\|html\|all`, `--fail-on high\|medium\|low`, `--max-header-bytes N`, `--max-entries N` |
| `ggufgate profiles` | 列出内置目标设备内存预算与 `mmap` 对齐配置 | `--format text\|json` |
| `ggufgate --version` | 输出已安装版本号（`ggufgate 0.1.0`）并退出 `0` | — |

### 三态退出码契约

| 退出码 | 状态 | 含义 |
| :---: | :---: | :--- |
| `0` | `pass` | 未触发达到 `--fail-on` 阈值（默认 `medium`）的阻塞问题，或 `profiles`/`--version` 成功执行。 |
| `1` | `fail` | 目标已检查；至少一条 `GG101`–`GG303` 问题达到或超过 `--fail-on`（含损坏/投毒 `.gguf` 头、`mmap` 未对齐、SSTI 模板及 `.pte`/`.litertlm` 校验失败）。 |
| `2` | `unable` | 参数无效、未知 profile、文件缺失/为空/不支持/不可读、路径穿越（`..`）、软链接/Windows 重解析点、`.litertlm` 中加密/zip-slip/重名/软链接/zip 炸弹成员，或已存在的 `--out` 被拒（`E_OUTPUT_EXISTS`）。 |

---

## 目标配置表（静态预算估算，非实测 RSS）

| 配置名称 | 前台预算 | 假设运行时开销 | `mmap` 页大小 | 强制 16 KB |
| :--- | :---: | :---: | :---: | :---: |
| `android-6gb-16k` | `2,560 MiB` | `512 MiB` | `16,384 B` | 是 |
| `android-8gb-16k` *（默认）* | `3,584 MiB` | `640 MiB` | `16,384 B` | 是 |
| `android-12gb-16k` | `5,632 MiB` | `768 MiB` | `16,384 B` | 是 |
| `desktop-16gb` | `12,288 MiB` | `1,024 MiB` | `4,096 B` | 仅提示（`low`） |

---

## 诚实离线来源说明与边界

`ggufgate` 刻意保持轻量、离线与确定性，请了解其明确边界：

- **纯合成离线演示样例**：`examples/poisoned-q4.gguf` 与 `examples/clean-q4.gguf`（均 <20 KB）、演示文本、概览 SVG 与 15 秒 GIF 均通过 `examples/build_fixtures.py` 与 `examples/run_demo.py` 在本地真实 CLI 运行生成，不包含任何私有模型权重、宿主机路径或网络调用。
- **静态估算与真机运行时的区别**：`GG302` 仅依据头部元数据计算 `weights + 2 * layers * ctx * kv_heads * head_dim * 2 (FP16) + overhead`，属于**静态加载前估算，并非真机实测 RSS**，未计入 LoRA、投机解码草稿模型或量化 KV 缓存。上线前仍须在目标真机上实测峰值内存。
- **有界读取与失败关闭护栏**：绝不将数 GB 权重读入内存，仅通过 `seek()`/`read()` 读取有界头部、元数据与张量表。`--out <new-dir>` 以严格只创建模式（`O_CREAT | O_EXCL`）写入 `report.json`、`report.md` 与 `report.html`。拒绝 `..`、软链接/重解析点与危险 ZIP 成员（`exit 2`）。
- **强制脱敏与零脚本 CSP HTML**：跨 stdout、stderr、JSON、Markdown 与零脚本 CSP 加固版 HTML（`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; script-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';`）自动将宿主机用户路径（`C:\Users\*`、`D:/Users/*`、`/Users/*`、`/home/*`）脱敏为 `<USER_HOME>`，并将密钥前缀（`sk-`、`hf_`、`ghp_`、`github_pat_`、`AKIA`、`ASIA`、`AIza`、`xoxb-`）擦除为 `<REDACTED_SECRET>`。

---

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
python -B examples/run_demo.py
```

另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[CHANGELOG.md](CHANGELOG.md) 与 [LICENSE](LICENSE)。
