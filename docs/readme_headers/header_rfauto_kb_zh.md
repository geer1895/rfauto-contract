<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-zh-light.svg" />
    <img alt="RFAuto 射频自动化开源生态架构图" src="assets/rfauto-ecosystem-zh-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-kb (<code>design-kb</code>)</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-0D9488?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Memory%20Plane-0D9488?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-0D9488?style=flat-square" />
</p>

## 30 秒看懂：它是干什么的？

可以把 **`rfauto-kb`** 理解成**放在本机的历史射频设计资料库**：把过往工程记录整理成可检索的结构资产与热启动先验，默认纯离线运行，守护工程保密底线。

> **无需安装全家桶。** 本仓库属于 **RFAuto** 开源生态，**100% 独立可用**：不绑定 `rfauto` 进程，可通过 `dkb` CLI 或 `MCP / JSON` 单独使用（保留可选云端 NDA 脱敏网关）。

### 本仓库在 RFAuto 家族中的位置

| 仓库 / 包名 | 架构分层 | 一句话说清做什么 | 能否独立安装 |
| :--- | :--- | :--- | :--- |
| `rfauto` | 编排与智能体层 | 统筹 AI Agent、优化闭环与仿真器调度 | 可选宿主 |
| **`rfauto-kb`**（`design-kb`） | **记忆与先验层** | **👉 本仓库** — 本地离线沉淀历史电路资产与热启动先验 | **可以（`MCP / JSON`）** |
| `rfauto-contract`（`rf-contract`） | 法典与验收层 | 算物理极限、做 `.sNp` 体检、验 YAML 契约 | 可以（零求解器、零大模型） |
| `rfauto-helm` | 物理算力层 | 开源频域麦克斯韦/亥姆霍兹电磁加速引擎 | 可以（零大模型） |

### 我该安装哪一个？
- 想管 **本地离线历史工程资产与设计先验** → 安装 `rfauto-kb` *（本仓库）*。
- 想搭 **端到端自动设计与仿真编排闭环** → 安装 `rfauto`。
- 想做 **S 参数体检、CI 门禁与物理极限预审** → 安装 `rfauto-contract`。
- 想用 **开源高速频域电磁扫频引擎** → 安装 `rfauto-helm`。

> 🤖 **用 AI Coding Agent 操作本仓库？** 请先让 Agent 阅读仓库根目录的 `AGENTS.md`（以及 `skills/<pkg>/SKILL.md`）以获取命令表、退出码和安全红线。
