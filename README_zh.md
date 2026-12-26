<p align="center">
  <strong><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></strong>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-zh-light.svg" />
    <img alt="RFAuto 射频自动化开源生态架构图" src="assets/rfauto-ecosystem-zh-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-contract (<code>rf-contract</code>)</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-059669?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Verification%20Plane-059669?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-059669?style=flat-square" />
  <img alt="Zero-Solver · Zero-LLM" src="https://img.shields.io/badge/Zero--Solver-Zero--LLM-475569?style=flat-square" />
  <img alt="状态: 功能完备封板 v1.4.0" src="https://img.shields.io/badge/Status-Feature--Complete%20(v1.4.0)-059669?style=flat-square" />
</p>

<p align="center">
  <strong>技术白皮书：</strong> <a href="docs/TECHNICAL_OVERVIEW_zh.md">论文式图文技术白皮书（架构 · 实测 · 成功与证伪复盘）</a> · <a href="docs/TECHNICAL_OVERVIEW.md">Technical Monograph (EN)</a> · <a href="AGENTS.md">AGENTS.md</a> · <a href="llms.txt">llms.txt</a>
</p>

> **项目状态说明 — 功能完备封板（`v1.4.0`，维护模式）：** 本项目的核心功能已经开发完善并完成全套验证——涵盖 `40/40` SymPy 双向互证物理极限、只读 `.sNp`/`.ts`/`.cti`/`.mdf` 法医取证、`2K` 混模与 NDF 内部环路稳定、相控阵有源扫描 `array-scan`、原始 `.xnp`/Load-Pull 大信号取证 `large-signal`、IEEE 370/TRL/12 项误差计量以及 `cam-signoff` 制造签收。后续基本不再进行大的功能扩展，仅保留必要的 Bug 修复与格式兼容性维护。欢迎直接阅读 [论文式图文技术白皮书（中文）](docs/TECHNICAL_OVERVIEW_zh.md)、[英文技术白皮书](docs/TECHNICAL_OVERVIEW.md)、[保真度与盲区说明书（FIDELITY.md）](docs/FIDELITY.md)、[数学规范（MATHEMATICAL_SPEC.md）](docs/MATHEMATICAL_SPEC.md)、[中文教程](docs/TUTORIAL_zh.md)、[AGENTS.md](AGENTS.md) 与 [SKILL.md](skills/rfauto-contract/SKILL.md)。

## 30 秒看懂：它是干什么的？

可以把 **`rfauto-contract`** 理解成**面向射频/微波文件的「`pytest` + 物理体检医生」**。把 HFSS、ADS、CST、`rfauto-helm` 或矢量网络分析仪（VNA）导出的 Touchstone（`.sNp` / `.ts`）文件交给它：

- **仿真之前**：先帮你算一遍指标有没有违背物理极限，省得花几小时跑注定达不到的仿真。
- **仿真/实测之后**：只读体检文件（绝不偷偷改你的数据），抓出隐藏的物理违例、频点欠采样与噪声异常，并逐频段核对 YAML 指标与多工艺角良率。
- **两个软件对不上时**：自动分辨到底是端口参考面轻微延迟，还是两边仿真结果真的分叉了。

> **无需安装全家桶。** `rfauto-contract` 属于 **RFAuto** 开源生态，但 **100% 独立可用**：不依赖 `rfauto`、不绑定任何电磁仿真器、不需要任何大模型 SDK，单独安装即可直接运行。

---

### 本仓库在 RFAuto 家族中的位置

| 仓库 / 包名 | 架构分层 | 一句话说清做什么 | 能否独立安装 |
| :--- | :--- | :--- | :--- |
| `rfauto` | 编排与智能体层 | 统筹 AI Agent、优化闭环与仿真器调度 | 可选宿主 |
| `rfauto-kb`（`design-kb`） | 记忆与先验层 | 本地离线沉淀历史电路资产与热启动先验 | 可以（`MCP / JSON`） |
| **`rfauto-contract`**（`rf-contract`） | **法典与验收层** | **👉 本仓库** — 算物理极限、做 `.sNp` 体检、验 YAML 契约 | **可以（零求解器、零大模型）** |
| `rfauto-helm` | 物理算力层 | 开源频域麦克斯韦/亥姆霍兹电磁加速引擎 | 可以（零大模型） |

- 想做 **S 参数体检、CI 门禁与物理极限预审** → 安装 `rfauto-contract` *（本仓库）*。
- 想搭 **端到端自动设计与仿真编排闭环** → 安装 `rfauto`。
- 想管 **本地离线历史工程资产与设计先验** → 安装 `rfauto-kb`。
- 想用 **开源高速频域电磁扫频引擎** → 安装 `rfauto-helm`。

> 🤖 **用 AI Coding Agent 操作本仓库？** 下载后直接把仓库交给 Claude Code、Codex CLI、Cursor、Gemini CLI 或 Antigravity，让它先读 [`AGENTS.md`](AGENTS.md)（另附 [`llms.txt`](llms.txt)）—— 里面整理好了高频命令速查表、退出码含义、Python 调用模板和 5 条安全红线。更完整的技能说明见 [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md)（另提供可选 **19 工具**只读 MCP Server）。

---

## 核心架构与技术实现

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/contract-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/contract-architecture-zh-light.svg" />
    <img alt="rfauto-contract 物理契约验收架构" src="assets/contract-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

- **核心 S 参数裁判**：Pydantic v2 禁未知键校验、显式 SI 单位解析、纯 NumPy Touchstone 快速加载（含 `.cti`/`.mdf`/TS 2.1 分发）、功率波无源 SVD、哈密顿束网格间无源检验、`#314 measured_mask` 互易纪律、Triverio-FDR 因果检验、去时延 AAA 欠采样、IEEE 370 `fixture`/`vna-12term`/`trl-kit` 取证、`LCB95`/`Cpk` 良率与端口参考面去嵌建议。
- **有源、阵列、大信号与制造签收**：2P 与 `2K` 混模稳定度、Platzker/Nyquist **NDF** 多级内部环路稳定性（`ndf-stability`，Cauchy 绕数 + GM/PM）、相控阵 **ARC/TARC/扫描盲点**（`array-scan`）、原始 **`.xnp` / Load-Pull** 能量守恒/效率/热结温 SOA 取证（`large-signal`），以及只读制造 / `IPC-D-356A` LVS / RF-DFM / CAD-vs-CAM 等价签收（`cam-signoff`）。
- **40 条事前物理极限**：经 SymPy 符号证明且**40/40 与生产源码数值互证**的三级理论界（`30 core_rf + 10 rf_system`；**6 条 `.sNp` 数据驱动 + 34 条解析型事前估算**），前提缺失时诚实返回 `OUT_OF_SCOPE`。
- **高级系统 / 通道计算器**：级联链路 `budget`（`examples/link_budget_demo.yaml`、`schema --kind budget`）、`feasibility` 可行域多胞体（4 条耦合极限）、`spurious` 区间混频规划、`pdn` 目标阻抗签核及 `si-pi` 简化解析眼图/COM/ERL 近似。
- **延伸阅读**：查看图文版 [核心架构与技术细节概览](docs/TECHNICAL_OVERVIEW_zh.md)（完整边界见 [FIDELITY.md](docs/FIDELITY.md) 与 [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md)）。

---

## 独立安装与家族联调（仅限 GitHub，不上 PyPI）

`rfauto-contract` **永久不发布 PyPI**，统一通过 GitHub 源码检出与 GitHub Release 预编译资产（`.whl` / `.tar.gz` + `SHA256SUMS.txt`）分发。

```bash
# 方式 A：直接安装 GitHub Release 发布的 wheel 包（下载即用、零配置）
pip install rfauto_contract-1.4.0-py3-none-any.whl

# 方式 B：下载 GitHub 源码压缩包（ZIP/tar.gz）解压后直接安装
pip install .   # 或：pip install ".[mcp]"

# 方式 C：克隆仓库源码可编辑安装（按需加装 [mcp] 或 [dev]）
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e ".[mcp]"   # 或：pip install -e .  /  pip install -e ".[dev]"

# 方式 D：从 GitHub Tag 固定版本直装（适合 CI 或家族环境联调）
pip install "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.4.0"
```

与 `rfauto`、`rfauto-kb`、`rfauto-helm` 共装时无需任何硬性跨仓导入，既支持中性 `v1.0` 便携文件（`.rfpack.zip`、`contract_mask.json`、`corner_manifest.json`、`spec_targets.json`），也自动注册 `entry_points`。

---

## 60 秒快速上手

需要 Python 3.11+。无需仿真器、无需商业许可证、无需 API Key。即使只安装 `.whl` 安装包、当前目录下没有任何 `datasets/` 文件，Web 工作台也能自动载入 3 个内置解析演示网络直接体验。

```bash
# 克隆并从源码安装（按需加装 [mcp] 或 [dev]）
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e .

# 1. 对真实晶体管实测文件（含噪声数据 .s2p）做秒级体检并导出离线 HTML 报告
rfauto-contract diagnose datasets/real_world/BFU520_05V0_010mA_NF_SP.s2p \
  --origin vna_measurement \
  --html rf_reports/bfu520_xray.html

# 2. 启动离线双语 Web 工作台（深浅双主题、中英一键切换）
rfauto-contract web --host 127.0.0.1 --port 8765

# 3. 5 秒生成起始契约 YAML 并运行核验
rfauto-contract inspect datasets/real_world/data_ring_slot.s2p --init -o rf_reports/ring_slot.yaml
rfauto-contract check rf_reports/ring_slot.yaml --format cli,json,markdown --out-dir rf_reports/

# 4. 仿真前物理极限预审，并查看全部 40 条规则与 29 项指标
rfauto-contract bounds benchmarks/suite_v1/L1_01_rc_matching.yaml
rfauto-contract rules

# 5. 对比两个求解器导出结果（自动区分参考面时延与真实发散）
rfauto-contract diff \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p \
  --markdown

# 6. 裁判自检（6 项已知正反物理对照样本）
rfauto-contract self-test

# 7. 相控阵扫描盲点、NDF 内部环路稳定、大信号（.xnp/.lp/.csv）与 CAM 制造签收
rfauto-contract array-scan <array.sNp> --positions <pos.json> --theta-max-deg 60 --json
rfauto-contract ndf-stability <ndf.json> --json
rfauto-contract large-signal <data.xnp|.lp|.csv|.json> [--small-signal-s2p ref.s2p] [--rth R --tj-max T] --json
rfauto-contract cam-signoff <cam_manifest.json> [--ipc356 test.d356] [--cad-snp cad.s2p --cam-snp cam.s2p] --json
```

> **目录命名提示**：输出报告和缓存默认放在 `rf_reports/` 与 `.rfauto_contract_cache/`。请勿命名为 `contract/`，以免误触常见清理脚本中的 `rm -rf contract`。

### Python 调用示例

```python
from rfauto_contract.dsl import Contract

report = (
    Contract("W-Band Ring Slot Check")
    .passive(2)
    .verify("datasets/real_world/data_ring_slot.s2p")
)
print(report.overall_status.value, report.exit_code)
```

---

## 可视化 Web 工作台（`v1.4.0`，零外网、中英双语）

纯原生 HTML/CSS/Canvas JS 构建（零外部 CDN 请求、严格离线 CSP 头），提供**深色仪器台（Bench Dark）**与**浅色工程纸（Lab Paper）**双主题、`ZH` / `EN` 实时切换和 6 步交互式新手引导。

<p align="center">
  <img alt="深色仪器台单文件体检界面：Smith 圆图稳定圆/噪声圆与实时十字探针" src="assets/workbench-inspect-dark.png" width="100%" />
</p>
<p align="center"><sub><b>① 单文件体检（深色仪器台）</b> — 真实 NXP BFU520 晶体管实测数据，含 Smith 圆图稳定圆/噪声圆、实时阻抗探针、记忆迹线、N×N S 矩阵网格与 L 型匹配综合。</sub></p>

<p align="center">
  <img alt="浅色工程纸物理极限工作台：Doherty 回退效率动态 Pareto 曲线" src="assets/workbench-bounds-light.png" width="100%" />
</p>
<p align="center"><sub><b>② 物理极限速算（浅色工程纸）</b> — 拖动滑块实时重绘 27 条理论权衡曲线（图中为 Doherty 回退效率对比理想 Class-B）及级联链路 Gain/NF/IIP3 预算。</sub></p>

<p align="center">
  <img alt="深色仪器台双文件对比界面：识别端口参考面时延偏移" src="assets/workbench-compare-dark.png" width="100%" />
</p>
<p align="center"><sub><b>③ 双文件对比（深色仪器台）</b> — 自动分离出 <code>P2: -4.00 ps</code> 参考面时延偏移（<code>PORT_REFERENCE_OFFSET_OR_FLIP</code>），避免误判为求解器发散。</sub></p>

---

## 核心特性与技术细节

- **先验前提，诚实弃权**：前提假设未显式满足时一律返回 `OUT_OF_SCOPE`（暂不适用），不制造假失败。
- **严格只读**：绝不修改源 `.sNp` 文件，也不做静默无源/因果强修来掩盖问题。
- **便于自动化与 CI 接入**：统一退出码（`0` 通过/`WARN`/`OUT_OF_SCOPE`、`1` 规格或良率未达标、`2` Tier-1 硬物理违例、`3` Schema/IO 错误），支持 `pytest --rf-contract`、GitHub Action（[`action.yml`](.github/actions/rfauto-contract-gate/action.yml)）与 SARIF/JUnit/Markdown/JSON/HTML 导出。
- **零耦合挂载 `rfauto`**：装在同一个 Python 环境即可自动注册 `rfauto.hooks`、`rfauto.exporters` 与 `rfauto.candidate_gates`；`src/rfauto_contract/` 内零行 `import rfauto`。

<details>
<summary><b>展开查看完整技术与数学规格（`v1.4.0`）</b></summary>

- **纯 NumPy 快速 Touchstone 1.0/2.0 加载器**（`io/touchstone_fast.py`）+ **统一 `.cti` / `.mdf` / TS 2.1 分发**（`io/touchstone.py`）。
- **40 条经 SymPy 符号校验的 `RF-Bounds` 规则**（`30 core_rf` + `10 rf_system`；**6 条读取 `.sNp` 数据 + 34 条解析型事前估算**）、**27 条实时 Pareto 权衡曲线**与 **29 项声明式插件指标**（含免解卷绕 `group_delay_aaa_ns` 与 `phase_linearity_deg`）。
- **网格间无源、噪声 PSD、滤波器 T-10 取证与向量化仲裁**：功率波无源/互易检查 + **哈密顿束虚轴特征值网格间检查**、**Pospieszalski/Rothe-Dahlke PSD 与 Bosma 被动噪声一致性**、向量化 **Triverio FDR + Bode-Blaschke 过剩相位**、去时延 **AAA** 欠采样检测（不静默截断）、批处理全端口 TDR、只读 **`filter-audit`**（T-10 门控 Cameron `N+2`）、**`fixture`**（2P/4P `2x-thru`、`1x-reflect`、`4n`、`deembed`）、**`vna-12term`** 与 **`trl-kit`**。
- **2,581 文件分级 Touchstone 语料库**（`datasets/`）：**241 个**真实开源文件（`scikit-rf`、`kit370`、`SQualCheck`，BSD-3-Clause / MIT；`241/241` 解析通过，**`0` 例因果性假阳性 `FAIL`**）+ **2,340 个**由 `datasets/build_physics_corpus.py` 确定性生成的合成对照文件（Apache-2.0）。完整署名见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。
- **工艺角统计**：良率统计、精确单侧 **95% Clopper-Pearson 置信下界（`LCB95`）** 与 `Cpk`。
- **可选只读 MCP Server**：源码目录执行 `pip install -e ".[mcp]"` 提供 **19 个只读工具**（含 `rf_audit_fixture`、`rf_inject_fault`、`rf_analyze_stability`、`rf_verify_batch`、`rf_audit_filter`、`rf_plan_spurious`、`rf_audit_cam_signoff`）与 2 个目录资源。

</details>

---

## 文档与生态索引

- **AI Agent 速查手册**：[`AGENTS.md`](AGENTS.md) · [`llms.txt`](llms.txt) · [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md)
- **论文式技术白皮书**：[`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md)（简体中文） · [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md)（English）
- **上手教程**：[`docs/TUTORIAL_zh.md`](docs/TUTORIAL_zh.md)（简体中文） · [`docs/TUTORIAL.md`](docs/TUTORIAL.md)（English）
- **物理保真度与公式**：[`docs/FIDELITY.md`](docs/FIDELITY.md)（B1–B40 验证等级、强制前提与已知盲区） · [`docs/MATHEMATICAL_SPEC.md`](docs/MATHEMATICAL_SPEC.md)
- **家族统一规范**：[`docs/DOCS_SPEC.md`](docs/DOCS_SPEC.md) · [`docs/RFAUTO_FAMILY_UI_SYSTEM.md`](docs/RFAUTO_FAMILY_UI_SYSTEM.md) · [`docs/readme_headers/`](docs/readme_headers/)
- **变更与合规**：[`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) · [`LICENSE`](LICENSE)
- **关联生态**：RF-AI 科普教程与核心射频术语指南，以及 **Open RF Benchmark** *（规划中，`Roadmap`，暂未发布公开链接）*。

---

## 引用说明

```bibtex
@software{rfauto_contract,
  title   = {rfauto-contract: Standalone RF/Microwave Physical Contract Verifier and Theoretical Bounds Oracle},
  author  = {rfauto contributors},
  year    = {2026},
  version = {1.4.0},
  url     = {https://github.com/geer1895/rfauto-contract},
  license = {Apache-2.0}
}
```

---

## 更新日志

更新日志：本次更新了 `v1.4.0` 最终功能封板版本（后续仅做 Bug 修复与兼容性维护）：新增了只读制造/LVS/RF-DFM/CAD-vs-CAM 等价签核仲裁器（`checks/cam_signoff.py`、`cam-signoff` CLI、`schema --kind cam` 与第 19 个 MCP `rf_audit_cam_signoff`）、第 18 个 MCP 工具 `rf_plan_spurious`、相控阵有源扫描与盲点检查（`array-scan` 及可选 B11 集成）、Platzker/Nyquist NDF 多级内部环路稳定性审查（`ndf-stability`，Cauchy 绕数 + GM/PM）以及原始 X 参数与 Load-Pull 大信号只读取证（`large-signal`）；优化了发布打包（升级为 `Development Status :: 5 - Production/Stable`，在 sdist 中补齐 `docs/`、`llms.txt` 与架构 SVG 确保源码压缩包开箱即用）、双语技术白皮书与封板说明文档；以及对于 Bode-Blaschke 陡峭滚降/带通因果误判弃权（`C-1`）、SPICE `R`/`L`/`C`/`G`/`E` 严格解析（`C-2`）、IEEE Std 1597.1-2008 第 5.2 节 FSV `FDM` 分母（`C-3`）、Cameron `N+2` `M_SS`/`M_LL` 对角项与 Froissart 伪偶极子剔除（`C-4`）、上游 `passivity_enforce()` 告警清理与去冗余瘦身（`C-F1`/`C-F2`）实现了更改。已通过 `40/40` SymPy 符号与源码双向互证、`400/400` pytest、`mypy 0/130`、`ruff 0` 验证，维持 29 项指标、19 项只读 MCP 工具、零 CDN 与永久零 PyPI 铁律。目前版本 v1.4.0
