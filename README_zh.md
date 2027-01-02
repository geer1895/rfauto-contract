<p align="center">
  <strong><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></strong>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-zh-light.svg" />
    <img alt="RFAuto 开源家族关系图" src="assets/rfauto-ecosystem-zh-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-contract (<code>rf-contract</code>)</h1>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-059669?style=flat-square" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-S--Param%20Checker-059669?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-059669?style=flat-square" />
  <img alt="Zero-Solver · Zero-LLM" src="https://img.shields.io/badge/Zero--Solver-Zero--LLM-475569?style=flat-square" />
  <img alt="状态: 维护版 v1.10.1" src="https://img.shields.io/badge/Status-Maintenance%20(v1.10.1)-059669?style=flat-square" />
</p>

<p align="center">
  <strong>技术说明：</strong> <a href="docs/TECHNICAL_OVERVIEW_zh.md">图文技术指南（流程 · 截图 · 踩坑复盘）</a> · <a href="docs/TECHNICAL_OVERVIEW.md">Technical Guide (EN)</a> · <a href="AGENTS.md">AGENTS.md</a> · <a href="llms.txt">llms.txt</a>
</p>

> **项目状态 — Bug 修复维护版（`v1.10.1`）：** 核心检查功能已经开发完毕并通过验证，包括 **41 条**内置物理极限（`31 core_rf + 10 rf_system`，全部启用严格未知键拦截 `ERROR/rc=3`）、只读 `.sNp`/`.ts`/`.cti`/`.mdf` 体检（裁定 1：无源失败 `FAIL/rc=1`、数据损坏 `rc=2`、自动识别有源放大器 `WARN/rc=0`）、多端口混模与内部环路稳定性、相控阵扫描盲点、功放 X 参数/Load-Pull 大信号检查、IEEE 370/TRL/12 项误差分析、双求解器深陷波诊断（支持可选 `--mag-floor-db`）、全部 spec 结果显式 `band_hz`，以及投板前 Gerber / `IPC-D-356A` 网表核对（含多余引脚/多余网络/重复分配检查）。后续基本不再加新功能，只修 Bug 和兼容新仪器格式。可以先看 [中文图文技术指南](docs/TECHNICAL_OVERVIEW_zh.md)、[英文技术指南](docs/TECHNICAL_OVERVIEW.md)、[适用条件与盲区说明（FIDELITY.md）](docs/FIDELITY.md)、[数学规范](docs/MATHEMATICAL_SPEC.md) 或 [实战教程](docs/TUTORIAL_zh.md)。

## 30 秒看懂：它是干什么的？

可以把 **`rfauto-contract`** 当成**专门检查射频/微波文件的自动化体检工具**。把 HFSS、ADS、CST、`rfauto-helm` 或矢量网络分析仪（VNA）导出的 `.sNp` / `.ts` 文件交给它：

- **仿真之前**：先算一遍指标有没有超过物理极限，省得花几小时跑注定达不到的仿真。
- **仿真或实测之后**：只读检查文件（绝不偷偷改你的数据），揪出隐藏的物理违例、频点太稀和噪声异常，并逐频段核对 YAML 指标与多工艺角良率。
- **两个软件对不上时**：自动分清到底是端口参考面差了几皮秒，还是两边模型真的算分叉了。

> **无需安装全家桶。** `rfauto-contract` 属于 **RFAuto** 开源家族，但 **100% 独立可用**：不依赖 `rfauto`、不绑定任何电磁仿真器、不需要任何大模型 API，单独安装就能直接跑。

---

### 在 RFAuto 家族里的分工

| 仓库 / 包名 | 负责哪一块 | 一句话说明 | 能否单独安装 |
| :--- | :--- | :--- | :--- |
| `rfauto` | 流程编排 | 串起 AI 助手、自动优化与仿真器调度 | 可选宿主 |
| `rfauto-kb`（`design-kb`） | 本地资料库 | 把老工程、论文和数据手册整理成离线可搜的库 | 可以（`MCP / JSON`） |
| **`rfauto-contract`**（`rf-contract`） | **检查与把关** | **👉 本仓库** — 算物理极限、查 `.sNp` 毛病、核对指标与加工文件 | **可以（零求解器、零大模型）** |
| `rfauto-helm` | 电磁计算 | 开源频域麦克斯韦/亥姆霍兹加速引擎 | 可以（零大模型） |

- 想做 **S 参数体检、CI 门禁与物理极限预审** → 装 `rfauto-contract` *（本仓库）*。
- 想搭 **自动设计与仿真调度闭环** → 装 `rfauto`。
- 想管 **本地离线历史工程资料** → 装 `rfauto-kb`。
- 想用 **开源高速频域电磁扫频引擎** → 装 `rfauto-helm`。

> 🤖 **交给 AI 编程助手使用？** 下载后让它先读 [`AGENTS.md`](AGENTS.md)（另附 [`llms.txt`](llms.txt)），里面列好了常用命令、退出码含义、Python 调用写法和 5 条注意事项。详细技能说明在 [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md)，也提供可选的 **25 个 MCP 工具**（24 个只读 + 1 个写测试夹具的 `rf_inject_fault`）。

---

## 主要能力一览

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/contract-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/contract-architecture-zh-light.svg" />
    <img alt="rfauto-contract 整体结构图" src="assets/contract-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

- **S 参数只读体检**：快速读取 `.sNp` / `.ts` 2.1 / `.cti` / `.mdf`，检查无源性（包括两个采样点中间的隐藏尖峰）、互易性、因果性、噪声公理、采样密度、端口去嵌、IEEE 370 夹具 / `trl-kit` / `vna-12term`，以及多工艺角 `LCB95`/`Cpk` 良率。
- **有源、相控阵、大信号与投板前核对**：支持 `2P` 与 `2K` 混模稳定度、多级内部环路稳定（`ndf-stability`）、相控阵扫描盲点（`array-scan`）、原始 `.xnp` / Load-Pull 大信号检查（`large-signal`），以及 Gerber / `IPC-D-356A` 网表 / CAD-vs-CAM 一致性检查（`cam-signoff`）。
- **41 条事前物理极限**：`31` 条射频基础 + `10` 条系统级极限（`6` 条读 `.sNp`、`35` 条填参数即算），全部启用 `41/41` 严格未知键校验（`ERROR/rc=3`）；前提没给全就诚实返回 `OUT_OF_SCOPE`。
- **常用系统小工具**：级联链路 `budget`、`feasibility` 可行域计算、`spurious` 混频杂散规划、`pdn` 目标阻抗检查，以及简化解析版 `si-pi` 眼图/COM/ERL 估算。
- **延伸阅读**：图文并茂的流程和踩坑复盘见 [技术指南](docs/TECHNICAL_OVERVIEW_zh.md)（完整公式与盲区见 [FIDELITY.md](docs/FIDELITY.md) 与 [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md)）。

---

## 安装方式（仅 GitHub 分发，不上 PyPI）

`rfauto-contract` **永久不上传 PyPI**，统一从 GitHub 源码或 Release 资产（`.whl` / `.tar.gz` + `SHA256SUMS.txt`）安装。

```bash
# 方式 A：直接安装从 GitHub Release 下载的 wheel 包（离线开箱即用）
pip install rfauto_contract-1.10.1-py3-none-any.whl

# 方式 B：解压 GitHub 源码压缩包（ZIP/tar.gz）后直接安装
pip install .   # 需要 MCP 工具可改用：pip install ".[mcp]"

# 方式 C：克隆仓库做本地开发安装（按需加 [mcp] 或 [dev]）
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e ".[mcp]"   # 或：pip install -e .  /  pip install -e ".[dev]"

# 方式 D：在 CI 或其他环境里直接按 Tag 安装固定版本
pip install "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.10.1"
```

与 `rfauto`、`rfauto-kb`、`rfauto-helm` 装在同一环境里时，无需任何硬性代码依赖，既能通过 `.rfpack.zip` 等标准文件互通，也会自动注册 `entry_points`。

---

## 60 秒快速上手（纯 wheel 离线开箱即用，无需克隆仓库）

需要 Python 3.11+。不用仿真器、不用许可证、也不用 API Key。装好 `.whl` 后，在**任意空目录**都能直接跑通下面全部步骤（wheel 内已随包打包 3 份真实 Touchstone 演示样本）。

```bash
# 1. 查看并一键体检内置演示样本（也支持 python -m rfauto_contract）
rfauto-contract diagnose --list-presets
rfauto-contract diagnose --preset bfu520 --origin vna_measurement --html rf_reports/bfu520_xray.html

# 2. 启动离线中英文网页工作台（深浅双主题可切换）
rfauto-contract web --host 127.0.0.1 --port 8765

# 3. 跑一遍工具自检（6 个已知合格/不合格的物理样例）
rfauto-contract self-test

# 4. 生成一份入门 YAML 契约、查看全部 41 条规则与 29 项指标，并检查本地文件
rfauto-contract init rf_reports/rf-contract.yaml
rfauto-contract rules
# 检查任意本地 Touchstone 文件或对比两份导出：
rfauto-contract diagnose path/to/your.s2p --origin auto --json
rfauto-contract diff base.s2p cand.s2p --arbitrate --markdown
```

<details>
<summary><b>克隆仓库后的扩展命令（含 <code>datasets/</code> 与 <code>benchmarks/</code>）</b></summary>

```bash
git clone https://github.com/geer1895/rfauto-contract.git
cd rfauto-contract
pip install -e .

rfauto-contract inspect datasets/real_world/data_ring_slot.s2p --init -o rf_reports/ring_slot.yaml
rfauto-contract check rf_reports/ring_slot.yaml --format cli,json,markdown --out-dir rf_reports/
rfauto-contract bounds benchmarks/suite_v1/L1_01_rc_matching.yaml
rfauto-contract diff \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p \
  --markdown
rfauto-contract rfpack-inspect bundle.rfpack.zip --json
rfauto-contract array-scan <array.sNp> --positions <pos.json> --theta-max-deg 60 --json
rfauto-contract ndf-stability <ndf.json> --json
rfauto-contract large-signal <data.xnp|.lp|.csv|.json> [--small-signal-s2p ref.s2p] [--rth R --tj-max T] --json
rfauto-contract cam-signoff <cam_manifest.json> [--ipc356 test.d356] [--cad-snp cad.s2p --cam-snp cam.s2p] --json
```

</details>

> **目录命名提醒**：输出报告和缓存默认放在 `rf_reports/` 与 `.rfauto_contract_cache/`。别起名叫 `contract/`，免得误触常见清理命令 `rm -rf contract`。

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

## 本地网页界面一览（完全离线、中英双语）

用纯原生 HTML/CSS/Canvas JS 编写，不连任何外部 CDN，提供**深色仪器台**与**浅色工程纸**两套主题、`ZH / EN` 一键切换，并内置 6 步新手引导。

<p align="center">
  <img alt="深色主题单文件体检界面：Smith 圆图稳定圆/噪声圆与实时阻抗探针" src="assets/workbench-inspect-dark.png" width="100%" />
</p>
<p align="center"><sub><b>① 单文件体检（深色）</b> — 加载真实 NXP BFU520 测量数据，同屏查看 Smith 圆图稳定圆/噪声圆、实时阻抗探针、记忆迹线、N×N S 矩阵与 L 型匹配计算。</sub></p>

<p align="center">
  <img alt="浅色主题物理极限界面：Doherty 回退效率曲线" src="assets/workbench-bounds-light.png" width="100%" />
</p>
<p align="center"><sub><b>② 物理极限速算（浅色）</b> — 拖动滑块实时重绘 27 条理论权衡曲线（图中为 Doherty 回退效率对比理想 Class-B）及级联链路 Gain/NF/IIP3 预算。</sub></p>

<p align="center">
  <img alt="深色主题双文件对比界面：识别端口参考面时延偏移" src="assets/workbench-compare-dark.png" width="100%" />
</p>
<p align="center"><sub><b>③ 双文件对比（深色）</b> — 自动把 <code>P2: -4.00 ps</code> 的端口参考面偏移挑出来，不会误报成两个仿真器结果发散。</sub></p>

---

## 几个实用设计原则

- **条件不够就直说**：缺少物理前提时返回 `OUT_OF_SCOPE`（暂不适用），不硬凑假失败或假通过。
- **绝不改源文件**：不原地写 `.sNp`，也不偷偷做平滑或无源强制掩盖建模问题。
- **好接自动化与 CI**：固定退出码（`0` 通过或有源预期 `WARN`、`1` 指标/良率/无源检查未过或证据不全 `OUT_OF_SCOPE`、`2` 数据损坏或硬物理违例、`3` 格式/未知键/IO 错误），支持 `pytest --rf-contract`、GitHub Action（[`action.yml`](.github/actions/rfauto-contract-gate/action.yml)）以及 SARIF/JUnit/Markdown/JSON/HTML 输出。
- **不强绑 `rfauto`**：装在一起就能自动挂载 `rfauto.hooks`、`rfauto.exporters` 和 `rfauto.candidate_gates`；源代码里没有任何 `import rfauto`。

<details>
<summary><b>展开查看详细规格与数据集说明（`v1.10.1`）</b></summary>

- **文件读取**：纯 NumPy 快速 Touchstone 1.0/2.0 读取器（`io/touchstone_fast.py`）+ `.cti` / `.mdf` / TS 2.1 统一入口（`io/touchstone.py`）。
- **规则与指标**：41 条内置物理极限（`31` 基础 + `10` 系统；`6` 条读 `.sNp` + `35` 条解析计算；`41/41` 严格未知键校验）、27 条实时权衡曲线与 29 项指标（含免解卷绕群时延和相位线性度）。全部 spec 结果 `details` 均显式输出 `band_hz`。
- **分析与计量模块**：哈密顿矩阵网格间无源检查、Pospieszalski/Bosma 噪声公理、向量化 Triverio-FDR 与带截断保护的 Bode-Blaschke 因果分析、去时延 AAA 欠采样检查、批处理全端口 TDR、只读 `filter-audit`（Cameron `N+2` 严格受 RL/条件数/RMSE 门槛控制，含闭左半平面有界确定性 TRF 精修）、`check --accuracy-cert`（`zero_trust_error_bars_v1`）、可独立运行的 `cam-signoff --cam-equiv-json`（`lvs.expected_nets` 须列出含 `GND` 的全部连通网络）、`fixture`（2P/4P `2x-thru`、`1x-reflect`、`4n`、`deembed`）、`vna-12term` 与 `trl-kit`。
- **2,581 份回归样本库**（`datasets/`）：`241` 份真实开源文件（来自 `scikit-rf`、`kit370`、`SQualCheck`，BSD-3-Clause / MIT，全部解析通过且 `0` 例因果假阳性）+ `2,340` 份确定性合成测试文件（Apache-2.0）。署名明细见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。
- **良率统计**：支持多工艺角良率、单侧 95% Clopper-Pearson 置信下界（`LCB95`）与 `Cpk`。
- **可选 MCP 服务**：源码安装 `pip install -e ".[mcp]"` 后提供 25 个工具（24 个只读 + 1 个写夹具工具 `rf_inject_fault`）与 2 个目录资源。当前测试基线：`710 passed, 0 failed, 0 skipped`（`ruff 0`、`mypy 0/119`、`self-test 6/6`）。

</details>

---

## 文档导航

- **给 AI 助手看**：[`AGENTS.md`](AGENTS.md) · [`llms.txt`](llms.txt) · [`skills/rfauto-contract/SKILL.md`](skills/rfauto-contract/SKILL.md)
- **图文技术指南**：[`docs/TECHNICAL_OVERVIEW_zh.md`](docs/TECHNICAL_OVERVIEW_zh.md)（中文） · [`docs/TECHNICAL_OVERVIEW.md`](docs/TECHNICAL_OVERVIEW.md)（English）
- **上手教程**：[`docs/TUTORIAL_zh.md`](docs/TUTORIAL_zh.md)（中文） · [`docs/TUTORIAL.md`](docs/TUTORIAL.md)（English）
- **适用条件与公式**：[`docs/FIDELITY.md`](docs/FIDELITY.md) · [`docs/MATHEMATICAL_SPEC.md`](docs/MATHEMATICAL_SPEC.md)
- **规范与合规**：[`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) · [`LICENSE`](LICENSE)

---

## 引用说明

```bibtex
@software{rfauto_contract,
  title   = {rfauto-contract: Standalone RF/Microwave Physical Contract Verifier and Theoretical Bounds Oracle},
  author  = {rfauto contributors},
  year    = {2026},
  version = {1.10.1},
  url     = {https://github.com/geer1895/rfauto-contract},
  license = {Apache-2.0}
}
```

---

## 更新日志

更新日志：`v1.10.1` 修复了 Python 3.12/3.13 下 `diagnosis.py` 中 `z0_real` 的 `mypy` 类型注解问题（零运行时变化）。`v1.10.0` 统一了 CLI `diagnose` 与 MCP `rf_audit_sparam` 的裁定 1 退出码（无源失败 `FAIL/rc=1`、仅数据损坏/完整性违例返 `rc=2`），新增 `python -m rfauto_contract` 入口与纯 wheel 可用的 `diagnose --preset` / `--list-presets`，修复 Rich 终端表格 Message 列截断，并汇总 Wave 9+A 的零信任误差棒失败关闭守卫（`D-01`）、FSV 小样本诚实报告（`D-02`）、`diff` 非有限值 `rc=3`（`D-03`）、`noise_floor_db < 0`（`D-04`）、`--origin auto` / 批处理 `--origin-manifest`、`X-01/X-11/X-16/X-21` 与诚实网页文案。目前版本 `v1.10.1`。
