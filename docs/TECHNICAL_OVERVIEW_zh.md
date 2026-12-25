# `rfauto-contract` 核心架构与技术细节概览（`v1.3.0`）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-zh-light.svg" />
    <img alt="rfauto-contract 物理契约验收架构" src="../assets/contract-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

本文简明介绍 **`rfauto-contract`（`v1.3.0`）如何在不调用任何电磁求解器、也不依赖大模型的前提下，完成射频物理极限预审、`.sNp`/`.cti`/`.mdf` 法医取证、IEEE 370 夹具核验与 `.rfpack.zip` 证据包验收**。全部 40 条规则的前提与 SymPy 证明矩阵（B1–B40）见 [`FIDELITY.md`](FIDELITY.md)，精确数学定义见 [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md)。

---

## 1. 严格输入校验与零 `skrf` 快速加载

- **契约校验**：YAML 规格文件由 **Pydantic v2** 严格校验（`extra="forbid"` 禁止未知键），配合显式 SI 物理单位解析（`Hz/kHz/MHz/GHz`、`dB`、`ns/ps`、`Ohm`、`mm/um/mil`）及可选 SHA-256 防篡改锁（`rfauto-contract lock`）。
- **统一网络加载器（`io/touchstone.py`）**：常见 Touchstone 1.0/2.0 文件走纯 NumPy 快速读取（`io/touchstone_fast.py`，热路径零 `skrf` 导入），并**透明路由 `.cti`（CITIfile）、`.mdf`（MDIF）与 Touchstone 2.1 `[Mixed-Mode Order]`** 文件至纯 NumPy 解析器（`io/citifile.py`、`io/mdif.py`、`io/touchstone21.py`）。

## 2. 事前物理极限预审（40 条规则，SymPy 40/40 已证，3 级分层）

在投入仿真算力之前，`rfauto-contract bounds` 会评估 **40 条经 SymPy 符号核验的物理极限**（`30 core_rf` + `10 rf_system`，B1–B40），配套 **27 条实时 Pareto 权衡曲线**与 **29 项声明式插件指标**：

- **数据驱动与解析分工**：其中 **6 条直接读取 `.sNp` 网络数据**（`B3 nevanlinna_pick`、`B5 active_two_port`、`B8 foster_reactance`、`B11 mimo_tarc_ecc`、`B13 noise_circles_match`、`B14 stability_circles`），**34 条为解析型事前估算计算器**。
- **Tier 1（物理公理）**：无源能量守恒、互易前提、Foster 无耗电抗正斜率定理（B8）、无耗互易三端口不可能定理（B1）→ `HARD_VIOLATION`（**退出码 `2`**）。
- **Tier 2（条件理论界）**：Bode-Fano、Nevanlinna-Pick、Chu-Harrington 电小天线、Friis 级联噪声、有源二端口稳定性（`K`/`μ`/`MAG`/`MSG`/Mason `U`）、波导/微带截止、Doherty 与功放热结温、系统动态范围等。
- **Tier 3（参考告警）**：Cohn 有限 $Q_u$ 窄带滤波器插损理想参考与工程裕度提示。

核心原则是**前提缺失时诚实弃权**：未声明地平面模式或无源线性网络假设时，一律返回 **`OUT_OF_SCOPE`**，绝不制造假通过或假失败。

## 3. 事后取证、夹具核验、SI/PI、PDN 与多求解器仲裁

- **S 参数取证（`diagnose`）**：闭式向量化 2×2 `sigma_max` 无源快径、**哈密顿束虚轴特征值网格间无源检验**、功率波重归一化 N 端口检验、Pospieszalski/Rothe-Dahlke 噪声 PSD 与 Bosma 被动噪声一致性、严守 **`#314` `measured_mask`** 掩膜纪律的互易检查、向量化 **Triverio 滤波色散（FDR）+ Bode-Blaschke 过剩相位诊断**、去时延 **AAA** 欠采样探测（不再静默截断 `|r_fine| > 1.2`）及批处理全端口 `causal_deconv_tdr`。
- **滤波器只读取证（`filter-audit` / `rf_audit_filter`）**：AAA 极零点提取、Cohn (1959) 空载 `Q_u` 估算及严格遵循 T-10 条件门控的 Cameron (2003) `N+2` 横向耦合矩阵（通带 `RL < 8 dB` 或条件数/拟合失败一律诚实返回 `OUT_OF_SCOPE`，零高斯-牛顿优化）。
- **IEEE Std 370 夹具取证（`fixture` / `vna-12term` / `trl-kit` / `rf_audit_fixture`）**：只读审查 `2x-thru`（2P 单端与 4P 差分）、`1x-reflect`、`4n`、`deembed`、`trl-kit` 三标准奇点及 12 项误差盒，区分夹具不对称或过/欠去嵌与真实器件缺陷。
- **双求解器与共识仲裁（`diff`）**：IEEE 1597.1 FSV（`ADM`/`FDM`/`GDM`）、$K\ge 3$ 共识仲裁与端口参考面时延偏移剥离（`suggested_deembed_delay_ps`）。
- **级联预算与可行域多胞体**：`budget` 支持混合 `.sNp`/`.rfpack.zip` 级联增益/NF/IIP3/SFDR/EVM/ADC 评估、解析裕度弹性与内联零 CDN 龙卷风灵敏度图；`feasibility` 基于 `scipy.optimize.linprog` 求解 4 条耦合经典极限（`bode_fano_canonical`、`chu_harrington`、`cohn_filter_loss`、`friis_noise`）的最大内接 Chebyshev 球。
- **SI/PI 与 PDN 签核**：面向 `.s2p`/`.s4p`/`.subckt` 的只读瞬态眼图与**简化解析 COM/ERL 近似**（非完整标准认证仿真器），支持多干扰源 FEXT/NEXT 串扰（`checks/si_pi_channel.py`）；直接基于真实 1/2 端口 Touchstone 网络的 **PDN** 目标阻抗与反谐振峰核验（`checks/pdn_signoff.py`）。
- **不确定度与工艺角**：GUM（JCGM 100/101/102）复数蒙特卡洛、EURAMET cg-12 VNA 预算、OTA 暗室预算、`Cpk` 与单侧 95% Clopper-Pearson `LCB95`。

## 4. 中立 `.rfpack.zip`、17 工具 MCP 与离线 Loop Bench（`v1.3.0`）

- **统一退出码**：`0` 通过 / `WARN` / `OUT_OF_SCOPE`，`1` 指标或良率未达标 / Tier-2 违例，**`2` Tier-1 硬公理违例 / 篡改锁失配**，`3` Schema / IO 错误。
- **`.rfpack.zip` 证据包验收**：`ContractRunner.run_rfpack()` 与 `rfpack-inspect` 保持 `manifest.schema_version = "1.0"`，校验 SHA-256 指纹与全部 v1/v2/扩展求解器载荷（`mesh_quality`、`farfield`、`thermal_drift`、`calibration_profile`、`poynting_audit`、`hb_receipt`、`load_pull_receipt`、`layout_ports`、`accuracy_certificate`、`kb_provenance` 等）及 PAE/能量守恒/SOA 热力学检查，并通过 `SingleFileHtmlReporter` 输出零 CDN 独立 HTML 报告。
- **17 工具只读 MCP 与 Loop Bench 工作台**：懒导入 `FastMCP` 暴露 **17 个原子只读工具 + 2 个目录资源**（仅 GitHub `@v1.3.0`，永久零 PyPI）；零 CDN 双语 **`Bench Dark` / `Lab Paper`** 工作台满足 **WCAG 2.1 AA** 对比度、skip-link、`:focus-visible` 与 ARIA 角色，配套 GitHub Action [`action.yml`](../action.yml)（详见 [`GITHUB_ACTION.md`](GITHUB_ACTION.md)）。
- **严格只读承诺**：绝不修改原始 `.sNp` / `.cti` / `.mdf` / `.subckt` / `.rfpack.zip` 文件，也**绝不做静默无源强制**来掩盖错误仿真或校准故障。
