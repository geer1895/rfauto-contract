# `rfauto-contract` 核心架构与技术细节概览

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-zh-light.svg" />
    <img alt="rfauto-contract 物理契约验收架构" src="../assets/contract-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

本文简明介绍 **`rfauto-contract` 如何在不调用任何电磁求解器、也不依赖大模型的前提下，完成射频物理极限预审与 `.sNp` 取证验收**。全部 40 条规则的前提与适用边界（B1–B40）见 [`FIDELITY.md`](FIDELITY.md)，精确数学定义见 [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md)。

---

## 1. 严格输入校验与快速 Touchstone 加载

- **契约校验**：YAML 规格文件由 **Pydantic v2** 严格校验（`extra="forbid"` 禁止未知键），配合显式 SI 物理单位解析（`Hz/kHz/MHz/GHz`、`dB`、`ns/ps`、`Ohm`、`mm/um/mil`）及可选 SHA-256 防篡改锁（`rfauto-contract lock`）。
- **零 `skrf` 快速读取（`io/touchstone_fast.py`）**：常见 Touchstone 1.0/2.0 文件直接走纯 NumPy 解析为不可变 `NetworkData` 张量，热路径零 `scikit-rf` 导入（遇到罕见 `Y`/`Z`/`H`/`G`、混模或复数参考阻抗时按需回退）。

## 2. 事前物理极限预审（40 条规则，3 级分层）

在投入仿真算力之前，`rfauto-contract bounds` 会评估 **40 条经 SymPy 符号核验的物理极限**（`30 core_rf` + `10 rf_system`）：

- **Tier 1（物理公理）**：无源能量守恒、互易前提、无耗互易三端口不可能定理 → `HARD_VIOLATION`（**退出码 `2`**）。
- **Tier 2（条件理论界）**：Bode-Fano 匹配极限、Nevanlinna-Pick 离散负载可行性、Chu-Harrington / Thal 电小天线界、Friis 级联噪声下界及有源二端口稳定性（`K`、`μ`、`MAG/MSG`、Mason `U`）。
- **Tier 3（参考告警）**：Cohn 有限 $Q_u$ 窄带滤波器插损理想参考与工程裕度提示。

核心原则是**前提缺失时诚实弃权**：未声明地平面模式或无源线性网络假设时，一律返回 **`OUT_OF_SCOPE`**，绝不制造假通过或假失败。

## 3. 事后取证、良率统计与双求解器仲裁

- **S 参数取证（`diagnose`）**：功率波重归一化奇异值无源检查（$\sigma_{\max} \le 1$）、严格遵守 **`#314` `measured_mask`** 掩膜纪律的互易检查（部分激励列返回 `OUT_OF_SCOPE` 而非误报）、线程安全的 **Triverio 滤波色散（FDR）+ 有理拟合残差**因果校验，以及去时延 **AAA** 欠采样探测。
- **多工艺角统计**：计算合格率、`Cpk` 与精确单侧 **95% Clopper-Pearson 置信下界（`LCB95`）**。
- **双求解器仲裁（`diff`）**：自动区分无害的端口参考面延迟偏移（`PORT_REFERENCE_OFFSET_OR_FLIP`，并给出 `suggested_deembed_delay_ps` 去嵌建议）与真正的求解器分叉。

## 4. 中性便携包、SI/PI 签核、10 工具 MCP 与只读底线（`v1.2.0`）

- **统一退出码**：`0` 通过 / `WARN` / `OUT_OF_SCOPE`，`1` 指标或良率未达标 / Tier-2 违例，`2` Tier-1 硬公理违例或锁校验失败，`3` Schema / IO 错误。
- **离线交付物**：支持 Rich CLI、JSON、Markdown PR diff、JUnit XML、SARIF、**零外部 CDN 双签 `.rfproof` HTML 报告**（内嵌 Touchstone SHA-256 与可选 `rfauto-helm` `AccuracyCertificate`），以及 **`.rfpack.zip` v1/v2** 全载荷检查（含 `thermal_drift`、`gradients`、`corner_manifest`、`contract_mask`、`farfield`、`budget_context`、`calibration_profile`、`causal_receipt`、`mesh_quality`、`geometry_spec`、`solver_hints`）。
- **系统级级联链路预算、弹性归因与 CI Action**：`rfauto-contract budget` 支持混合 `.sNp`/`.rfpack.zip` 级联增益、噪声系数、IEEE 噪声块、IIP3/IP1dB、SFDR、MDS、EVM 与 ADC 裕度评估，内置裕量弹性导数与内联零 CDN 龙卷风灵敏度图、瓶颈级归因、逐级契约生成及根目录复合 GitHub Action（`action.yml`，详见 [`GITHUB_ACTION.md`](GITHUB_ACTION.md)）。
- **可行域多胞体、高级仲裁与不确定度**：联合 40 条 SymPy 边界求解 `scipy.optimize.linprog` 最大内接 Chebyshev 球、2D 切片（`fbw_vs_rl`/`fbw_vs_il`/`ka_vs_fbw`）、`spec_targets.json` 叠加与零误报复核（`services/feasibility.py`）；闭式向量化 2×2 `sigma_max` 无源快径（`checks/forensics.py`）；IEEE 1597.1 FSV 与 $K\ge 3$ 共识仲裁（`checks/arbitration.py`）；IEEE 370 2x-Thru 夹具取证（`checks/fixture_forensics.py`）；GUM（JCGM 100:2008）不确定度传播与 ILAC-G8 保护带 `GUARD_BAND_WARN`（`checks/uncertainty.py`）；伴随 WCC（`CORNER_COVERAGE_GAP`）+ 重要抽样/子集模拟/Split Conformal 良率界（`checks/corners.py`）；自适应 `contract_mask.json` / `solver_hints.json` 反馈导出器（`io/rfpack.py`）。
- **SI/PI 瞬态眼图与非 DC 抗伪影 TDR**：`rfauto-contract si-pi`（`checks/si_pi_channel.py`）支持 2 端口单端、4 端口差分（`SDD21`/`SDD11`/`SCD21`）及安全 AST/MNA 解析 `rfauto-helm` 无源 SPICE `.subckt`（`LAPLACE`/`Foster RLGC`）；`checks/time_domain.py` 新增 `causal_deconv_tdr`（Blackman-Harris `-92 dB` 旁瓣）显著抑制非 DC 假先兆且保持真非因果脉冲 100% 检出。
- **10 工具只读 MCP 与 Loop Bench v4.0**：懒导入 `FastMCP` 暴露 10 个原子只读工具 + 2 个目录资源（仅 GitHub `@v1.2.0`，永久零 PyPI）；零 CDN 双语 `Bench Dark` / `Lab Paper`（WCAG AA–AAA）工作台集成交互式多胞体切片与 `.rfpack.zip v2` 全载荷审阅器。
- **严格只读承诺**：绝不修改原始 `.sNp` / `.subckt` / `.rfpack.zip` 文件，也**绝不做静默无源强制**来掩盖错误仿真或校准故障。
