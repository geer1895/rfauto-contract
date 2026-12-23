# `rfauto-contract` 核心架构与技术细节概览（`v3.0.0rc1`）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-zh-light.svg" />
    <img alt="rfauto-contract 物理契约验收架构" src="../assets/contract-architecture-zh-light.svg" width="100%" />
  </picture>
</p>

本文简明介绍 **`rfauto-contract`（`v3.0.0rc1`）如何在不调用任何电磁求解器、也不依赖大模型的前提下，完成射频物理极限预审、`.sNp` 法医取证与 `.rfpack.zip v3` 终签验收**。全部 62 条规则的前提与 SymPy 证明矩阵（B1–B62）见 [`FIDELITY.md`](FIDELITY.md)，精确数学定义见 [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md)。

---

## 1. 严格输入校验与零 `skrf` 快速加载

- **契约校验**：YAML 规格文件由 **Pydantic v2** 严格校验（`extra="forbid"` 禁止未知键），配合显式 SI 物理单位解析（`Hz/kHz/MHz/GHz`、`dB`、`ns/ps`、`Ohm`、`mm/um/mil`）及可选 SHA-256 防篡改锁（`rfauto-contract lock`）。
- **零 `skrf` 快速读取（`io/touchstone_fast.py`）**：常见 Touchstone 1.0/2.0 文件直接走纯 NumPy 解析为不可变 `NetworkData` 张量，热路径零 `scikit-rf` 导入（遇到罕见 `Y`/`Z`/`H`/`G`、混模或复数参考阻抗时按需回退）。

## 2. 事前物理极限预审（62 条规则，SymPy 62/62 已证，3 级分层）

在投入仿真算力之前，`rfauto-contract bounds` 会评估 **62 条经 SymPy 符号核验的物理极限**（`52 core_rf` + `10 rf_system`，B1–B62），配套 **27 条实时 Pareto 权衡曲线**与 **26 项声明式插件指标**：

- **Tier 1（物理公理）**：无源能量守恒、互易前提、Foster 无耗电抗正斜率定理（B8）、无耗互易三端口不可能定理（B1）、Caves 量子噪声下界（B61）→ `HARD_VIOLATION`（**退出码 `2`**）。
- **Tier 2（条件理论界）**：Bode-Fano、Nevanlinna-Pick、Chu-Harrington / Thal 电小天线、Friis 级联噪声、有源二端口稳定性（`K`/`μ`/`MAG`/`MSG`/Mason `U`）、相控阵/MIMO（B41–B46）、PA/ISAC（B47–B52）、EMC/ESD（B53–B57）与低温超导量子读出（B58–B62）。
- **Tier 3（参考告警）**：Cohn 有限 $Q_u$ 窄带滤波器插损理想参考与工程裕度提示。

核心原则是**前提缺失时诚实弃权**：未声明地平面模式或无源线性网络假设时，一律返回 **`OUT_OF_SCOPE`**，绝不制造假通过或假失败。

## 3. 事后取证、SI/PI、PDN、多物理场与多求解器仲裁

- **S 参数取证（`diagnose`）**：闭式向量化 2×2 `sigma_max` 无源快径、功率波重归一化 N 端口检验、严守 **`#314` `measured_mask`** 掩膜纪律的互易检查、线程安全 **Triverio 滤波色散（FDR）+ 有理拟合残差**因果检验、去时延 **AAA** 欠采样探测及抗伪影非 DC `causal_deconv_tdr`。
- **双求解器与共识仲裁（`diff`）**：IEEE 1597.1 FSV（`ADM`/`FDM`/`GDM`）、$K\ge 3$ 共识仲裁、端口参考面时延偏移剥离（`suggested_deembed_delay_ps`）与 IEEE 370 2x-Thru 夹具取证。
- **级联预算与可行域多胞体**：`budget` 支持混合 `.sNp`/`.rfpack.zip` 级联增益/NF/IIP3/SFDR/EVM/ADC 评估、解析裕度弹性与内联零 CDN 龙卷风灵敏度图；`feasibility` 基于 `scipy.optimize.linprog` 求解联合 62 条 SymPy 边界的最大内接 Chebyshev 球（零误报复核）及可选 `[smt]` Z3 形式化 UNSAT-core 证明（`formal_proof.json`）。
- **SI/PI、PDN、非线性与量子签核**：IEEE 802.3ck/dj 112G/224G PAM4 **COM + ERL + IBIS-AMI** 联合 CTLE/Tx-FFE/Rx-DFE 优化与多干扰源 FEXT/NEXT 串扰（`checks/si_pi_channel.py`）；**PDN** 目标阻抗与 3D Q3D IR-Drop（`checks/pdn_signoff.py`）；非线性 `.xnp`/`.lp` 能量守恒（`checks/xparam_forensics.py`）；热弹 Ruze 与微放电/电晕击穿（`checks/multiphysics_signoff.py`）；低温 EPR/Foster 求和律（`checks/quantum_signoff.py`）。
- **不确定度与工艺角**：GUM（JCGM 100/101/102）复数蒙特卡洛、ILAC-G8 `GUARD_BAND_WARN`、伴随 WCC（`CORNER_COVERAGE_GAP`）、`Cpk` 与单侧 95% Clopper-Pearson `LCB95`。

## 4. `.rfpack.zip v3` 10 大超级闭环、流片终签门、12 工具 MCP 与 Loop Bench v5.x（`v3.0.0rc1`）

- **统一退出码**：`0` 通过 / `WARN` / `OUT_OF_SCOPE`，`1` 指标或良率未达标 / Tier-2 违例，**`2` Tier-1 硬公理违例 / 篡改锁失配 / 静默钳制 / 红队硬拦截**，`3` Schema / IO 错误。
- **10 大超级闭环防伪造与红队防线**：`ContractRunner.run_rfpack()` 确定性校验 §15.1 全部 10 键（`formal_proof`、`si_pi_com`、`pdn_signoff`、`xparam_nonlinear`、`quantum_epr`、`multiphysics_stress`、`multipactor_margin`、`hil_measurement`、`merkle_lineage`、`tapeout_certificate`）——含单包 Merkle 根独立复算与自环拦截、伪造 `si_pi_com` 非无源干扰源/非有限值拦截、`hil_measurement` 无源守卫与矛盾 `formal_proof` 拦截。
- **8 支柱流片前终签门（`tapeout-signoff`）**：`checks/tapeout_gate.py` 聚合 8 大工程支柱签发防篡改 `tapeout_certificate.json`（深度遍历嵌套 `pillars` 防止顶层伪造签批），并完整渲染于零 CDN 双签 **`.rfproof` HTML 报告**。
- **12 工具只读 MCP 与 Loop Bench v5.x**：懒导入 `FastMCP` 暴露 **12 个原子只读工具 + 2 个目录资源**（仅 GitHub `@v3.0.0rc1`，永久零 PyPI）；零 CDN 双语 **`Bench Dark` / `Lab Paper`** 工作台满足 **WCAG 2.1 AA**（文字对比度 Dark `>= 5.60:1`、Light `>= 4.86:1`，含 skip-link、`:focus-visible` 与 ARIA 角色），配套 `< 3 MB` 离线 WASM 演示包与四平台零 PyPI CI 模板（GitHub Actions、GitLab CI、Jenkins、Bazel `MODULE.bazel` `3.0.0-rc.1`，详见 [`GITHUB_ACTION.md`](GITHUB_ACTION.md)）。
- **严格只读承诺**：绝不修改原始 `.sNp` / `.subckt` / `.ami` / `.xnp` / `.lp` / `.rfpack.zip` 文件，也**绝不做静默无源强制**来掩盖错误仿真或校准故障。
