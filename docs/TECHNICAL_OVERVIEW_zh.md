# `rfauto-contract`：零求解器射频物理极限预审、只读 S 参数法医取证与 CAM 签收技术白皮书

**版本：** `1.4.0` · **协议：** Apache-2.0 · **技术栈：** Python 3.11+（`NumPy` / `SciPy` / `Pydantic v2` / 可选 `FastMCP` 与 `SymPy`） · **英文版：** [TECHNICAL_OVERVIEW.md](TECHNICAL_OVERVIEW.md)

## 摘要

`rfauto-contract` 定位为射频/微波工程中只读、零求解器、零大模型的物理验收法典。它不产生电磁场，而是在仿真投入算力前用 40 条经 SymPy 符号证明且**全部 40/40 与生产源码数值双向互证**的物理极限拦截不可达指标；在仿真或实测后无损审查 Touchstone（`.sNp` / `.ts` 2.1）、CITIfile（`.cti`）与 MDIF（`.mdf`）文件；支持相控阵有源扫描盲点检测（`array-scan`）、Platzker/Nyquist NDF 多级内部环路稳定性审查（`ndf-stability`）以及原始 X 参数/Load-Pull 大信号取证（`large-signal`）；通过 IEEE Std 1597.1 FSV 仲裁多求解器分歧；并对板级制造包执行只读签收（`IPC-D-356A` LVS、几何 XOR/Hausdorff、背钻残桩与 CAD-vs-CAM 漂移）。引擎围绕确定性退出码（`0/1/2/3`）与诚实弃权原则（前提缺失即返 `OUT_OF_SCOPE`）设计，提供 `19` 项只读 MCP 工具与零 CDN 双语工作台。本文简要阐述其 `v1.4.0` 功能封板版的方法论、实测指标以及**成功设计与失败/证伪复盘**。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/contract-architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/contract-architecture-zh-light.svg" />
    <img alt="rfauto-contract 物理契约验收架构" src="../assets/contract-architecture-zh-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>图 1. <code>rfauto-contract</code>（v1.4.0）架构图：涵盖严格 Pydantic 契约与事前物理极限、零 <code>skrf</code> 快速读取、只读法医取证引擎与确定性退出码/<code>.rfpack.zip</code> 报告。</em></p>

---

## 1. 问题定义与动机

自动化射频设计与 AI 智能体闭环通常在四个环节发生静默失效：

1. **追逐违背物理极限的指标**：向仿真器提交违反能量守恒、无耗互易三端口不可能定理、Bode-Fano 匹配带宽或 Chu-Harrington 天线 Q 极限的目标，白白消耗数小时算力。
2. **盲信存在隐性缺陷的 `.sNp`**：未收敛网格、频点间隙非无源凸起、去嵌相位错误或噪声阻抗变换错误往往肉眼难辨，却会导致瞬态电路仿真发散。
3. **静默篡改与虚假通过**：事后“无源强制”掩盖了建模漏洞；物理定理前提缺失时强行返回 `PASS` 会制造危险的虚假安全感。
4. **版图出图后的加工偏差**：单位缩放（`25.4×`）、镜像手性翻转（`det = -1`）、跨层短路或背钻残桩会让 CAD 仿真达标的设计在实板阶段直接报废。

---

## 2. 系统架构与核心方法

全部校验严格遵循只读契约（图 2）。YAML 规格文件由 Pydantic v2 严格校验（`extra="forbid"`），支持显式 SI 单位解析与可选 SHA-256 防篡改锁（`rfauto-contract lock`）。

```mermaid
flowchart LR
  SPEC["YAML 规格 / 链路预算 / CAM 清单"] --> PRE["事前预审：40 条 SymPy 极限与 Chebyshev 可行域"]
  NET["只读 .sNp / TS 2.1 / .cti / .mdf / .d356"] --> LOAD["零 skrf 快读 + 50 Ohm 重归一 (保留 NoiseData)"]
  LOAD --> FOR["无源 SVD + 哈密顿束 + 噪声公理 + FDR/Bode-Blaschke"]
  FOR --> ADV["T-10 滤波器取证 + IEEE 370 / TRL / 12 项误差 + 2K 混模"]
  ADV --> ARB["cam-signoff + Clause 5.2 FSV 仲裁 + .rfpack.zip SHA-256"]
  PRE --> EXIT["确定性退出码：0 通过/弃权 | 1 未达标 | 2 硬违例 | 3 语法错误"]
  ARB --> EXIT
```
<p align="center"><em>图 2. 从事前物理极限与多格式只读加载，经物理法医、计量/CAM 签收直至确定性退出码的完整验证流水线。</em></p>

### 2.1 事前物理极限预审（40/40 SymPy 与源码双向互证）
- **三级判定语义**：Tier-1 公理（无源性、互易性、Foster 电抗正斜率、无耗三端口不可能定理）触发 `HARD_VIOLATION`（退出码 `2`）；Tier-2 条件界（Bode-Fano、Nevanlinna-Pick、Chu-Harrington、Friis、稳定圆、波导/微带截止、功放热结温/Doherty）返回 `FAIL`（`1`）或在前提缺失时诚实返回 `OUT_OF_SCOPE`（`0`）；Tier-3 Cohn 窄带提示返回 `WARN`（`0`）。
- **数据驱动与解析分工**：`6` 条直接消费 `.sNp`（`B3`、`B5`、`B8`、`B11`、`B13`、`B14`），`34` 条为解析事前估算器，配套 `27` 条实时 Pareto 曲线与基于 `scipy.optimize.linprog` 的最大内接 Chebyshev 可行域球（`feasibility`）。
- **双向核验（`bounds/sympy_audit.py`）**：全部 `40/40` 规则同时完成 SymPy 符号校验与生产 Python 函数数值互证，根治常数与分段误差（如 `4.343` vs `10/ln(10)` 及同轴 TE11 贝塞尔导数根）。

### 2.2 S 参数取证、因果性、噪声与 2K 端口混模稳定
- **网格间哈密顿无源性与 9 类故障注入**：除向量化逐点 `sigma_max` SVD 外，哈密顿束虚轴特征值扫描可检出藏在采样频点*之间*的非无源凸起；内置确定性 `9` 类物理故障注入器（`inject-fault`，含 `intergrid_non_passive`）用于回归压测。
- **噪声与混模完整性**：通过 Pospieszalski/Rothe-Dahlke PSD 与 Bosma 被动噪声公理核验 `[Noise Data]`；`core/renorm.py` 重归一化时完整保留并经 Möbius 变换更新 `Gamma_opt`；稳定度分析（`K`、`B1`、`mu1`、`mu2`、`mu_DD`、`mu_CC`、`MAG`/`MSG`、Mason `U`）推广至 `2K` 端口（`4/8/12+` 端口）。
- **因果性与滤波器取证**：向量化 Triverio-FDR 与 Bode-Blaschke 过剩相位诊断可识别非因果提前，同时在陡峭带通/低通截断处诚实弃权；`filter-audit` 提取 AAA 极零点与 Cohn `Q_u`，严格按 T-10 门控（通带 `RL >= 8 dB`、条件数/RMSE 门槛、零高斯-牛顿拟合）执行 Cameron `N+2` 横向耦合矩阵（含 `M_SS`/`M_LL` 与 Froissart 剪枝）。

### 2.3 相控阵、内部环路、大信号取证与制造签收
- **相控阵有源扫描（`array-scan`，可选接入 B11）**：计算逐单元有源反射系数 `Gamma_m(theta, phi)`、扫描角 TARC、扫描盲点越界以及 TR 组件逆功率风险（`|Gamma_m| > 1`）。
- **多级内部环路稳定性（`ndf-stability`）**：基于 Platzker/Nyquist 归一化行列式函数（`NDF`），支持单环返回比、多级返回比阵列与开环环路矩阵；采用无分支割线伪影的相邻相位差 `arg(NDF[i+1]*conj(NDF[i]))` 计算精确 Cauchy 绕数，内置欠采样 `OUT_OF_SCOPE` 守卫与单环增益/相位裕度（`GM`/`PM`）。
- **原始 X 参数与 Load-Pull 大信号取证（`large-signal`）**：只读审查 `.xnp`、`.lp`、`.csv`、`.tsv` 与 `.json` 数据集，检验非有限值、无源负载 `|Gamma_L| <= 1`、能量守恒（`Pout <= Pin + Pdc + tol`）、负耗散、`PAE <= 100.1%`、`PAE <= DE`、上报与物理 PAE 一致性、低激励 `X^(S)` 与 `.s2p` 对应关系、共轭泄漏 `|X^(T)|/|X^(S)|` 以及热结温安全工作区（SOA）。
- **IEEE Std 370 / TRL / 12 项误差盒**：只读诊断 `2x-thru`（2P/4P）、`1x-reflect`、`4n`、`trl-kit` 与 `vna-12term`，将夹具不对称或去嵌失误与器件本身缺陷区分开来。
- **CAM 与 IPC-D-356A 签收（`cam-signoff`）**：检验几何 XOR/Hausdorff、单位缩放与镜像手性（`det = -1` 触发退出码 `2`）、标准 80 列 `IPC-D-356A` 开短路 LVS（支持空引脚 `VIA` 与 `N/C` 隔离）、背钻残桩谐振、蚀刻/粗糙度阻抗角点、缝合地孔间距及 CAD-vs-CAM `.sNp` 仲裁。
- **系统计算器与中性交换包**：提供级联链路 `budget`、区间混频 `spurious` 规划、PDN 目标阻抗签核、简化解析 SI/PI 眼图/COM/ERL 近似，以及 `.rfpack.zip`（`manifest.schema_version = "1.0"`）SHA-256 与嵌套热力学载荷审计。

### 2.4 退出码与处置动作速查表

| 退出码 | 判定语义 | 典型触发原因 | 推荐处置动作 |
| :--- | :--- | :--- | :--- |
| **`0`** | `PASS` / `WARN` / `OUT_OF_SCOPE` | 指标达标、提示告警或定理前提缺失 | 逐项核对 `status`；绝不把 `OUT_OF_SCOPE` 当作已证通过 |
| **`1`** | `FAIL` | 掩模未达标、良率不足或 Tier-2 条件界违例 | 阅读 `root_causes`、`worst_freq_hz`、裕度 `margin` 与修复建议 |
| **`2`** | `HARD_VIOLATION` | Tier-1 公理违例、防篡改锁失配、CAM 镜像/缩放错误 | 立即停止优化；修正物理模型、网格或版图导出缺陷 |
| **`3`** | Schema / IO / 语法错误 | YAML 语法错误、缺失单位、未知键或非法 SPICE 语法 | 修正输入文件格式后重新执行验证 |

---

## 3. 量化验证与基准测试

| 验证项目 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| 事前物理极限审计（`sympy_audit.py`） | 符号 **`40/40`** 且源码实测 **`40/40`** | `30 core_rf + 10 rf_system`（`6` 数据驱动 + `34` 解析） |
| 内置裁判自检（`self-test`） | **`6/6 PASS`** | 正反物理控制样本，零外部求解器依赖 |
| Touchstone 回归语料库 | **`2,581`** 份分层文件 | 纯 NumPy 零 `skrf` 热路径（`touchstone_fast.py`） |
| 物理故障注入检出率（`inject-fault`） | **`9/9`** 全部检出 | 覆盖 `intergrid_non_passive` 与 `mixed_mode_ref_mismatch` |
| 向量化 `.s16p` 诊断耗时 | **`0.0438 s`**（提速 **`8.19×`**） | 批处理 SVD、TDR 与 2K 端口混模稳定 |
| 真实工程 `.s2p`/`.s4p` 因果卫生回归 | **`252/252`** 解析通过，`0` 告警 | 已精确屏蔽上游误导性 `passivity_enforce()` 告警 |
| 自动化测试、类型与静态检查 | **`400/400 pytest`**, `mypy 0/130`, `ruff 0` | 含 `19` 项只读 MCP 工具与 `29` 项声明式指标 |
| 有源 vs 无源归因 | 精确区分 `ACTIVE_DEVICE_GAIN_EXPECTED` | 严禁把未收敛 2 端口无源网格误判为有源器件 |

---

## 4. 经验总结：成功路线与失败/证伪复盘

### 4.1 已验证的成功经验
1. **诚实弃权（`OUT_OF_SCOPE`）优于强行判定**：强制检查地平面模式、无源线性假设与通带 RL，显著消除真实硬件数据上的误报。
2. **SymPy 符号与源码双向互证**：把 `live_impl_checked_count` 从 `2/40` 补满至 `40/40` 后，当场揪出 6 处单靠文档推导漏掉的常数与分支偏差（`B7`、`B13`、`B15`、`B21`、`B30`、`B39`）。
3. **只读故障注入作为回归真值**：确定性 `9` 类故障确保每次重构后网格间非无源、噪声错算与混模失配仍能被可靠捕获。
4. **批处理向量化**：用批矩阵运算替代逐频点 Python 循环，令 `.s16p` 诊断提速 `8.19×` 且数值完全一致。

### 4.2 失败与被证伪路线复盘

| 失败 / 证伪 / 弃用做法 | 实测失效现象 | 最终替代方案 |
| :--- | :--- | :--- |
| 仅做逐频点 `sigma_max` 无源检测 | 漏检藏在离散采样频点之间的窄带非无源凸起 | 哈密顿束虚轴特征值扫描 + 第 9 类故障回归 |
| 无条件 Bode-Blaschke 过剩相位报警 | 将因果 5 阶 Butterworth 低通（+20 ps）误判为非因果提前 | 陡峭滚降/直流缺口截断保护并诚实弃权 |
| 非线性高斯-牛顿 `N+2` 滤波器拟合（`T-10`） | 在失配（`RL < 8 dB`）或噪声下凭空编造非唯一耦合矩阵 | 解析横向综合，严格受 RL、条件数与 RMSE 门控 |
| 重归一丢弃 `NoiseData` 与带外平拉外推 | 端口 `Z0` 变换丢失噪声表，非 50 Ω 时 `nf_50ohm_db` 失真 | 完整保留并 Möbius 变换 `Gamma_opt` + 有限性/定义域检查 |
| 静默无源强制与仅限 2 端口混模 | 掩盖糟糕的 EM 网格；误判 4/8/12 端口差分网络 | 严格只读 `exit_code == 2` + 泛化 2K 端口混模分析 |
| 静默吞掉不支持的 SPICE 受控源 | 对异常 `.subckt` 返回误导性 S 参数 | 严格续行解析并在非法语法时 fail-closed 返回 `exit_code == 3` |

---

## 5. 功能封板成熟度、退出码契约与深度文档索引

- **项目状态 — 功能完备封板（`v1.4.0`，维护模式）**：40 条事前解析/数据驱动极限加上普适事后物理公理取证，已充分覆盖日常无源、有源、相控阵、封装、大信号与 CAD-to-CAM 验收需求。为避免演变成冗余的公式百科全书，后续不再计划大功能扩展，仅保留 Bug 修复与仪器文件方言兼容维护。
- **退出码契约**：`0`（`PASS` / `WARN` / `OUT_OF_SCOPE`，需逐项查看 `status`）、`1`（指标/良率/Tier-2 未达标）、`2`（Tier-1 硬公理违例/防篡改锁失配/CAM 镜像或缩放失效）、`3`（Schema/IO/语法错误）。
- **诚实边界**：SI/PI `COM`/`ERL` 为简化解析近似（非完整 IEEE 802.3 认证仿真器）；源数据文件（`.sNp`、`.cti`、`.mdf`、`.xnp`、`.lp`、`.d356`、`.rfpack.zip`）绝不原地修改；零大模型运行期依赖、零反向 `import rfauto`。
- **延伸阅读**：[`FIDELITY.md`](FIDELITY.md)（B1–B40 假设与盲点） · [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`TUTORIAL_zh.md`](TUTORIAL_zh.md) · [`GITHUB_ACTION.md`](GITHUB_ACTION.md) · [`DOCS_SPEC.md`](DOCS_SPEC.md)。
