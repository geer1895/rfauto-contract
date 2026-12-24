# 数学规范、前提守卫与四道防线自检（Mathematical Specification）

本文档定义 `rf-contract` v0.1 所有核心物理极限规则（`RF-Bounds`）与 S 参数取证/仲裁规则的**精确数学表达、权威文献出处、Assumptions-as-Code 前置条件、三档裁决策略以及强制自检测试规范**。实现时严禁凭记忆修改公式系数或省略单位校验。

---

## 1. 三档裁决与物理属性路由规则

### 1.1 器件能力声明（Device Capability Flags）
契约顶层 `device` 字段必须显式声明：
- `passive: bool`（是否无源）
- `reciprocal: bool`（是否互易）
- `linear_small_signal: bool`（是否满足线性小信号模型）
- `num_ports: int`（端口数）
- `topology_class: Literal["filter", "antenna", "matching", "coupler", "divider", "lna", "pa", "interconnect", "generic"]`

### 1.2 三档裁决语义
| 层级 | 枚举名 | 触发条件 | 对整体 Pass 的影响 |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `HARD_VIOLATION` | 违背公理级定理或精确代数不变量 | **硬失败**（退出码 `2`） |
| **Tier 2** | `CONDITIONAL_BOUND` | 所有前置假设显式核实通过后仍越过经典物理界 | **失败**（退出码 `1`；若任何假设未核实则降级为 `OUT_OF_SCOPE` 不判败） |
| **Tier 3** | `MODEL_BENCHMARK` | 超出经典理想工程近似上限 | **仅警告（`WARN`）**，不判失败，提示核查拓扑假设或损耗口径 |

---

## 2. `RF-Bounds` 首批 7 条核心规则（6 硬 + 1 参考）

### 规则 B1：无耗互易三端口同时全匹配不可能定理（`bounds.lossless_reciprocal_3port`）
- **层级**：`Tier 1 (HARD_VIOLATION)`
- **文献出处**：D. M. Pozar, *Microwave Engineering*, 4th Ed., §7.1 ("Basic Properties of Dividers and Couplers").
- **数学证明要点**：若三端口网络同时满足无耗（$S^H S = I$）、互易（$S = S^T$）且全端口匹配（$S_{11} = S_{22} = S_{33} = 0$），则由正交列条件可得 $S_{12}^* S_{13} = 0$、$S_{12}^* S_{23} = 0$、$S_{13}^* S_{23} = 0$，导致至少两个支路全为零，无法满足归一化条件 $|S_{12}|^2 + |S_{13}|^2 = 1$ 等三式联立，产生数学矛盾。
- **定量工程拦截形式**：若契约要求 `num_ports == 3`, `passive == True`, `reciprocal == True`, 且在公共频段内同时要求三端口高匹配且理想无耗（`lossless_ideal: true`），直接判定 `HARD_VIOLATION`；对有耗互易三端口（如含内部隔离电阻的 Wilkinson），返回 `PASS` 或 `OUT_OF_SCOPE` 确保零误杀。
- **前置条件**：`device.num_ports == 3`, `device.passive == True`, `device.reciprocal == True`, 且契约显式声明 `lossless_ideal: true` 及三端口同时匹配要求。
- **自检测试**：SymPy 符号验证 $3\times 3$ 复对称酉矩阵对角全零无解；合法 Wilkinson（含隔离电阻损耗）确保零误杀。

---

### 规则 B2：经典解析 Bode-Fano 宽带匹配极限（`bounds.bode_fano_canonical`）
- **层级**：`Tier 2 (CONDITIONAL_BOUND)`
- **文献出处**：R. M. Fano, "Theoretical limitations on the broadband matching of arbitrary impedances," *J. Franklin Inst.*, 1950; D. M. Pozar, *Microwave Engineering*, 4th Ed., §5.9.
- **精确公式**（矩形理想通带 $\Delta\omega = 2\pi(f_{\text{high}} - f_{\text{low}})$ 内常反射系数上限 $\Gamma_m$）：
  1. **并联 $RC$ 负载**：
     $$|\Gamma_m| \ge \exp\!\left(-\frac{\pi}{\Delta\omega \cdot R C}\right)$$
  2. **串联 $RL$ 负载**：
     $$|\Gamma_m| \ge \exp\!\left(-\frac{\pi R}{\Delta\omega \cdot L}\right)$$
  3. **串联 $RC$ 负载**：
     $$|\Gamma_m| \ge \exp\!\left(-\frac{\pi R C}{\frac{1}{\omega_{\text{low}}} - \frac{1}{\omega_{\text{high}}}}\right)$$
  4. **并联 $RL$ 负载**：
     $$|\Gamma_m| \ge \exp\!\left(-\frac{\pi L / R}{\frac{1}{\omega_{\text{low}}} - \frac{1}{\omega_{\text{high}}}}\right)$$
  换算为 dB：$\text{RL}_{\text{best,dB}} = 20\log_{10}(|\Gamma_m|)$（负值，越负越好；若契约要求 `target_s11_db < RL_best_dB`，触发违约）。
- **前置条件（Assumptions-as-Code）**：`device.passive == True`, `matching_network_lossless == True`, 显式提供 4 种标准二元件负载之一及正实数元件值；否则返回 `OUT_OF_SCOPE`（引导改用 B3）。
- **自检测试（数值综合夹逼）**：对给定并联 $RC$，用 `scipy.optimize` 综合 $N=1,2,4,6$ 阶无耗 LC 梯形匹配网络，验证优化得到的最佳带内 $\max|S_{11}|$ 单调逼近且**永远 $\ge |\Gamma_m|$**。

---

### 规则 B3：任意离散 `.s1p` 负载的 Nevanlinna-Pick 匹配可行性（`bounds.nevanlinna_pick`）
- **层级**：`Tier 1 (HARD_VIOLATION)`
- **文献出处**：D. C. Youla, *IEEE Trans. Circuit Theory*, 1964; J. W. Helton, *IEEE Trans. Circuits Syst.*, 1981; P. Delsarte, Y. Genin, Y. Kamp, *Int. J. Circuit Theory Appl.*, 1981.
- **数学核心**：
  1. 给定严格右半平面（RHP）约束点 $p_1,\dots,p_n \in \mathbb{C}_+$ 及目标反射上限 $\rho \in (0,1)$，构造归一化 Pick 矩阵：
     $$P_{ij}(\rho) = \frac{1 - w_i w_j^* / \rho^2}{p_i + p_j^*}$$
     可行必要条件为 $P(\rho) \succeq 0$（$\lambda_{\min}(P) \ge -\epsilon$）。用二分法求临界 $\rho_{\min}$。
  2. 对任意离散 `.s1p` 负载，先执行因果无源有理拟合提取 RHP 约束点；若拟合残差优于阈值（默认 `< -35 dB`）则求解 Pick 矩阵，否则诚实返回 `OUT_OF_SCOPE`。
- **前置条件**：`device.passive == True`, `matching_network_lossless == True`, $|S_L| < 1$, 有理拟合达标。
- **自检测试**：对由标准并联 $RC$ 生成的 `.s1p` 验证与 B2 一致；构造无耗 LC 匹配网络确认不可越界。

---

### 规则 B4：带地平面守卫的 Chu-Harrington / Thal 电小天线 $Q$ 下界（`bounds.chu_harrington`）
- **层级**：`Tier 2 (CONDITIONAL_BOUND)`
- **文献出处**：L. J. Chu, *J. Appl. Phys.*, 1948; J. S. McLean, *IEEE TAP*, 1996; A. D. Yaghjian & S. R. Best, *IEEE TAP*, 2005.
- **精确公式**（McLean 精确闭式）：
  $$Q_{\text{Chu}} = \frac{1}{(ka)^3} + \frac{1}{ka}, \quad k = \frac{2\pi f_0}{c_0}$$
  双模圆极化/TM+TE 兼备：
  $$Q_{\text{Chu,dual}} = \frac{1}{2}\left(\frac{1}{(ka)^3} + \frac{2}{ka}\right)$$
  结合 Yaghjian-Best 阻抗带宽与辐射效率 $\eta_r$ 修正（$Q_{\text{lossy}} = \eta_r Q_{\text{Chu}}$）：
  $$\text{FBW}_{\max} \approx \frac{2|\Gamma_m|}{\eta_{\min} Q_{\text{Chu}} \sqrt{1 - |\Gamma_m|^2}}$$
- **强制前置守卫**：
  - `device.passive == True`, `non_foster == False`
  - **`ground_plane_included_in_radius: true`**（未显式确认时 100% 返回 `OUT_OF_SCOPE`）
  - $ka \le 1.0$
  - 显式声明 `min_radiation_efficiency` $\in (0, 1]$（未声明时返回 `OUT_OF_SCOPE`）。
- **自检测试**：$ka \to 0$ 时 $Q_{\text{Chu}}(ka)^3 \to 1$；缺失地平面或效率声明时 100% 返回 `OUT_OF_SCOPE`。

---

### 规则 B5：有源小信号二端口精确代数不变量（`bounds.active_two_port`）
- **层级**：`Tier 1 (HARD_VIOLATION)`
- **文献出处**：J. M. Rollett, 1962; M. L. Edwards & J. H. Sinsky, *IEEE TMTT*, 1992; S. J. Mason, 1954; G. Gonzalez, *Microwave Transistor Amplifiers*, 2nd Ed.
- **精确公式**（$\Delta = S_{11}S_{22} - S_{12}S_{21}$）：
  - $K = \frac{1 - |S_{11}|^2 - |S_{22}|^2 + |\Delta|^2}{2|S_{12}S_{21}|}$
  - $\mu = \frac{1 - |S_{11}|^2}{|S_{22} - \Delta S_{11}^*| + |S_{12}S_{21}|}$
  - $K \le 1 \Rightarrow \text{MSG} = |S_{21}/S_{12}|$；$K > 1, |\Delta| < 1 \Rightarrow \text{MAG} = |S_{21}/S_{12}|(K - \sqrt{K^2 - 1})$
  - **Mason 单向化增益（修正共轭项并消除 $S_{12}=0$ 奇点）**：$$U(S) = \frac{|S_{21} - S_{12}|^2}{\left(1 - |S_{11}|^2 - |S_{22}|^2 + |\Delta|^2\right) - 2\,\text{Re}(S_{21} S_{12}^*)}$$
- **前置条件**：`device.linear_small_signal == True`, `num_ports == 2`, `single_stage_device == True`, 提供晶体管 `.s2p`。无外部中和时目标增益不可超 MAG；即使允许任意无耗互易中和/反馈，小信号增益不可超 Mason $U$。
- **自检测试**：随机生成 100 个无耗互易嵌入网络包覆晶体管，验证 Mason $U$ 不变至 $< 10^{-10}$。

---

### 规则 B6：级联系统 Friis 噪声系数下界（`bounds.friis_noise`）
- **层级**：`Tier 2 (CONDITIONAL_BOUND)`
- **文献出处**：H. T. Friis, *Proc. IRE*, 1944; D. M. Pozar, §10.2.
- **精确公式**：
  $$F_{\text{total}} = F_1 + \frac{F_2 - 1}{G_1} + \cdots, \quad \text{NF}_{\text{sys,dB}} \ge L_{\text{pre,dB}} + \text{NF}_{\min,\text{LNA,dB}}$$
- **前置条件**：室温 $T_0 = 290\text{ K}$、阻抗匹配可用增益口径。

---

### 规则 B7（Tier 3 参考）：Cohn 窄带有限 $Q_u$ 滤波器插损理想参考（`bounds.cohn_filter_loss`）
- **层级**：`Tier 3 (MODEL_BENCHMARK)`（仅 `WARN`，绝不判失败）
- **文献出处**：S. B. Cohn, *Proc. IRE*, 1959; Matthaei-Young-Jones.
- **精确公式**：$\text{IL}_0\,(\text{dB}) = \frac{10}{\ln 10} \cdot \frac{\sum_{i=1}^N g_i}{\text{FBW} \cdot Q_u}$。
- **前置条件**：`topology_class == "filter"`, $\text{FBW} \le 0.15$，给定阶数 $N$、标准原型与估计 $Q_u$。
- **自检测试**：$Q_u \to \infty \Rightarrow \text{IL}_0 \to 0$；3 阶巴特沃斯 $\sum g_i = 4$ 精确验证。

---

## 3. 事后验证、S 参数取证与跨求解器仲裁规范

1. **连续裕度符号约定**：正数 = 通过余量，负数 = 违约超标量，并强制记录 `worst_freq_hz`。
2. **无源性与互易性**：无源性 $\max_f \sigma_{\max}(S(f)) \le 1 + \epsilon_{\text{pass}}$；互易性必须使用**非共轭转置 `.T`**（严禁 `.conj().T`）。
3. **带限因果代理（严禁朴素 Hilbert）**：基于严格左半平面极点约束的 Vector Fitting 复数相对 RMSE，并显式附带边缘置信说明。
4. **欠采样谐振峰探测**：结合最大相位跳变（排除均匀传输线线性相移）、窄陷波 `-3 dB` 点数稀疏度（`< 3` 点告警）与局部曲率尖峰。
5. **多工艺角良率**：glob 批量评估并输出 `yield_rate`、`worst_corner_file` 与跨角最差裕度。
6. **跨求解器仲裁**：对主/次求解器在重叠频段内通过**复数实部/虚部分别三次样条插值**对齐，校验最大幅值差、复数相对误差及中心频偏 $\Delta f_0$，并核查参考阻抗 $Z_0$ 一致性。

---

## 4. 四道防线自检测试体系
1. **防线 1（`tests/unit/`）**：`SymPy` 符号推导对照 + 全量单位换算校验。
2. **防线 2（`tests/unit/`）**：极端渐近与守恒退化测试（$Q_u\to\infty$, $ka\to 0$, Mason $U$ 不变性）。
3. **防线 3（`tests/bracketing/`）**：多阶无耗 LC 匹配数值优化夹逼自检（永远不能超越 Bode-Fano / Pick）。
4. **防线 4（`tests/corpus/`）**：`HOLDS`（0% 误杀）/ `VIOLATED`（100% 拦截）/ `OUT_OF_SCOPE`（100% 诚实拒判）及 v0.2 黄金回归语料库 `test_golden_regression_corpus.py`。

---

## 5. v0.2 数学方法论升级与增补规则（B8–B12）

1. **统一功率波重归一化（`core/renorm.py`）**：采用 Frickey (1994) / Kurokawa 公式 $S_{\text{new}} = A^{-1}(S - R^H)(I - RS)^{-1}A^H$，与 `skrf.network.renormalize_s(..., s_def="power")` 误差 $< 10^{-15}$；所有矩阵无源/互易检查及跨求解器仲裁前统一归一化至实参考阻抗。
2. **B1 升级（Takagi 奇异值下界）**：$|S_{11}| + |S_{22}| + |S_{33}| \ge \max(0, \sigma_2 + \sigma_3 - \sigma_1)$；允许 `internal_absorptive_elements: true` 豁免 Wilkinson/Gysel 功分器。
3. **B3 升级（Helton 1981 直接 $j\omega$ 离散 `.s1p` 界）**：废除含噪离散 `.s1p` 上的 RHP 零点提取；改用外因子分解 + Nehari Hankel SVD 及带边 5% $C^1$ 余弦对数松弛，并硬编码 5 项 `OUT_OF_SCOPE` 守卫。
4. **B4 升级（Chu-Harrington / McLean）**：默认双模下界；无外加匹配采用精确 RLC 二次根消除低 $Q$ 高估，多阶匹配切换 Bode-Fano 上限。
5. **B5 升级（无条件稳定与 Mason $U$）**：以 Edwards-Sinsky $\mu > 1$（而非仅 $K > 1$）作为无条件稳定充要判据；Mason $U$ 使用无分支共轭形式消除 $S_{12}=0$ 奇点。
6. **B6 升级（低温 Friis）**：支持 `physical_temp_k` 按 $F_{\text{passive}} = 1 + (L_a - 1)T_{\text{phys}}/290$ 折算。
7. **增补规则 B8–B12**：
   - `B8 bounds.foster_reactance`（Tier 1）：无耗无源单端口 $dX/d\omega > |X|/\omega \ge 0$、$dB/d\omega > |B|/\omega \ge 0$。
   - `B9 bounds.rozanov_absorber`（Tier 1/2）：金属背板吸波体厚度-带宽因果界。
   - `B10 bounds.aperture_array`（Tier 2）：非超方向性平面口径增益与最高工作频率无栅瓣间距界。
   - `B11 bounds.mimo_tarc_ecc`（Tier 1 & 3）：`TARC <= sigma_max(S) <= 1` 与低效率（$\eta_{\text{rad}} < 0.90$）纯 S 参数 ECC 失效警告。
   - `B12 bounds.pa_efficiency`（Tier 2/3）：Class A/B/F/导通角理想漏极效率与 PAE 天花板。
8. **两级 Triverio 滤波色散因果检验（`checks/causality.py`）**：一级 5 阶 Chebyshev I 型最小相位滤波色散关系（FDR）+ 保守前缘时延剥离 + 缺失 DC/高频积分上界；越界触发二级 LHP 有理拟合 RMSE 复核。
9. **四步 AAA 去时延欠采样检测（`checks/undersampling.py`）**：Nyquist 混叠拦截 → 中位局部群时延剥离 → 噪声门限 AAA 重心有理网格间偏离度 → 广义箭头矩阵极点半高宽比联合判定。
10. **三步解耦跨求解器仲裁（`checks/arbitration.py`）**：功率波重归一化 → $\pm 10\text{ ps}$ 端口时延微移与 $180^\circ$ 极性翻转标定（`PORT_REFERENCE_OFFSET_OR_FLIP`）→ 误差与中心频偏裁决。
11. **三层乘法门控 Minimax RLVR 奖励（`benchmark/scoring.py`）**：IO/篡改锁 `-0.50`；物理门禁失守 `[-0.20, 0.00]`；通过后用最差归一化裕度 Sigmoid 塑形，仅在全掩模达标（$\tilde{\mu}_{\min} \ge 0$）后解锁平均裕度与良率/仲裁奖励。

---

## 6. v0.3.0 扩展规则（B13–B18）、TDR 取证与性能优化

1. **增补规则 B13–B18（规则库总计 18 条）**：
   - `B13 bounds.noise_circles_match`（Tier 1）：精确噪声因子 $F(\Gamma_s) = F_{\min} + \frac{4R_n}{Z_0}\frac{|\Gamma_s-\Gamma_{\text{opt}}|^2}{(1-|\Gamma_s|^2)|1+\Gamma_{\text{opt}}|^2}$、50 Ω 噪声系数与等噪声圆 $(C_F, R_F)$。
   - `B14 bounds.stability_circles`（Tier 1/2）：源/载稳定圆 $(C_S, R_S, C_L, R_L)$、Edwards-Sinsky $\mu/\mu'$ 与 50 Ω 原点振荡风险检验。
   - `B15 bounds.skin_effect_loss`（Tier 2/3）：$\alpha_d = \frac{20\pi}{\ln 10}\sqrt{\varepsilon_{\text{eff}}}\tan\delta/\lambda_0$ 介质损耗 + 趋肤深度 $\delta_s$ + Hammerstad-Jensen 粗糙度系数 $K_{SR}=1+\frac{2}{\pi}\arctan(1.4(R_q/\delta_s)^2)$。
   - `B16 bounds.harmonic_filter_order`（Tier 1）：Butterworth / Chebyshev（$\text{acosh}$）/ Elliptic（完全椭圆积分比）精确最低阶数 $N_{\min}$。
   - `B17 bounds.link_budget_shannon`（Tier 1）：FSPL + $k_B T B$ 热噪声底 + 香农容量 $C = B\log_2(1+\text{SNR})$。
   - `B18 bounds.coupled_line_directivity`（Tier 1）：无源 4 端口定向耦合器最小直通插损 $\text{IL}_{\text{thru,min}} = -10\log_{10}(1 - 10^{-C_{\text{dB}}/10})$。
2. **时域 TDR 取证（`checks/time_domain.py`）**：Kaiser(β=6) 加窗 DC 锚定厄米 IRFFT 阶跃响应 $Z(t)=Z_0\frac{1+\rho(t)}{1-\rho(t)}$，监控阻抗极值与负时间前驱非因果能量比。
3. **Touchstone 2.0、真实数据压测与 154× 加速**：3D 批量化功率波重归一化；DC 安全的 Triverio FDR（过滤 `f=0`、对数保护、单通道降采样 Stage-2 VF）；高端口 `select_dominant_pairs`（≤12 对）；AAA 细网格封顶 2001 点。20 个真实开源文件总审计耗时从 `18m15s` 降至 `7.12s`。

## v0.4.0 增补规则（B19–B28，28 条规则 & 26 项插件指标）

- **B19 `balun_phase_amp_balance`**：由幅度不平衡 $\Delta A_{\text{dB}}$ 与相位不平衡 $\Delta\phi$ 给出巴伦共模抑制比精确天花板 $\text{CMRR} = -20\log_{10}\left|\frac{10^{\Delta A/20} e^{j\Delta\phi} - 1}{10^{\Delta A/20} e^{j\Delta\phi} + 1}\right|$。
- **B20 `waveguide_cutoff_mode`**：矩形波导 $f_{c,mn} = \frac{c}{2\sqrt{\varepsilon_r\mu_r}}\sqrt{(m/a)^2+(n/b)^2}$；圆形波导以 Bessel 零点 $p'_{mn}$（`jnp_zeros`）与 $p_{mn}$（`jn_zeros`）精确判定单模频带。
- **B21 `microstrip_dispersion_mode`**：Hammerstad-Jensen 准 TEM 有效介电常数与横向谐振 / $\text{TE}_1$ 表面波截止守卫。
- **B22 `phase_noise_leeson_jitter`**：Leeson 单边带相噪底与对数分段积分 RMS 相位抖动下界。
- **B23 `iip3_sfdr_cascade`**：级联 $\text{IIP}_3$ 倒数和定理与双音 $\text{SFDR} = \frac{2}{3}(\text{IIP}_3 - N_{\text{floor}})$。
- **B24 `radar_range_equation`**：单站雷达方程 $P_r = \frac{P_t G^2 \lambda^2 \sigma}{(4\pi)^3 R^4 L}$（已通过 SymPy $R^{-4}$ 幂次验证）。
- **B25 `mimo_capacity_svd`**：Foschini-Telatar SVD 精确容量与 Jensen 上界 $C \le \min(N_t, N_r)\log_2(1 + \text{SNR})$。
- **B26 `q_factor_resonator_cavity`**：矩形 $\text{TE}_{101}$ 与圆柱 $\text{TM}_{010}$ 金属腔无载 $Q_u$ 上限（Pozar §6.3）。
- **B27 `power_handling_breakdown`**：同轴电缆 $P_{\max} = \frac{\pi E_{\text{bd}}^2 a^2}{\eta}\ln(b/a)$（SymPy 验证 $b/a = e^{1/2}$ 即 $30\,\Omega$ 达到功率极值）及矩形波导峰值击穿功率上限。
- **B28 `thermal_noise_adc_enob`**：综合量化噪声与时钟孔径抖动 $\text{SNR}_{\text{jit}} = -20\log_{10}(2\pi f_{\text{in}} t_j)$ 的 `ENOB` 上界（Walden 1999）。
- **模块化指标注册表与服务层**：`checks/metrics.py` 解耦为 26 项插件指标（新增 `return_loss_db`、`icr_db`、`phase_unwrap_deg`）；`services/`、`engine/cache.py`、`engine/batch.py`、`reporters/charts.py`、`web/` 分层独立。
