# 验证保真度、适用域与已知盲区说明书（FIDELITY, v1.10.0）

借鉴开源硬件 CI 标杆项目的透明工程哲学，本文档如实披露 `rfauto-contract` 中全部 **41 条内置 `RF-Bounds` 规则（`31 core_rf` + `10 rf_system`；其中 6 条读取 `.sNp` 数据、35 条为解析型事前估算；41/41 启用严格未知键拦截 `ERROR/rc=3`）+ 27 条动态 Pareto 权衡曲线 + 29 项插件指标 + 取证/哈密顿网格间无源/滤波 T-10 取证/夹具/TRL/TDR/仲裁/统计良率/SI-PI/PDN 模块**的验证等级、裁决层级、SymPy 符号证明覆盖、强制前置假设与已知盲区。核心信条：**宁可诚实返回 `OUT_OF_SCOPE`，绝不制造一起冤假错案。**

> **数据驱动（6 条 `.sNp`）vs 解析型事前估算（35 条）**：
> - 直接读取 `.sNp` 网络数据的 6 条规则：`B3 nevanlinna_pick`、`B5 active_two_port`、`B8 foster_reactance`、`B11 mimo_tarc_ecc`、`B13 noise_circles_match`、`B14 stability_circles`。
> - 其余 35 条为基于显式物理参数的解析型事前极限计算器（含 `B41 multiport_power_feasibility`，无须 `.sNp` 即可执行）。

---

## 验证等级定义

- **`AXIOM_VERIFIED`**：基于能量守恒、复变函数、量子力学或线性网络精确代数推导，已通过 SymPy 符号证明 + 数值夹逼 + 语料库零误杀回归。
- **`CONDITIONAL_THEOREM`**：基于经典物理定理，仅在契约显式声明满足全部前置假设时生效；缺少假设一律返回 `OUT_OF_SCOPE`。
- **`PROXY_HEURISTIC`**：带限离散数据下不存在唯一精确解析解，采用经工程校准的数值代理检验，默认偏向提醒而非阻断。
- **`IDEAL_BENCHMARK`**：经典窄带或理想模型参考天花板，仅作 `WARN` 提示。

---

## 表 1：规则保真度矩阵（B1–B41；B1–B40 SymPy 已证 + B41 代数能量守恒单测验证）

| 编号 | 规则 ID | 包归属 | 验证等级 | 裁决层级 | SymPy 证明 | 强制前置前提 | 已知盲区与局限 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | `bounds.lossless_reciprocal_3port` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 3 端口、无源、互易、理想无耗或显式 `min_eigenmode_sigma` | Wilkinson/Gysel 功分器须声明 `internal_absorptive_elements: true`（返回 `OUT_OF_SCOPE`） |
| B2 | `bounds.bode_fano_canonical` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 无源、无耗 LTI 匹配、4 类 RC/RL 标准负载值 | 复杂多谐振 `.s1p` 请改用 B3 |
| B3 | `bounds.nevanlinna_pick` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 解析负载走 Pick；离散 `.s1p` 走 Helton (1981) 直接 `jω` + Nehari SVD | 5 项 `OUT_OF_SCOPE` 守卫（非无源、全反射奇点、带外外推、欠采样、非无源 LTI） |
| B4 | `bounds.chu_harrington` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | `ground_plane_mode`、`min_radiation_efficiency`、`ka <= 1.0` | 默认双模下界；无匹配用精确 RLC 根，多阶匹配用 Bode-Fano 上限 |
| B5 | `bounds.active_two_port` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 小信号线性、2 端口单级偏置 `.s2p` | `μ > 1` 充要判定；无奇点共轭 Mason `U`；`K < 1` 时 `MAG` 返回 `NaN` |
| B6 | `bounds.friis_noise` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 资用功率增益 `G_a`、显式 `physical_temp_k` | 支持低温无源损耗精确热辐射折算 |
| B7 | `bounds.cohn_filter_loss` | `core_rf` | `IDEAL_BENCHMARK` | `Tier 3` | SymPy 已证 | 窄带 `FBW <= 15%`、均匀 `Q_u`、`FBW * Q_u > 1.0`、`order <= 64` | 仅 `WARN`；`FBW * Q_u <= 1.0` 返回 `OUT_OF_SCOPE`（`COHN_LOW_QU_OUT_OF_SCOPE`） |
| B8 | `bounds.foster_reactance` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | `lossless: true`、`passive_lti: true` | 有耗谐振体允许合法反常色散负斜率 |
| B9 | `bounds.rozanov_absorber` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | `metal_backed: true`、`normal_incidence: true`、显式 `mu_static` | 非正入射或透射型吸波体需推广公式 |
| B10 | `bounds.aperture_array` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | `superdirective_exempt: false`、`lattice_type` | 按最高工作频率 `λ_min` 判栅瓣间距 |
| B11 | `bounds.mimo_tarc_ecc` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/3` | SymPy 已证 | `passive: true`；纯 S 参数 ECC 需核验辐射效率 | `η_rad < 0.90` 返回 `WARN`（`LOSSY_ECC_SPARAM_INVALID`） |
| B12 | `bounds.pa_efficiency` | `core_rf` | `IDEAL_BENCHMARK` | `Tier 2/3` | SymPy 已证 | 显式 `pa_mode` 与谐波端接条件 | 零膝点电压理想傅里叶电流模天花板 |
| B13 | `bounds.noise_circles_match` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 2 端口小信号、`.s2p` 含噪声块或显式 `(Fmin, Γ_opt, Rn)` | 严格拦截 `target_nf_db < Fmin` |
| B14 | `bounds.stability_circles` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 2 端口小信号 `.s2p` | 外部二端口不能替代多级内部环路稳定性 |
| B15 | `bounds.skin_effect_loss` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2/3` | SymPy 已证 | 无源互连、显式 `freq`, `length`, `er_eff`, `tan_delta`, `max_loss_db` | 介质损耗 + 趋肤深度 + Hammerstad-Jensen 粗糙度修正 |
| B16 | `bounds.harmonic_filter_order` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 显式 `prototype`、`ws_ratio`、纹波与阻带衰减 | Butterworth / Chebyshev / Elliptic 与 `scipy.signal` 精确对齐 |
| B17 | `bounds.link_budget_shannon` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 自由空间视距（LOS）、带宽与热噪声底 | 不含多径衰落与 MIMO 空间复用增益 |
| B18 | `bounds.coupled_line_directivity` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 无源 4 端口定向耦合器、显式 `coupling_db` | 严格下界 `IL_thru >= -10*log10(1 - 10^(-C/10))` |
| B19 | `bounds.balun_phase_amp_balance` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 显式幅度不平衡（dB）与相位不平衡（deg） | 精确解析巴伦共模抑制比（CMRR）天花板 |
| B20 | `bounds.waveguide_cutoff_mode` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 矩形/圆形波导尺寸与工作频率 | 检验严格单模区间 `fc1 < f < fc2` |
| B21 | `bounds.microstrip_dispersion_mode` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 介质板厚、介电常数与线宽 | 守卫横向谐振与 `TE1` 表面波截止频率 |
| B22 | `bounds.phase_noise_leeson_jitter` | `rf_system` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 载频、有载 `Q`、噪声系数、功率与积分频偏 | Leeson 单边带相噪底与 RMS 相位抖动下限 |
| B23 | `bounds.iip3_sfdr_cascade` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 各级增益/IIP3 与噪声底/带宽 | 级联线性度与双音 SFDR 上限 |
| B24 | `bounds.radar_range_equation` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 单站自由空间雷达参数（RCS、增益、功率、距离） | 严格 `R^-4` 衰减，不含大气吸收与杂波 |
| B25 | `bounds.mimo_capacity_svd` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 信道矩阵 `H` 或 `(Nt, Nr, SNR)` | Foschini-Telatar 精确 SVD 容量及 Jensen 上界 |
| B26 | `bounds.q_factor_resonator_cavity` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 金属谐振腔尺寸与电导率 | 矩形 `TE101` / 圆柱 `TM010` 理想空腔 `Q_u` 上限（不含粗糙度折减） |
| B27 | `bounds.power_handling_breakdown` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 同轴或波导截面尺寸与击穿场强 `E_bd` | 同轴最优 `b/a = sqrt(e)`（30 Ω）峰值功率极值 |
| B28 | `bounds.thermal_noise_adc_enob` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 采样频率/信号频点、孔径抖动与量化位数 | Walden 孔径抖动与量化噪声合并 `ENOB` 天花板 |
| B29 | `bounds.multisection_transformer` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 源/负载阻抗、节数 `N`、原型（Chebyshev/Binomial） | Pozar §5.5–§5.6 多节四分之一波长变换器最大相对带宽 |
| B30 | `bounds.coax_te11_cutoff` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 内外半径 `a < b`、`εr`、最高工作频率 | 精确 Bessel 特征根 `TE11` 高次模截止频率 |
| B31 | `bounds.waveguide_wall_loss` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 矩形波导尺寸、电导率、长度与频率 `> fc` | Pozar §3.3 `TE10` 管壁损耗下界（不含法兰/粗糙度附加损耗） |
| B32 | `bounds.diff_skew_mode_conversion` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 频率、对内时延偏斜 `Δt` 与插损 `S21` | 守恒关系 `|SDD21|^2 + |SCD21|^2 = |S21|^2` |
| B33 | `bounds.bondwire_via_inductance` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 结构类型、长度/直径（bondwire 需 `l/d >= 4`）与频率 | Rosa/Grover 键合线与 Goldfarb-Pucel 过孔串联电感反射界 |
| B34 | `bounds.antenna_far_field_distance` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 频率、天线口径 `D` 与暗室测试距离 `R` | Balanis §2.2.4 Fraunhofer `2D²/λ`（相位锥度 ≤ 22.5°） |
| B35 | `bounds.doherty_backoff_efficiency` | `core_rf` | `IDEAL_BENCHMARK` | `Tier 2/3` | SymPy 已证 | 输出回退 `OBO` 与峰值回退点 | Raab (1987) 理想 Doherty 与 Class-B 回退效率对比 |
| B36 | `bounds.pa_thermal_junction` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | `Pout`、`PAE`、热阻 `Rth`、环境温度与占空比 | 严格能量守恒 `Pdiss = Pdc - Pout + Pin` 推算结温 |
| B37 | `bounds.image_rejection_irr` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 正交 I/Q 幅度失配与相位失配 | Razavi §4.2.3 精确镜像抑制比上限 |
| B38 | `bounds.thermal_mds_sensitivity` | `rf_system` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 噪声带宽、接收 NF、最小 SNR 与温度 | `kTB + NF + SNRmin` 热噪声底灵敏度下限 |
| B39 | `bounds.evm_snr_phase_noise` | `rf_system` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 链路 SNR 与 LO RMS 相位抖动 | AWGN + 残余相位噪声联合 RMS EVM 下限 |
| B40 | `bounds.p1db_iip3_cubic_relation` | `rf_system` | `IDEAL_BENCHMARK` | `Tier 3` | SymPy 已证 | 无记忆三次压缩非线性假设 | `IIP3 - IP1dB ≈ 9.636 dB` 理想基准（仅 `WARN`） |
| B41 | `bounds.multiport_power_feasibility` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | 代数能量守恒 / 单测已证 | 无源多端口器件、显式合法端口索引与有限 `tol >= 0` | 检查同输入端口下界功率和 `sum \|S_ij\|^2 <= 1 + tol`（不含内部损耗分布模型） |

---

## 表 2：取证、夹具、SI/PI、PDN 与 `.rfpack.zip` 模块保真度矩阵

| 模块 ID | 验证等级 | 裁决层级 | 强制前置前提 | 已知盲区与局限 |
| :--- | :--- | :--- | :--- | :--- |
| `checks.forensics.passivity` | `AXIOM_VERIFIED` | `Tier 1` | 无源声明；区分 `em_simulation` / `vna_measurement` | 2×2 闭式 SVD 快路径 + N 端口批量 Frickey/Kurokawa 重归一化 + `PQMi` |
| `checks.forensics.reciprocity` | `AXIOM_VERIFIED` | `Tier 1` | 互易声明；严格使用非共轭 `.T`；尊重 `measured_mask` | 单向测量缺省 `S12` 时返回 `OUT_OF_SCOPE`；VNA 档 `RQMi >= 99.0%` |
| `checks.causality` | `PROXY_HEURISTIC` | `WARN/FAIL` | 足够宽的测量带宽（含 `f=0` 安全过滤） | 一级 Triverio 5 阶 Cheby-I FDR + 降采样最差单通道 LHP VF 复核 |
| `checks.undersampling` | `PROXY_HEURISTIC` | `WARN/FAIL` | 单调递增频点 | Nyquist + 中位时延去趋势 + 封顶 AAA 间隙与箭头矩阵极点 FWHM |
| `checks.tdr` | `PROXY_HEURISTIC` | `WARN` | `>= 8` 个有限递增频点 | 支持非 DC 截断抗伪影重建（Blackman-Harris 窗 + C1 外推） |
| `checks.arbitration` | `AXIOM_VERIFIED` | `FAIL` | 主/次求解器存在重叠频段 | IEEE 1597.1 FSV + `K >= 3` 共识仲裁 + ±10 ps / 180° 标定；默认严格，含深陷波诊断遥测与可选 `--mag-floor-db`（`<= 0 dB`） |
| `checks.fixture.*` | `AXIOM_VERIFIED` | `Tier 1/2` | 源数据只读，`>= 8` 升序频点 | `fixture` CLI / `rf_audit_fixture` MCP 覆盖 `2x-thru` / `1x-reflect` / `4n` / `deembed`；12-term 含 TRL 奇点告警 |
| `checks.si_pi_channel` | `PROXY_HEURISTIC` | `Tier 1/2` | 覆盖 Nyquist 的 `.s2p`/`.s4p`/`.subckt` | **简化解析 COM/ERL 近似**（非完整 IEEE 802.3ck/dj 认证仿真器）；带外诚实 `OUT_OF_SCOPE` |
| `checks.pdn_signoff` | `AXIOM_VERIFIED` | `Tier 1/2` | 真实 1/2 端口无源 PDN Touchstone 文件 | 宽带目标阻抗与反谐振峰核验；非无源硬返 `exit_code == 2` |
| `checks.uncertainty` | `CONDITIONAL_THEOREM` | `Tier 2` | 确定性种子与完整误差分量 | GUM JCGM 100/101/102 复数 MC、EURAMET cg-12、OTA 与联合角点良率 |
| `services.feasibility` | `AXIOM_VERIFIED` | `Derived` | 4 条独立经典单极限 | 逐规则独立评估 4 条解析极限与放宽建议（`bode_fano_canonical`、`chu_harrington`、`cohn_filter_loss`、`friis_noise`），不宣称 4D 耦合多胞体证明 |
| `bounds.array_scan` | `AXIOM_VERIFIED` | `Tier 1/2` | 无源 N 端口阵列 `.sNp` 与单元坐标 | 计算有源反射系数 ARC、扫描角 TARC、盲点及逆功率风险；不含互耦辐射方向图畸变 |
| `bounds.ndf_loop_stability` | `AXIOM_VERIFIED` | `Tier 1/2` | 单调递增频点与开环返回比/环路矩阵/NDF | 分支割线无关 Cauchy 绕数 + 欠采样 `OUT_OF_SCOPE`；假设开环内部极点稳定（`P = 0`） |
| `checks.large_signal_forensics` | `AXIOM_VERIFIED` | `Tier 1/2` | 只读 `.xnp` 或 Load-Pull（`.lp`/`.csv`/`.tsv`/`.json`） | 能量守恒、`PAE`/漏极效率、`\|Gamma_L\| <= 1`、小信号 `X^(S)` 与热结温 SOA；不拟合非线性模型 |
| `services.self_test` (6 Controls) | `AXIOM_VERIFIED` | `Gate` | 无需外部样本 | 覆盖无源虚增、反对称非互易、合法直通、三端口幻想、隐蔽陷波与因果 RC |
