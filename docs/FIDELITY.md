# 验证保真度、适用域与已知盲区说明书（FIDELITY, v3.0.0rc1 / Loop Bench v5.x）

借鉴开源硬件 CI 标杆项目的透明工程哲学，本文档如实披露 `rfauto-contract` 中全部 **62 条 `RF-Bounds` 规则（`52 core_rf` + `10 rf_system`）+ 27 条动态 Pareto 权衡曲线 + 26 项插件指标 + 取证/TDR/仲裁/统计良率/多物理场/量子签核模块**的验证等级、裁决层级、SymPy 符号证明覆盖、强制前置假设与已知盲区。核心信条：**宁可诚实返回 `OUT_OF_SCOPE`，绝不制造一起冤假错案。**

---

## 验证等级定义

- **`AXIOM_VERIFIED`**：基于能量守恒、复变函数、量子力学或线性网络精确代数推导，已通过 SymPy 符号证明 + 数值夹逼 + 语料库零误杀回归。
- **`CONDITIONAL_THEOREM`**：基于经典物理定理，仅在契约显式声明满足全部前置假设时生效；缺少假设一律返回 `OUT_OF_SCOPE`。
- **`PROXY_HEURISTIC`**：带限离散数据下不存在唯一精确解析解，采用经工程校准的数值代理检验，默认偏向提醒而非阻断。
- **`IDEAL_BENCHMARK`**：经典窄带或理想模型参考天花板，仅作 `WARN` 提示。

---

## 表 1：规则保真度矩阵（B1–B62，SymPy 62/62 已证）

| 编号 | 规则 ID | 包归属 | 验证等级 | 裁决层级 | SymPy 证明 | 强制前置前提 | 已知盲区与局限 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | `bounds.lossless_reciprocal_3port` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 3 端口、无源、互易、理想无耗或显式 `min_eigenmode_sigma` | Wilkinson/Gysel 功分器须声明 `internal_absorptive_elements: true`（返回 `OUT_OF_SCOPE`） |
| B2 | `bounds.bode_fano_canonical` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 无源、无耗 LTI 匹配、4 类 RC/RL 标准负载值 | 复杂多谐振 `.s1p` 请改用 B3 |
| B3 | `bounds.nevanlinna_pick` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 解析负载走 Pick；离散 `.s1p` 走 Helton (1981) 直接 `jω` + Nehari SVD | 5 项 `OUT_OF_SCOPE` 守卫（非无源、全反射奇点、带外外推、欠采样、非无源 LTI） |
| B4 | `bounds.chu_harrington` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | `ground_plane_mode`、`min_radiation_efficiency`、`ka <= 1.0` | 默认双模下界；无匹配用精确 RLC 根，多阶匹配用 Bode-Fano 上限 |
| B5 | `bounds.active_two_port` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 小信号线性、2 端口单级偏置 `.s2p` | `μ > 1` 充要判定；无奇点共轭 Mason `U`；`K < 1` 时 `MAG` 返回 `NaN` |
| B6 | `bounds.friis_noise` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 资用功率增益 `G_a`、显式 `physical_temp_k` | 支持低温无源损耗精确热辐射折算 |
| B7 | `bounds.cohn_filter_loss` | `core_rf` | `IDEAL_BENCHMARK` | `Tier 3` | SymPy 已证 | 窄带 `FBW <= 15%`、均匀 `Q_u` | 仅 `WARN`，永不判失败 |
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
| B41 | `bounds.hannan_element_gain_limit` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 大型均匀周期阵列、无栅瓣、`|θ| < 90°` | 有限小阵列边缘绕射单元可略超无限阵列极限 |
| B42 | `bounds.wheeler_grating_lobe_scan_limit` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 均匀矩形/三角周期晶格、指定 `f_max, θ_max` | 非周期/稀疏阵列可打破规则晶格栅瓣约束 |
| B43 | `bounds.array_scan_blindness_floquet` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 接地均匀介质基板 (`εr > 1`) `TM0` 表面波 | 未覆盖多层介质、金属围墙或 EBG 抑制结构 |
| B44 | `bounds.mimo_ecc_3d_pattern` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 3D 远场方向图积分或标量 ECC | Cauchy-Schwarz `ρ_e ∉ [0,1]` 硬拦截；S 参数近似不含方向图相位 |
| B45 | `bounds.mimo_meg_trp_conservation` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 无源天线 `TRP <= P_in` (`η_rad <= 1`) | 有源集成阵列须关闭无源前提；MEG 假设均匀各向同性散射场 |
| B46 | `bounds.ruze_surface_error_loss` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 不相关高斯随机表面 RMS 误差 | 相关系统性变形（如重力下垂）不满足 Ruze 指数衰减假设 |
| B47 | `bounds.pa_finite_knee_class_f_e_j` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 有限拐点 `Vk/Vdd ∈ [0, 1)` 与谐波控制阶数 | 声称 `η > 100%` 硬返 `exit_code == 2`；未计入寄生电容软开关损耗 |
| B48 | `bounds.chireix_outphasing_efficiency` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 等包络双支路异相合成与补偿角 `θ_c` | 支路隔离度不足或非理想合路器损耗会进一步降低实测效率 |
| B49 | `bounds.hajimiri_lee_isf_phase_noise` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | LTV ISF 模型与谐振电荷 `q_max` | 大信号强非线性压摆率突变需结合 HB/PSS 精细核验 |
| B50 | `bounds.pll_integrated_jitter_bound` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 一阶环路分段噪声模型 | 杂散、电源抑制与二/三阶阻尼峰可抬高积分抖动 |
| B51 | `bounds.radar_isac_range_doppler_crlb` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 平坦谱 AWGN 单目标 | 低 SNR 门限区存在模糊函数旁瓣偏离 CRLB |
| B52 | `bounds.isac_angle_sensing_comm_tradeoff` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 2` | SymPy 已证 | 窄带 ULA AWGN 与功率分配 `α` | 未计入多径相干源与互耦阵元方向图畸变 |
| B53 | `bounds.emc_radiated_emission_dipole` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 电小环/短偶极远场条件与用户限值 `limit_dbuv_m` | 不含受版权限值表；近场与复杂机箱谐振需全波复核 |
| B54 | `bounds.emc_conducted_lisn_emission` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 已知 LISN 阻抗与用户限值 `limit_dbuv` | 被动滤波器负插损硬报 `exit_code == 2`；未含共/差模耦合转换 |
| B55 | `bounds.emc_common_mode_cable_current` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 线缆长度、测试距离与用户辐射限值 | 假设电短/最坏相干辐射；长线驻波包络以实测扫描为准 |
| B56 | `bounds.emc_aperture_slot_shielding` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 单面开孔最大尺寸与可选板厚/孔数 | `l_max >= λ/2` 诚实判 `SE = 0 dB`；不覆盖垫片接触老化 |
| B57 | `bounds.esd_metallic_enclosure_se` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1/2` | SymPy 已证 | 良导体平面波 Schelkunoff `R + A + B` | 非物理负电导/厚度/磁导率硬报 `exit_code == 2`；未计接缝与开孔泄漏 |
| B58 | `bounds.quantum_purcell_t1_limit` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 单模色散耦合与过滤因子 `F_P >= 1` | 未计多模杂散谐振与介电 TLS 并联损耗 |
| B59 | `bounds.quantum_dispersive_chi_bound` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 弱非谐 Transmon `|g/Δ| < 0.2`，Koch Eq. 3.12 正号 | 超出色散区诚实标 `WARN`，须采用完整 Jaynes-Cummings 对角化 |
| B60 | `bounds.quantum_critical_photon_ncrit` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | QND 色散读出腔平均光子数 `n_bar` | `n_bar > n_crit` 破坏色散线性近似 |
| B61 | `bounds.quantum_caves_noise_limit` | `core_rf` | `AXIOM_VERIFIED` | `Tier 1` | SymPy 已证 | 相位无关线性放大器 `G >= 1` | 低于 Caves 下界硬返 `exit_code == 2`；显式 `phase_sensitive=True` 诚实 `OUT_OF_SCOPE` |
| B62 | `bounds.cryo_readout_power_budget` | `core_rf` | `CONDITIONAL_THEOREM` | `Tier 1/2` | SymPy 已证 | 稀释制冷机各级热化衰减器与冷量上限 | 负功率或非正冷量硬返 `exit_code == 2`；未计瞬态脉冲发热峰值 |

---

## 表 2：取证、签核与 `.rfpack.zip v3` 模块保真度矩阵

| 模块 ID | 验证等级 | 裁决层级 | 强制前置前提 | 已知盲区与局限 |
| :--- | :--- | :--- | :--- | :--- |
| `checks.forensics.passivity` | `AXIOM_VERIFIED` | `Tier 1` | 无源声明；区分 `em_simulation` / `vna_measurement` | 2×2 闭式 SVD 快路径 + N 端口批量 Frickey/Kurokawa 重归一化 + `PQMi` |
| `checks.forensics.reciprocity` | `AXIOM_VERIFIED` | `Tier 1` | 互易声明；严格使用非共轭 `.T`；尊重 `measured_mask` | 单向测量缺省 `S12` 时返回 `OUT_OF_SCOPE`；VNA 档 `RQMi >= 99.0%` |
| `checks.causality` | `PROXY_HEURISTIC` | `WARN/FAIL` | 足够宽的测量带宽（含 `f=0` 安全过滤） | 一级 Triverio 5 阶 Cheby-I FDR + 降采样最差单通道 LHP VF 复核 |
| `checks.undersampling` | `PROXY_HEURISTIC` | `WARN/FAIL` | 单调递增频点 | Nyquist + 中位时延去趋势 + 封顶 AAA 间隙与箭头矩阵极点 FWHM |
| `checks.tdr` | `PROXY_HEURISTIC` | `WARN` | `>= 8` 个有限递增频点 | 支持非 DC 截断抗伪影重建（Blackman-Harris 窗 + C1 外推） |
| `checks.arbitration` | `AXIOM_VERIFIED` | `FAIL` | 主/次求解器存在重叠频段 | IEEE 1597.1 FSV + `K >= 3` 共识仲裁 + ±10 ps / 180° 标定 |
| `checks.fixture.*` | `AXIOM_VERIFIED` | `Tier 1/2` | 源数据只读，`>= 8` 升序频点 | 2x-Thru / 1x-Reflect / 4N / 12-term；TRL `0°/180°` 奇点诚实告警 |
| `checks.xparam.*` / `checks.loadpull.*` | `AXIOM_VERIFIED` | `Tier 1` | 源 `.xnp`/`.lp` 只读且计算 `source_sha256` | 多谐波能量不守恒、`PAE > 100%` 或被动调谐器 `|Γ_L| > 1` 硬返 `exit_code == 2` |
| `checks.si_pi_channel` | `CONDITIONAL_THEOREM` | `Tier 1/2` | 覆盖 Nyquist 的 `.s2p`/`.s4p`/`.subckt` | IEEE 802.3ck/dj 112G/224G PAM4 COM + ERL + IBIS-AMI；带外诚实 `OUT_OF_SCOPE` |
| `checks.pdn_signoff` / `rfpack.pdn_signoff` | `AXIOM_VERIFIED` | `Tier 1/2` | 无源 PDN 网络或 §15.1 `pdn_signoff.json` | 兼容宽带目标阻抗、反谐振峰与 3D Q3D/DC IR-Drop；违背硬返 `exit_code == 2` |
| `checks.uncertainty` | `CONDITIONAL_THEOREM` | `Tier 2` | 确定性种子与完整误差分量 | GUM JCGM 100/101/102 复数 MC、EURAMET cg-12、OTA 与联合角点良率 |
| `feasibility.formal_unsat_core` | `AXIOM_VERIFIED` | `Tier 1/2` | 可选 `[smt]` `z3-solver` (MIT) 或 SymPy/HiGHS 回退 | `certificate_sha256` 篡改硬返 `exit_code == 2`；回退覆盖线性实算术约束 |
| `services.broadband_synthesis` | `AXIOM_VERIFIED` | `Derived` | Hurwitz 稳定 + 正实性 + Feldtkeller 分解 | SRFT / Brune–Darlington 全频段核验 `|S11|^2 + |S21|^2 <= 1 + 1e-10` |
| `rfpack.multiphysics_stress` / `rfpack.multipactor_margin` | `AXIOM_VERIFIED` | `Tier 1/2` | §15.1 `multiphysics_stress.json` / `multipactor_margin.json` | 击穿（`margin_db < 0`）、非有限或绝对零度以下硬返 `exit_code == 2` |
| `rfpack.quantum_epr` | `AXIOM_VERIFIED` | `Tier 1/2` | §15.1 `quantum_epr.json` | 负 EPR / Foster 列和 `> 1` / 非有限硬返 `exit_code == 2` |
| `services.self_test` (6 Controls) | `AXIOM_VERIFIED` | `Gate` | 无需外部样本 | 覆盖无源虚增、反对称非互易、合法直通、三端口幻想、隐蔽陷波与因果 RC |
| `rfpack.si_pi_com` / `rfpack.hil_measurement` / `rfpack.merkle_lineage` | `AXIOM_VERIFIED` | `Tier 1` | §15.1 `.rfpack.zip v3` 载荷 | 深度拦截非无源干扰源/`passivity_enforced_silently=True`/`afr_passive_ok=False`/非有限值/伪造根哈希与自环（硬返 `exit_code == 2`） |
