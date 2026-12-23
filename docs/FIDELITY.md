# 验证保真度、适用域与已知盲区说明书（FIDELITY, v1.6.0 / Workbench v2.0.0 · Loop Bench v4.0）

借鉴开源硬件 CI 标杆项目 `LabWired` 的透明工程哲学，本文档如实披露 `rfauto-contract` 中 **40 条 `RF-Bounds` 规则（`30 core_rf` + `10 rf_system`）+ 27 条动态 Pareto 权衡曲线 + 26 项插件指标 + 取证/TDR/仲裁/统计良率模块**的验证等级、硬前提假设与已知盲区。核心信条：**宁可诚实返回 `OUT_OF_SCOPE`，绝不制造一起冤假错案。**

---

## 验证等级定义

- **`AXIOM_VERIFIED`**：基于能量守恒、复变函数或线性网络精确代数推导，已通过符号检验 + 数值夹逼 + 语料库零误杀回归。
- **`CONDITIONAL_THEOREM`**：基于经典物理定理，仅在契约显式声明满足全部前置假设时生效；缺少假设一律返回 `OUT_OF_SCOPE`。
- **`PROXY_HEURISTIC`**：带限离散数据下不存在唯一精确解析解，采用经工程校准的数值代理检验，默认偏向提醒而非阻断。
- **`IDEAL_BENCHMARK`**：经典窄带或理想模型参考天花板，仅作 `WARN` 提示。

---

## 规则保真度矩阵（B1–B40）

| 规则 ID | 验证等级 | 裁决层级 | 强制前置前提 | 已知盲区与局限 |
| :--- | :--- | :--- | :--- | :--- |
| `bounds.lossless_reciprocal_3port` (B1) | `AXIOM_VERIFIED` | `Tier 1` | 3 端口、无源、互易、理想无耗或显式 `min_eigenmode_sigma` | Wilkinson/Gysel 功分器须声明 `internal_absorptive_elements: true`（返回 `OUT_OF_SCOPE`） |
| `bounds.bode_fano_canonical` (B2) | `CONDITIONAL_THEOREM` | `Tier 1/2` | 无源、无耗 LTI 匹配、4 类 RC/RL 标准负载值 | 复杂多谐振 `.s1p` 请改用 B3 |
| `bounds.nevanlinna_pick` (B3) | `AXIOM_VERIFIED` | `Tier 1/2` | 解析负载走 Pick；离散 `.s1p` 走 **Helton (1981) 直接 `jω` + Nehari SVD** | 硬编码 5 项 `OUT_OF_SCOPE` 守卫（非无源、全反射奇点、带外外推、欠采样、非无源 LTI） |
| `bounds.chu_harrington` (B4) | `CONDITIONAL_THEOREM` | `Tier 2` | `ground_plane_mode`、`min_radiation_efficiency`、`ka <= 1.0` | 默认双模下界；无匹配用精确 RLC 根，多阶匹配用 Bode-Fano 上限 |
| `bounds.active_two_port` (B5) | `AXIOM_VERIFIED` | `Tier 1` | 小信号线性、2 端口单级偏置 `.s2p` | `μ > 1` 充要判定；无奇点共轭 Mason `U`；`K < 1` 时 `MAG` 诚实返回 `NaN` |
| `bounds.friis_noise` (B6) | `CONDITIONAL_THEOREM` | `Tier 1/2` | 资用功率增益 `G_a`、显式 `physical_temp_k` | 支持低温无源损耗精确热辐射折算 |
| `bounds.cohn_filter_loss` (B7) | `IDEAL_BENCHMARK` | `Tier 3` | 窄带 `FBW <= 15%`、均匀 `Q_u` | 仅 `WARN`，永不判失败 |
| `bounds.foster_reactance` (B8) | `AXIOM_VERIFIED` | `Tier 1` | `lossless: true`、`passive_lti: true` | 有耗谐振体允许合法反常色散负斜率 |
| `bounds.rozanov_absorber` (B9) | `CONDITIONAL_THEOREM` | `Tier 1/2` | `metal_backed: true`、`normal_incidence: true`、显式 `mu_static` | 非正入射或透射型吸波体需推广公式 |
| `bounds.aperture_array` (B10) | `CONDITIONAL_THEOREM` | `Tier 2` | `superdirective_exempt: false`、`lattice_type` | 按最高工作频率 `λ_min` 判栅瓣间距 |
| `bounds.mimo_tarc_ecc` (B11) | `AXIOM_VERIFIED` | `Tier 1/3` | `passive: true`；纯 S 参数 ECC 需核验辐射效率 | `η_rad < 0.90` 返回 `WARN`（`LOSSY_ECC_SPARAM_INVALID`） |
| `bounds.pa_efficiency` (B12) | `IDEAL_BENCHMARK` | `Tier 2/3` | 显式 `pa_mode` 与谐波端接条件 | 零膝点电压理想傅里叶电流模天花板 |
| `bounds.noise_circles_match` (B13) | `AXIOM_VERIFIED` | `Tier 1` | 2 端口小信号、`.s2p` 含噪声块或显式 `(Fmin, Γ_opt, Rn)` | 严格拦截 `target_nf_db < Fmin`；已用真实 NXP BFU520 验证 |
| `bounds.stability_circles` (B14) | `AXIOM_VERIFIED` | `Tier 1/2` | 2 端口小信号 `.s2p` | 输出源/载稳定圆与 `μ/μ'`；外部二端口不能替代多级内部环路稳定性 |
| `bounds.skin_effect_loss` (B15) | `CONDITIONAL_THEOREM` | `Tier 2/3` | 无源互连、显式 `freq`, `length`, `er_eff`, `tan_delta`, `max_loss_db` | 介质损耗 + 趋肤深度 + Hammerstad-Jensen 粗糙度修正；含导体宽度时降级为 Tier 3 |
| `bounds.harmonic_filter_order` (B16) | `AXIOM_VERIFIED` | `Tier 1` | 显式 `prototype`、`ws_ratio`、纹波与阻带衰减 | Butterworth / Chebyshev / Elliptic 与 `scipy.signal.buttord/cheb1ord/ellipord` 精确对齐 |
| `bounds.link_budget_shannon` (B17) | `AXIOM_VERIFIED` | `Tier 1` | 自由空间视距（LOS）、带宽与热噪声底 | 不含多径衰落与 MIMO 空间复用增益 |
| `bounds.coupled_line_directivity` (B18) | `AXIOM_VERIFIED` | `Tier 1` | 无源 4 端口定向耦合器、显式 `coupling_db` | 严格下界 `IL_thru >= -10*log10(1 - 10^(-C/10))` |
| `bounds.balun_phase_amp_balance` (B19) | `AXIOM_VERIFIED` | `Tier 1` | 显式幅度不平衡（dB）与相位不平衡（deg） | 精确解析巴伦共模抑制比（CMRR）天花板 |
| `bounds.waveguide_cutoff_mode` (B20) | `AXIOM_VERIFIED` | `Tier 1` | 矩形/圆形波导尺寸与工作频率 | 依赖 `scipy.special.jn_zeros`/`jnp_zeros`；检验严格单模区间 `fc1 < f < fc2` |
| `bounds.microstrip_dispersion_mode` (B21) | `CONDITIONAL_THEOREM` | `Tier 2` | 介质板厚、介电常数与线宽 | Hammerstad-Jensen 色散；守卫横向谐振与 `TE1` 表面波截止频率 |
| `bounds.phase_noise_leeson_jitter` (B22) | `CONDITIONAL_THEOREM` | `Tier 1/2` | 载频、有载 `Q`、噪声系数、功率与积分频偏 | Leeson 单边带相噪底与 RMS 相位抖动下限 |
| `bounds.iip3_sfdr_cascade` (B23) | `AXIOM_VERIFIED` | `Tier 1/2` | 各级增益/IIP3 与噪声底/带宽 | 级联线性度与双音 SFDR 上限 |
| `bounds.radar_range_equation` (B24) | `AXIOM_VERIFIED` | `Tier 1` | 单站自由空间雷达参数（RCS、增益、功率、距离） | 严格 `R^-4` 衰减，不含大气吸收与杂波 |
| `bounds.mimo_capacity_svd` (B25) | `AXIOM_VERIFIED` | `Tier 1` | 信道矩阵 `H` 或 `(Nt, Nr, SNR)` | Foschini-Telatar 精确 SVD 容量及 Jensen 上界 |
| `bounds.q_factor_resonator_cavity` (B26) | `CONDITIONAL_THEOREM` | `Tier 2` | 金属谐振腔尺寸与电导率 | 矩形 `TE101` / 圆柱 `TM010` 理想空腔 `Q_u` 上限（不含表面粗糙度折减） |
| `bounds.power_handling_breakdown` (B27) | `CONDITIONAL_THEOREM` | `Tier 1/2` | 同轴或波导截面尺寸与击穿场强 `E_bd` | 同轴最优 `b/a = e^(1/2)`（30 Ω）峰值功率极值已由 SymPy 符号验证 |
| `bounds.thermal_noise_adc_enob` (B28) | `AXIOM_VERIFIED` | `Tier 1` | 采样频率/信号频点、孔径抖动与量化位数 | Walden 孔径抖动与量化噪声合并 `ENOB` 天花板 |
| `bounds.multisection_transformer` (B29) | `AXIOM_VERIFIED` | `Tier 1/2` | 源/负载阻抗、节数 `N`、原型（Chebyshev/Binomial） | Pozar §5.5–§5.6 精确多节四分之一波长变换器最大相对带宽 |
| `bounds.coax_te11_cutoff` (B30) | `AXIOM_VERIFIED` | `Tier 1` | 内外半径 `a < b`、`εr`、最高工作频率 | 精确 Bessel 特征根 `TE11` 高次模截止频率 |
| `bounds.waveguide_wall_loss` (B31) | `CONDITIONAL_THEOREM` | `Tier 2` | 矩形波导尺寸、电导率、长度与频率 `> fc` | Pozar §3.3 `TE10` 管壁损耗下界（不含法兰/粗糙度附加损耗） |
| `bounds.diff_skew_mode_conversion` (B32) | `AXIOM_VERIFIED` | `Tier 1` | 频率、对内时延偏斜 `Δt` 与插损 `S21` | 守恒关系 `|SDD21|^2 + |SCD21|^2 = |S21|^2` |
| `bounds.bondwire_via_inductance` (B33) | `CONDITIONAL_THEOREM` | `Tier 2` | 结构类型、长度/直径（bondwire 需 `l/d >= 4`）与频率 | Rosa/Grover 键合线与 Goldfarb-Pucel 过孔串联电感反射界 |
| `bounds.antenna_far_field_distance` (B34) | `AXIOM_VERIFIED` | `Tier 1` | 频率、天线口径 `D` 与暗室测试距离 `R` | Balanis §2.2.4 Fraunhofer `2D²/λ`（相位锥度 ≤ 22.5°） |
| `bounds.doherty_backoff_efficiency` (B35) | `IDEAL_BENCHMARK` | `Tier 2/3` | 输出回退 `OBO` 与峰值回退点 | Raab (1987) 理想 Doherty 与 Class-B 回退效率对比 |
| `bounds.pa_thermal_junction` (B36) | `AXIOM_VERIFIED` | `Tier 1/2` | `Pout`、`PAE`、热阻 `Rth`、环境温度与占空比 | 严格能量守恒 `Pdiss = Pdc - Pout + Pin` 推算结温 |
| `bounds.image_rejection_irr` (B37) | `AXIOM_VERIFIED` | `Tier 1` | 正交 I/Q 幅度失配与相位失配 | Razavi §4.2.3 精确镜像抑制比上限 |
| `bounds.thermal_mds_sensitivity` (B38) | `AXIOM_VERIFIED` | `Tier 1` | 噪声带宽、接收 NF、最小 SNR 与温度 | `kTB + NF + SNRmin` 热噪声底灵敏度下限 |
| `bounds.evm_snr_phase_noise` (B39) | `CONDITIONAL_THEOREM` | `Tier 1/2` | 链路 SNR 与 LO RMS 相位抖动 | AWGN + 残余相位噪声联合 RMS EVM 下限 |
| `bounds.p1db_iip3_cubic_relation` (B40) | `IDEAL_BENCHMARK` | `Tier 3` | 无记忆三次压缩非线性假设 | `IIP3 - IP1dB ≈ 9.636 dB` 理想基准（仅 `WARN`） |
| `checks.forensics.passivity` | `AXIOM_VERIFIED` | `Tier 1` | 无源声明；区分 `em_simulation` / `vna_measurement` | 3D 批量化 Frickey/Kurokawa 功率波重归一化 + `PQMi` |
| `checks.forensics.reciprocity` | `AXIOM_VERIFIED` | `Tier 1` | 互易声明；严格使用非共轭 `.T`；尊重 `measured_mask` | 单向测量缺省 `S12` 时返回 `OUT_OF_SCOPE`；VNA 档 `RQMi >= 99.0%` |
| `checks.causality` | `PROXY_HEURISTIC` | `WARN/FAIL` | 足够宽的测量带宽（含 `f=0` 安全过滤） | 一级 Triverio 5 阶 Cheby-I FDR + 降采样最差单通道 LHP VF 复核 |
| `checks.undersampling` | `PROXY_HEURISTIC` | `WARN/FAIL` | 单调递增频点 | Nyquist + 中位时延去趋势 + 封顶 AAA 间隙与箭头矩阵极点 FWHM |
| `checks.tdr` | `PROXY_HEURISTIC` | `WARN` | `>= 8` 个有限递增频点 | Kaiser(β=6) 加窗厄米 IRFFT；提供阻抗极值与负时间前驱能量比 |
| `checks.arbitration` | `AXIOM_VERIFIED` | `FAIL` | 主/次求解器存在重叠频段 | 功率波重归一化 → ±10 ps 微移与 180° 翻转标定 → 误差与频偏裁决 |
| `services.self_test` (6 Controls) | `AXIOM_VERIFIED` | `Gate` | 无需外部样本 | 覆盖无源虚增、反对称非互易、合法直通、三端口幻想、隐蔽陷波与因果 RC |
| `bounds.hannan_element_gain_limit` (B41) | `CONDITIONAL_BOUND` | `Tier-2` | 大型均匀周期阵列、无栅瓣、$|\theta| < 90^\circ$ | 有限小阵列边缘绕射单元可略超无限阵列极限 |
| `bounds.wheeler_grating_lobe_scan_limit` (B42) | `CONDITIONAL_BOUND` | `Tier-2` | 均匀矩形/三角周期晶格、指定 $f_{\max}, \theta_{\max}$ | 非周期/稀疏阵列可打破规则晶格栅瓣约束 |
| `bounds.array_scan_blindness_floquet` (B43) | `CONDITIONAL_BOUND` | `Tier-2` | 接地均匀介质基板 ($\varepsilon_r > 1$) $\text{TM}_0$ 表面波 | 未覆盖多层介质、金属围墙或 EBG 抑制结构 |
| `bounds.mimo_ecc_3d_pattern` (B44) | `HARD_VIOLATION` / `CONDITIONAL_BOUND` | `Tier-1/2` | 3D 远场方向图积分或标量 ECC | Cauchy-Schwarz $\rho_e \notin [0,1]$ 硬拦截；仅由 S 参数近似不含损耗与方向图相位 |
| `bounds.mimo_meg_trp_conservation` (B45) | `HARD_VIOLATION` | `Tier-1` | 无源天线 $\text{TRP} \le P_{\text{in}}$ ($\eta_{\text{rad}} \le 1$) | 有源集成阵列须关闭无源前提；MEG 假设均匀各向同性散射场 |
| `bounds.ruze_surface_error_loss` (B46) | `CONDITIONAL_BOUND` | `Tier-2` | 不相关高斯随机表面 RMS 误差 | 相关系统性变形（如重力下垂）不满足 Ruze 指数衰减假设 |
| `checks.fixture.*` (1x-Reflect / 4N / 12-term) | `HARD_VIOLATION` / `CONDITIONAL_BOUND` | `Tier-1/2` | 源数据只读，严格 $\ge 8$ 升序频点 | TRL 线长相移接近 $0^\circ/180^\circ$ 时诚实告警奇异频点，永不静默钳制无源性 |
| `bounds.pa_finite_knee_class_f_e_j` (B47) | `HARD_VIOLATION` / `CONDITIONAL_BOUND` | `Tier-1/2` | 有限拐点 $V_k/V_{dd} \in [0, 1)$ 与谐波控制阶数 | 声称 $\eta > 100\%$ 硬返 `HARD_VIOLATION`；未计入寄生电容软开关损耗 |
| `bounds.chireix_outphasing_efficiency` (B48) | `CONDITIONAL_BOUND` | `Tier-2` | 等包络双支路异相合成与补偿角 $\theta_c$ | 支路隔离度不足或非理想合路器损耗会进一步降低实测效率 |
| `bounds.hajimiri_lee_isf_phase_noise` (B49) | `CONDITIONAL_BOUND` | `Tier-2` | LTV ISF 模型与谐振电荷 $q_{\max}$ | 大信号强非线性压摆率突变需结合 HB/PSS 精细核验 |
| `bounds.pll_integrated_jitter_bound` (B50) | `CONDITIONAL_BOUND` | `Tier-2` | 一阶环路分段噪声模型 | 杂散、电源抑制与二/三阶阻尼峰可抬高积分抖动 |
| `bounds.radar_isac_range_doppler_crlb` (B51) | `CONDITIONAL_BOUND` | `Tier-2` | 平坦谱 AWGN 单目标 | 低 SNR 门限区存在模糊函数旁瓣偏离 CRLB |
| `bounds.isac_angle_sensing_comm_tradeoff` (B52) | `CONDITIONAL_BOUND` | `Tier-2` | 窄带 ULA AWGN 与功率分配 $\alpha$ | 未计入多径相干源与互耦阵元方向图畸变 |
| `checks.xparam.*` / `checks.loadpull.*` | `HARD_VIOLATION` | `Tier-1` | 源 `.xnp`/`.lp` 只读且计算 `source_sha256` | 多谐波能量不守恒、$\text{PAE}>100\%$ 或被动调谐器 $|\Gamma_L|>1$ 硬返 `exit_code == 2` |
| `feasibility.formal_unsat_core` (`formal_proof.json`) | `HARD_VIOLATION` / `SPEC_ASSERTION` | `Tier-1/2` | 可选 `[smt]` `z3-solver` (MIT) 或 SymPy/HiGHS 回退 | `certificate_sha256` 篡改硬返 `exit_code == 2`；当前回退覆盖线性实算术约束 |
| `services.broadband_synthesis` (SRFT / Brune–Darlington) | `AXIOM_VERIFIED` | `Derived` | Hurwitz 稳定 + 正实性 + Feldtkeller 分解 | 全频段核验 $|S_{11}|^2 + |S_{21}|^2 \le 1 + 10^{-10}$；未包含寄生与版图损耗 |
| `checks.uncertainty` (JCGM 102 / cg-12 / OTA / Joint MC) | `CONDITIONAL_BOUND` | `Tier-2` | 确定性种子与完整误差分量 | 缺关键项诚实报 `OUT_OF_SCOPE`；强非线性边界下以 MC 覆盖区间为准 |
| `bounds.emc_radiated_emission_dipole` (B53) | `CONDITIONAL_BOUND` | `Tier-1/2` | 电小环/短偶极远场条件与用户限值 `limit_dbuv_m` | 不含受版权限值表；近场与复杂机箱谐振需全波复核 |
| `bounds.emc_conducted_lisn_emission` (B54) | `CONDITIONAL_BOUND` | `Tier-1/2` | 已知 LISN 阻抗与用户限值 `limit_dbuv` | 被动滤波器负插损硬报 `exit_code == 2`；未含共/差模耦合转换 |
| `bounds.emc_common_mode_cable_current` (B55) | `CONDITIONAL_BOUND` | `Tier-1/2` | 线缆长度、测试距离与用户辐射限值 | 假设电短/最坏相干辐射；长线驻波包络以实测扫描为准 |
| `bounds.emc_aperture_slot_shielding` (B56) | `CONDITIONAL_BOUND` | `Tier-1/2` | 单面开孔最大尺寸与可选板厚/孔数 | $l_{\max} \ge \lambda/2$ 诚实判 `SE = 0 dB`；不覆盖垫片接触老化 |
| `bounds.esd_metallic_enclosure_se` (B57) | `HARD_VIOLATION` / `CONDITIONAL_BOUND` | `Tier-1/2` | 良导体平面波 Schelkunoff `R + A + B` | 非物理负电导/厚度/磁导率硬报 `exit_code == 2`；未计接缝与开孔泄漏 |
| `rfpack.multiphysics_stress` / `rfpack.multipactor_margin` | `HARD_VIOLATION` / `SPEC_ASSERTION` | `Tier-1/2` | §15.1 `multiphysics_stress.json` / `multipactor_margin.json` | 击穿（`margin_db < 0`）、非有限数或绝对零度以下硬返 `exit_code == 2`；超屈服/超 Ruze/`< 6 dB` 返 `FAIL` |
| `bounds.quantum_purcell_t1_limit` (B58) | `CONDITIONAL_BOUND` | `Tier-1/2` | 单模色散耦合与过滤因子 $F_P \ge 1$ | 未计多模杂散谐振与介电 TLS 并联损耗 |
| `bounds.quantum_dispersive_chi_bound` (B59) | `CONDITIONAL_BOUND` | `Tier-1/2` | 弱非谐 Transmon $|g/\Delta| < 0.2$ | 超出色散区时诚实标 `WARN`，须采用完整 Jaynes-Cummings 对角化 |
| `bounds.quantum_critical_photon_ncrit` (B60) | `CONDITIONAL_BOUND` | `Tier-1/2` | QND 色散读出腔平均光子数 $\bar{n}$ | $\bar{n} > n_{\text{crit}}$ 破坏色散线性近似 |
| `bounds.quantum_caves_noise_limit` (B61) | `HARD_VIOLATION` | `Tier-1` | 相位无关线性放大器 $G \ge 1$ | 低于 Caves 量子下界硬返 `exit_code == 2`；显式 `phase_sensitive=True` 诚实 `OUT_OF_SCOPE` |
| `bounds.cryo_readout_power_budget` (B62) | `CONDITIONAL_BOUND` | `Tier-1/2` | 稀释制冷机各级热化衰减器与冷量上限 | 负功率或非正冷量硬返 `exit_code == 2`；未计瞬态脉冲发热峰值 |
| `rfpack.quantum_epr` / `rfpack.pdn_signoff` | `HARD_VIOLATION` / `SPEC_ASSERTION` | `Tier-1/2` | §15.1 `quantum_epr.json` / 3D Q3D-IR-Drop `pdn_signoff.json` | 负 EPR/Foster 列和 $>1$/非有限/负阻抗或压降硬返 `exit_code == 2`；超目标返 `FAIL` |
