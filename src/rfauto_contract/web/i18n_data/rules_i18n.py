"""Bilingual rule labels & typed interactive form schemas for all 62 RF-Bounds rules."""

from __future__ import annotations

from typing import Any

RULE_LABELS: dict[str, dict[str, str]] = {
    "lossless_reciprocal_3port": {
        "zh": "无耗互易三端口不可能定理（Takagi）",
        "en": "Lossless Reciprocal 3-Port (Takagi)",
    },
    "bode_fano_canonical": {
        "zh": "经典 RC/RL 宽带匹配极限（Bode-Fano）",
        "en": "Canonical RC/RL Limit (Bode-Fano)",
    },
    "nevanlinna_pick": {
        "zh": "任意负载宽带匹配界（Helton / Pick）",
        "en": "Arbitrary Load Bound (Helton/Pick)",
    },
    "chu_harrington": {
        "zh": "电小天线 Q 与带宽极限（Chu）",
        "en": "Small Antenna Limit (Chu-McLean)",
    },
    "active_two_port": {
        "zh": "有源二端口稳定性与增益（μ / MAG）",
        "en": "Active 2-Port (mu / MAG / U)",
    },
    "friis_noise": {
        "zh": "级联噪声系数下限（Friis）",
        "en": "Cascaded Noise Floor (Friis)",
    },
    "cohn_filter_loss": {
        "zh": "窄带有限 Q 滤波器插损（Cohn）",
        "en": "Narrowband Filter Loss (Cohn)",
    },
    "foster_reactance": {
        "zh": "无耗电抗正斜率定理（Foster）",
        "en": "Foster Reactance Positive Slope",
    },
    "rozanov_absorber": {
        "zh": "吸波体厚度-带宽极限（Rozanov）",
        "en": "Absorber Thickness Limit (Rozanov)",
    },
    "aperture_array": {
        "zh": "口径增益与无栅瓣间距（相控阵）",
        "en": "Aperture Gain & Grating-Lobe Guard",
    },
    "mimo_tarc_ecc": {
        "zh": "MIMO TARC 上限与 ECC 守卫",
        "en": "MIMO TARC Ceiling & ECC Guard",
    },
    "pa_efficiency": {
        "zh": "功放理想漏极效率（Class A–F）",
        "en": "PA Drain Efficiency Ceiling",
    },
    "noise_circles_match": {
        "zh": "最小噪声匹配与等噪声圆",
        "en": "Noise Floor & Circles (Fmin/Gopt)",
    },
    "stability_circles": {
        "zh": "源/负载稳定圆与振荡风险",
        "en": "Source/Load Stability Circles",
    },
    "skin_effect_loss": {
        "zh": "高频走线趋肤与介质损耗",
        "en": "Trace Loss Floor (Skin + Diel)",
    },
    "harmonic_filter_order": {
        "zh": "滤波器最低阶数下界",
        "en": "Minimum Filter Order",
    },
    "link_budget_shannon": {
        "zh": "自由空间链路预算与香农容量",
        "en": "Link Budget & Shannon Capacity",
    },
    "coupled_line_directivity": {
        "zh": "定向耦合器直通插损守恒",
        "en": "Coupler Power Conservation",
    },
    "balun_phase_amp_balance": {
        "zh": "巴伦幅相平衡与 CMRR 极限",
        "en": "Balun Balance & CMRR Ceiling",
    },
    "waveguide_cutoff_mode": {
        "zh": "波导单模截止频率核验",
        "en": "Waveguide Single-Mode Band",
    },
    "microstrip_dispersion_mode": {
        "zh": "微带色散与高次模守卫",
        "en": "Microstrip Dispersion Guard",
    },
    "phase_noise_leeson_jitter": {
        "zh": "振荡器相位噪声（Leeson）",
        "en": "Oscillator Phase Noise (Leeson)",
    },
    "iip3_sfdr_cascade": {
        "zh": "级联 IIP3 与 SFDR 动态范围",
        "en": "Cascaded IIP3 & SFDR Bound",
    },
    "radar_range_equation": {
        "zh": "单站雷达作用距离方程",
        "en": "Monostatic Radar Range Ceiling",
    },
    "mimo_capacity_svd": {
        "zh": "MIMO 信道容量上限",
        "en": "MIMO Capacity Ceiling",
    },
    "q_factor_resonator_cavity": {
        "zh": "金属谐振腔无载 Q 上限",
        "en": "Cavity Unloaded Q Ceiling",
    },
    "power_handling_breakdown": {
        "zh": "同轴/波导击穿功率（30 Ω）",
        "en": "Coax/WG Breakdown Power (30 Ω)",
    },
    "thermal_noise_adc_enob": {
        "zh": "ADC 抖动与 ENOB 上限",
        "en": "ADC Jitter & ENOB Ceiling",
    },
    # v2.0.0 additions (B29-B40)
    "multisection_transformer": {
        "zh": "多节四分之一波长变换器带宽",
        "en": "Multisection λ/4 Transformer FBW",
    },
    "coax_te11_cutoff": {
        "zh": "同轴线 TE11 高次模截止频率",
        "en": "Coax Exact TE11 Mode Cutoff",
    },
    "waveguide_wall_loss": {
        "zh": "矩形波导 TE10 管壁衰减下界",
        "en": "Rectangular WG TE10 Wall Loss",
    },
    "diff_skew_mode_conversion": {
        "zh": "差分对时延偏斜转共模（SCD21）",
        "en": "Diff Skew to SCD21 Conversion",
    },
    "bondwire_via_inductance": {
        "zh": "键合线 / 过孔寄生电感极限",
        "en": "Bondwire / Via Inductance Limit",
    },
    "antenna_far_field_distance": {
        "zh": "天线暗室远场距离（Fraunhofer）",
        "en": "Antenna Far-Field (Fraunhofer)",
    },
    "doherty_backoff_efficiency": {
        "zh": "Doherty 功放理想回退效率",
        "en": "Doherty Back-Off Efficiency",
    },
    "pa_thermal_junction": {
        "zh": "功放能量守恒与结温上限",
        "en": "PA Thermal Junction Ceiling",
    },
    "image_rejection_irr": {
        "zh": "正交 I/Q 镜像抑制比（IRR）",
        "en": "I/Q Image Rejection Ratio (IRR)",
    },
    "thermal_mds_sensitivity": {
        "zh": "热噪声底 kTB 与接收灵敏度",
        "en": "Thermal MDS Sensitivity Floor",
    },
    "evm_snr_phase_noise": {
        "zh": "EVM 下限（SNR 与相噪抖动）",
        "en": "EVM Floor (SNR + Phase Noise)",
    },
    "p1db_iip3_cubic_relation": {
        "zh": "三次非线性 IIP3–IP1dB 关系",
        "en": "Cubic IIP3–IP1dB (9.636 dB)",
    },
    "hannan_element_gain_limit": {
        "zh": "Hannan 阵列有源单元增益极限",
        "en": "Hannan Embedded Element Gain Limit",
    },
    "wheeler_grating_lobe_scan_limit": {
        "zh": "Wheeler 无栅瓣扫描间距极限",
        "en": "Wheeler Grating-Lobe Scan Spacing",
    },
    "array_scan_blindness_floquet": {
        "zh": "相控阵 Floquet 表面波扫描盲区",
        "en": "Array Scan Blindness (Floquet-TM0)",
    },
    "mimo_ecc_3d_pattern": {
        "zh": "3D 远场 MIMO ECC 极限",
        "en": "3D Far-Field MIMO ECC Bound",
    },
    "mimo_meg_trp_conservation": {
        "zh": "MIMO MEG 平衡与 TRP 能量守恒",
        "en": "MIMO MEG & TRP Conservation",
    },
    "ruze_surface_error_loss": {
        "zh": "Ruze 反射面误差增益损耗界",
        "en": "Ruze Surface-Error Gain Loss",
    },
    "pa_finite_knee_class_f_e_j": {
        "zh": "有限拐点功放效率界（F/F⁻¹/E/J）",
        "en": "Finite-Knee PA Efficiency (F/F⁻¹/E/J)",
    },
    "chireix_outphasing_efficiency": {
        "zh": "Chireix 异相功放回退效率界",
        "en": "Chireix Outphasing Efficiency Bound",
    },
    "hajimiri_lee_isf_phase_noise": {
        "zh": "Hajimiri-Lee ISF 振荡器相噪底限",
        "en": "Hajimiri-Lee ISF Phase Noise Floor",
    },
    "pll_integrated_jitter_bound": {
        "zh": "PLL 积分 RMS 抖动与 FoM 界",
        "en": "PLL Integrated Jitter & FoM Bound",
    },
    "radar_isac_range_doppler_crlb": {
        "zh": "雷达/ISAC 距离与速度 CRLB 下界",
        "en": "Radar/ISAC Range-Doppler CRLB",
    },
    "isac_angle_sensing_comm_tradeoff": {
        "zh": "ISAC 角度 CRLB 与通感帕累托界",
        "en": "ISAC Angle CRLB & Comm Tradeoff",
    },
    "emc_radiated_emission_dipole": {
        "zh": "EMC 辐射骚扰远场界（小环/偶极子）",
        "en": "EMC Radiated Emission (Loop/Dipole)",
    },
    "emc_conducted_lisn_emission": {
        "zh": "EMC LISN 传导骚扰电压界",
        "en": "EMC Conducted LISN Emission",
    },
    "emc_common_mode_cable_current": {
        "zh": "EMC 共模线缆辐射电流上限",
        "en": "EMC Common-Mode Cable Current",
    },
    "emc_aperture_slot_shielding": {
        "zh": "EMC 开孔缝隙与截止波导屏蔽效能",
        "en": "EMC Aperture/Slot Shielding (SE)",
    },
    "esd_metallic_enclosure_se": {
        "zh": "ESD 金属外壳 Schelkunoff 屏蔽效能",
        "en": "ESD Metallic Shielding (Schelkunoff)",
    },
    "quantum_purcell_t1_limit": {
        "zh": "超导量子 Purcell T1 弛豫上限",
        "en": "Quantum Purcell T1 Limit",
    },
    "quantum_dispersive_chi_bound": {
        "zh": "Transmon 色散位移 χ 界",
        "en": "Transmon Dispersive Shift χ",
    },
    "quantum_critical_photon_ncrit": {
        "zh": "色散读出临界光子数 n_crit",
        "en": "Critical Photon Number n_crit",
    },
    "quantum_caves_noise_limit": {
        "zh": "Caves 放大器量子噪声下界",
        "en": "Caves Quantum Noise Floor",
    },
    "cryo_readout_power_budget": {
        "zh": "稀释制冷机读出热负载预算",
        "en": "Cryo Readout Power Budget",
    },
}

RULE_FORMS: dict[str, list[dict[str, Any]]] = {
    "power_handling_breakdown": [
        {
            "key": "geometry",
            "type": "select",
            "zh": "传输线类型",
            "en": "Geometry",
            "options": ["coax", "waveguide"],
        },
        {"key": "inner_r", "type": "text", "zh": "内导体半径 a", "en": "Inner Radius a"},
        {"key": "outer_r", "type": "text", "zh": "外导体半径 b", "en": "Outer Radius b"},
        {"key": "er", "type": "number", "zh": "介电常数 Er", "en": "Permittivity Er"},
        {
            "key": "e_max_v_per_m",
            "type": "number",
            "zh": "击穿场强 Emax (V/m)",
            "en": "Emax (V/m)",
        },
        {
            "key": "target_power_w",
            "type": "number",
            "zh": "目标功率 (W)",
            "en": "Target Power (W)",
        },
    ],
    "chu_harrington": [
        {"key": "f0", "type": "text", "zh": "中心频率", "en": "Center Freq"},
        {
            "key": "enclosing_sphere_radius",
            "type": "text",
            "zh": "外接球半径",
            "en": "Sphere Radius",
        },
        {"key": "min_radiation_efficiency", "type": "number", "zh": "辐射效率", "en": "Efficiency"},
        {"key": "target_s11_db", "type": "number", "zh": "目标 S11 (dB)", "en": "Target S11 (dB)"},
        {"key": "target_fbw", "type": "number", "zh": "目标相对带宽", "en": "Target FBW"},
    ],
    "bode_fano_canonical": [
        {"key": "r_ohm", "type": "number", "zh": "负载电阻 R (Ω)", "en": "Load R (Ohm)"},
        {"key": "c_f", "type": "text", "zh": "并联电容 C", "en": "Shunt C"},
        {"key": "f_low", "type": "text", "zh": "频段下限", "en": "Band Low"},
        {"key": "f_high", "type": "text", "zh": "频段上限", "en": "Band High"},
        {"key": "target_s11_db", "type": "number", "zh": "目标 S11 (dB)", "en": "Target S11 (dB)"},
    ],
    "lossless_reciprocal_3port": [
        {
            "key": "lossless_ideal",
            "type": "checkbox",
            "zh": "理想无耗三端口",
            "en": "Ideal Lossless",
        },
        {
            "key": "all_ports_matched",
            "type": "checkbox",
            "zh": "要求三端口同时匹配",
            "en": "All Ports Matched",
        },
    ],
    "balun_phase_amp_balance": [
        {
            "key": "amp_imbalance_db",
            "type": "number",
            "zh": "幅度不平衡 (dB)",
            "en": "Amp err (dB)",
        },
        {"key": "phase_imbalance_deg", "type": "number", "zh": "相位不平衡 (°)", "en": "Phase (°)"},
        {"key": "target_cmrr_db", "type": "number", "zh": "目标 CMRR (dB)", "en": "Target CMRR"},
    ],
    "pa_efficiency": [
        {
            "key": "pa_mode",
            "type": "select",
            "zh": "功放工作类",
            "en": "PA Class",
            "options": ["class_a", "class_b", "class_ab", "class_c", "class_f", "class_e"],
        },
        {
            "key": "target_drain_efficiency",
            "type": "number",
            "zh": "目标漏极效率 (0–1)",
            "en": "Target Eff (0–1)",
        },
    ],
    "waveguide_cutoff_mode": [
        {
            "key": "geometry",
            "type": "select",
            "zh": "波导截面",
            "en": "Cross-section",
            "options": ["rectangular", "circular"],
        },
        {"key": "a", "type": "text", "zh": "宽边 a", "en": "Broad wall a"},
        {"key": "b", "type": "text", "zh": "窄边 b", "en": "Narrow wall b"},
        {"key": "freq", "type": "text", "zh": "工作频率", "en": "Operating Freq"},
    ],
    "rozanov_absorber": [
        {"key": "thickness", "type": "text", "zh": "吸波层厚度", "en": "Thickness"},
        {"key": "mu_static", "type": "number", "zh": "静态磁导率 μs", "en": "Static μs"},
        {"key": "f_low", "type": "text", "zh": "频段下限", "en": "Band Low"},
        {"key": "f_high", "type": "text", "zh": "频段上限", "en": "Band High"},
        {
            "key": "target_reflection_db",
            "type": "number",
            "zh": "目标反射 (dB)",
            "en": "Target R (dB)",
        },
    ],
    "friis_noise": [
        {
            "key": "target_system_nf_db",
            "type": "number",
            "zh": "目标总 NF (dB)",
            "en": "Target NF (dB)",
        },
        {"key": "physical_temp_k", "type": "number", "zh": "物理温度 (K)", "en": "Phys Temp (K)"},
    ],
    "thermal_noise_adc_enob": [
        {"key": "f_in", "type": "text", "zh": "输入频率", "en": "Input Freq"},
        {"key": "jitter", "type": "text", "zh": "孔径抖动", "en": "Aperture Jitter"},
        {"key": "n_bits", "type": "number", "zh": "标称位数", "en": "Nominal Bits"},
        {"key": "target_enob", "type": "number", "zh": "目标 ENOB", "en": "Target ENOB"},
    ],
    "skin_effect_loss": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "length", "type": "text", "zh": "走线长度", "en": "Length"},
        {"key": "er_eff", "type": "number", "zh": "有效介电常数", "en": "Eff. Er"},
        {"key": "tan_delta", "type": "number", "zh": "损耗角正切", "en": "Loss tanδ"},
        {"key": "max_loss_db", "type": "number", "zh": "允许最大损耗 (dB)", "en": "Max Loss (dB)"},
    ],
    "radar_range_equation": [
        {"key": "range", "type": "text", "zh": "作用距离", "en": "Range"},
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "tx_power_dbm", "type": "number", "zh": "发射功率 (dBm)", "en": "Tx Power (dBm)"},
        {"key": "target_snr_db", "type": "number", "zh": "目标 SNR (dB)", "en": "Target SNR (dB)"},
    ],
    # v2.0.0 rule forms
    "multisection_transformer": [
        {"key": "z0_ohm", "type": "number", "zh": "源阻抗 Z0 (Ω)", "en": "Source Z0 (Ω)"},
        {"key": "zl_ohm", "type": "number", "zh": "负载阻抗 ZL (Ω)", "en": "Load ZL (Ω)"},
        {"key": "n_sections", "type": "number", "zh": "节数 N", "en": "Sections N"},
        {
            "key": "prototype",
            "type": "select",
            "zh": "原型",
            "en": "Prototype",
            "options": ["chebyshev", "binomial"],
        },
        {"key": "target_s11_db", "type": "number", "zh": "目标 S11 (dB)", "en": "Target S11 (dB)"},
        {"key": "target_fbw", "type": "number", "zh": "目标 FBW", "en": "Target FBW"},
    ],
    "coax_te11_cutoff": [
        {"key": "inner_r", "type": "text", "zh": "内半径 a", "en": "Inner Radius a"},
        {"key": "outer_r", "type": "text", "zh": "外半径 b", "en": "Outer Radius b"},
        {"key": "er", "type": "number", "zh": "介电常数 Er", "en": "Permittivity Er"},
        {"key": "freq_max", "type": "text", "zh": "最高工作频率", "en": "Max Freq"},
    ],
    "waveguide_wall_loss": [
        {"key": "a", "type": "text", "zh": "宽边 a", "en": "Broad wall a"},
        {"key": "b", "type": "text", "zh": "窄边 b", "en": "Narrow wall b"},
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "length", "type": "text", "zh": "波导长度", "en": "Length"},
        {"key": "max_loss_db", "type": "number", "zh": "损耗预算 (dB)", "en": "Loss Budget (dB)"},
    ],
    "diff_skew_mode_conversion": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "skew", "type": "text", "zh": "对内偏斜 Δt", "en": "Intra-Pair Skew"},
        {"key": "max_scd21_db", "type": "number", "zh": "SCD21 上限 (dB)", "en": "Max SCD21 (dB)"},
    ],
    "bondwire_via_inductance": [
        {
            "key": "structure",
            "type": "select",
            "zh": "结构",
            "en": "Structure",
            "options": ["bondwire", "via"],
        },
        {"key": "length", "type": "text", "zh": "长度 / 高度", "en": "Length / Height"},
        {"key": "diameter", "type": "text", "zh": "直径 d", "en": "Diameter d"},
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "max_s11_db", "type": "number", "zh": "S11 上限 (dB)", "en": "Max S11 (dB)"},
    ],
    "antenna_far_field_distance": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "aperture_d", "type": "text", "zh": "天线口径 D", "en": "Aperture D"},
        {"key": "chamber_distance", "type": "text", "zh": "测试距离 R", "en": "Test Range R"},
    ],
    "doherty_backoff_efficiency": [
        {"key": "obo_db", "type": "number", "zh": "输出回退 OBO (dB)", "en": "OBO (dB)"},
        {
            "key": "doherty_peak_obo_db",
            "type": "number",
            "zh": "峰值回退点 (dB)",
            "en": "Peak OBO (dB)",
        },
        {
            "key": "target_drain_efficiency",
            "type": "number",
            "zh": "目标效率 (0–1)",
            "en": "Target η_D",
        },
    ],
    "pa_thermal_junction": [
        {"key": "p_out_w", "type": "number", "zh": "输出功率 (W)", "en": "Pout (W)"},
        {"key": "pae", "type": "number", "zh": "PAE (0–1)", "en": "PAE (0–1)"},
        {"key": "r_th_c_per_w", "type": "number", "zh": "热阻 (°C/W)", "en": "Rth (°C/W)"},
        {"key": "t_ambient_c", "type": "number", "zh": "环境温度 (°C)", "en": "Ambient (°C)"},
        {"key": "t_j_max_c", "type": "number", "zh": "最大结温 (°C)", "en": "Max Tj (°C)"},
    ],
    "image_rejection_irr": [
        {"key": "amp_imbalance_db", "type": "number", "zh": "幅度失配 (dB)", "en": "Amp err (dB)"},
        {"key": "phase_imbalance_deg", "type": "number", "zh": "相位失配 (°)", "en": "Phase (°)"},
        {"key": "target_irr_db", "type": "number", "zh": "目标 IRR (dB)", "en": "Target IRR (dB)"},
    ],
    "thermal_mds_sensitivity": [
        {"key": "bandwidth", "type": "text", "zh": "噪声带宽", "en": "Bandwidth"},
        {"key": "nf_db", "type": "number", "zh": "接收 NF (dB)", "en": "Rx NF (dB)"},
        {"key": "snr_min_db", "type": "number", "zh": "最小 SNR (dB)", "en": "Min SNR (dB)"},
        {
            "key": "target_sensitivity_dbm",
            "type": "number",
            "zh": "目标灵敏度 (dBm)",
            "en": "Target (dBm)",
        },
    ],
    "evm_snr_phase_noise": [
        {"key": "snr_db", "type": "number", "zh": "链路 SNR (dB)", "en": "Link SNR (dB)"},
        {
            "key": "rms_phase_noise_deg",
            "type": "number",
            "zh": "LO 相噪 (° RMS)",
            "en": "Phase Noise (°)",
        },
        {"key": "target_evm_pct", "type": "number", "zh": "目标 EVM (%)", "en": "Target EVM (%)"},
    ],
    "p1db_iip3_cubic_relation": [
        {"key": "ip1db_dbm", "type": "number", "zh": "IP1dB (dBm)", "en": "IP1dB (dBm)"},
        {"key": "iip3_dbm", "type": "number", "zh": "IIP3 (dBm)", "en": "IIP3 (dBm)"},
        {"key": "tol_db", "type": "number", "zh": "容差 (dB)", "en": "Tolerance (dB)"},
    ],
    # Forms completing 40/40 coverage
    "active_two_port": [
        {
            "key": "single_stage_device",
            "type": "checkbox",
            "zh": "单级有源器件",
            "en": "Single-Stage Device",
        },
        {
            "key": "transistor_sparam",
            "type": "text",
            "zh": "晶体管 .s2p 文件",
            "en": "Transistor .s2p File",
        },
        {
            "key": "target_gain_db",
            "type": "number",
            "zh": "目标增益 (dB)",
            "en": "Target Gain (dB)",
        },
    ],
    "aperture_array": [
        {"key": "f_max", "type": "text", "zh": "最高工作频率", "en": "Max Frequency"},
        {"key": "element_spacing", "type": "text", "zh": "阵元间距", "en": "Element Spacing"},
        {"key": "max_scan_deg", "type": "number", "zh": "最大扫描角 (°)", "en": "Max Scan (°)"},
        {
            "key": "lattice_type",
            "type": "select",
            "zh": "阵面排布",
            "en": "Lattice",
            "options": ["rectangular", "triangular"],
        },
    ],
    "cohn_filter_loss": [
        {"key": "order", "type": "number", "zh": "滤波器阶数 N", "en": "Filter Order N"},
        {
            "key": "prototype",
            "type": "select",
            "zh": "原型",
            "en": "Prototype",
            "options": ["chebyshev", "butterworth"],
        },
        {"key": "ripple_db", "type": "number", "zh": "通带波纹 (dB)", "en": "Ripple (dB)"},
        {"key": "f_low", "type": "text", "zh": "通带下限", "en": "Band Low"},
        {"key": "f_high", "type": "text", "zh": "通带上限", "en": "Band High"},
        {"key": "estimated_qu", "type": "number", "zh": "无载 Qu", "en": "Unloaded Qu"},
    ],
    "coupled_line_directivity": [
        {"key": "coupling_db", "type": "number", "zh": "耦合度 |C| (dB)", "en": "Coupling (dB)"},
        {
            "key": "max_thru_loss_db",
            "type": "number",
            "zh": "允许直通损耗 (dB)",
            "en": "Max Thru IL (dB)",
        },
    ],
    "foster_reactance": [
        {"key": "lossless", "type": "checkbox", "zh": "无耗单端口假设", "en": "Lossless 1-Port"},
        {"key": "load_sparam", "type": "text", "zh": "负载 .s1p 文件", "en": "Load .s1p File"},
    ],
    "harmonic_filter_order": [
        {
            "key": "prototype",
            "type": "select",
            "zh": "原型",
            "en": "Prototype",
            "options": ["chebyshev", "butterworth"],
        },
        {"key": "ws_ratio", "type": "number", "zh": "阻带归一化频比 Ωs", "en": "Stopband Ratio Ωs"},
        {
            "key": "passband_ripple_db",
            "type": "number",
            "zh": "通带波纹 (dB)",
            "en": "Passband Ripple (dB)",
        },
        {
            "key": "stopband_atten_db",
            "type": "number",
            "zh": "阻带抑制 (dB)",
            "en": "Stopband Atten (dB)",
        },
        {"key": "declared_order", "type": "number", "zh": "声明阶数 N", "en": "Declared Order N"},
    ],
    "iip3_sfdr_cascade": [
        {
            "key": "noise_floor_dbm",
            "type": "number",
            "zh": "噪声底 (dBm)",
            "en": "Noise Floor (dBm)",
        },
        {
            "key": "target_iip3_dbm",
            "type": "number",
            "zh": "目标 IIP3 (dBm)",
            "en": "Target IIP3 (dBm)",
        },
    ],
    "link_budget_shannon": [
        {"key": "freq", "type": "text", "zh": "载波频率", "en": "Carrier Freq"},
        {"key": "distance", "type": "text", "zh": "链路距离", "en": "Distance"},
        {"key": "bandwidth", "type": "text", "zh": "信道带宽", "en": "Bandwidth"},
        {"key": "tx_power_dbm", "type": "number", "zh": "发射功率 (dBm)", "en": "Tx Power (dBm)"},
        {"key": "tx_gain_dbi", "type": "number", "zh": "发射增益 (dBi)", "en": "Tx Gain (dBi)"},
        {"key": "rx_gain_dbi", "type": "number", "zh": "接收增益 (dBi)", "en": "Rx Gain (dBi)"},
        {"key": "nf_db", "type": "number", "zh": "接收 NF (dB)", "en": "Rx NF (dB)"},
        {"key": "target_snr_db", "type": "number", "zh": "目标 SNR (dB)", "en": "Target SNR (dB)"},
    ],
    "microstrip_dispersion_mode": [
        {"key": "er", "type": "number", "zh": "介电常数 Er", "en": "Permittivity Er"},
        {"key": "substrate_height", "type": "text", "zh": "基板厚度 h", "en": "Height h"},
        {"key": "trace_width", "type": "text", "zh": "微带线宽 w", "en": "Width w"},
        {"key": "freq_max", "type": "text", "zh": "最高工作频率", "en": "Max Frequency"},
    ],
    "mimo_capacity_svd": [
        {"key": "n_tx", "type": "number", "zh": "发射天线数 Nt", "en": "Tx Antennas"},
        {"key": "n_rx", "type": "number", "zh": "接收天线数 Nr", "en": "Rx Antennas"},
        {"key": "snr_db", "type": "number", "zh": "链路 SNR (dB)", "en": "SNR (dB)"},
        {"key": "bandwidth", "type": "text", "zh": "信道带宽", "en": "Bandwidth"},
        {
            "key": "target_rate_bps",
            "type": "number",
            "zh": "目标速率 (bps)",
            "en": "Target Rate (bps)",
        },
    ],
    "mimo_tarc_ecc": [
        {
            "key": "check_s_param_ecc",
            "type": "checkbox",
            "zh": "检验 S 参数 ECC 适用性",
            "en": "Check S-Param ECC",
        },
        {
            "key": "radiation_efficiency",
            "type": "number",
            "zh": "辐射效率 (0–1)",
            "en": "Radiation Eff (0–1)",
        },
    ],
    "nevanlinna_pick": [
        {
            "key": "passive_lti_matching",
            "type": "checkbox",
            "zh": "无源 LTI 匹配假设",
            "en": "Passive LTI Matching",
        },
        {"key": "load_sparam", "type": "text", "zh": "负载 .s1p 文件", "en": "Load .s1p File"},
        {"key": "f_low", "type": "text", "zh": "匹配下限", "en": "Band Low"},
        {"key": "f_high", "type": "text", "zh": "匹配上限", "en": "Band High"},
        {"key": "target_s11_db", "type": "number", "zh": "目标 S11 (dB)", "en": "Target S11 (dB)"},
    ],
    "noise_circles_match": [
        {"key": "nfmin_db", "type": "number", "zh": "NFmin (dB)", "en": "NFmin (dB)"},
        {"key": "gamma_opt", "type": "text", "zh": "最优反射 Γopt", "en": "Gamma_opt"},
        {"key": "rn_ohm", "type": "number", "zh": "噪声电阻 Rn (Ω)", "en": "Rn (Ω)"},
        {"key": "target_nf_db", "type": "number", "zh": "目标 NF (dB)", "en": "Target NF (dB)"},
    ],
    "phase_noise_leeson_jitter": [
        {"key": "f0", "type": "text", "zh": "振荡频率 f0", "en": "Osc Freq f0"},
        {"key": "offset_freq", "type": "text", "zh": "频偏 Δf", "en": "Offset Δf"},
        {"key": "q_loaded", "type": "number", "zh": "有载 Q", "en": "Loaded Q"},
        {"key": "nf_db", "type": "number", "zh": "器件 NF (dB)", "en": "NF (dB)"},
        {"key": "p_sig_dbm", "type": "number", "zh": "信号功率 (dBm)", "en": "Sig Power (dBm)"},
        {
            "key": "target_pn_dbc_hz",
            "type": "number",
            "zh": "目标相噪 (dBc/Hz)",
            "en": "Target PN (dBc/Hz)",
        },
    ],
    "q_factor_resonator_cavity": [
        {
            "key": "geometry",
            "type": "select",
            "zh": "腔体形状",
            "en": "Geometry",
            "options": ["rectangular", "cylindrical"],
        },
        {"key": "a", "type": "text", "zh": "宽边 a", "en": "Width a"},
        {"key": "b", "type": "text", "zh": "窄边 b", "en": "Height b"},
        {"key": "d", "type": "text", "zh": "腔长 d", "en": "Length d"},
        {"key": "target_qu", "type": "number", "zh": "目标无载 Qu", "en": "Target Qu"},
    ],
    "stability_circles": [
        {"key": "load_sparam", "type": "text", "zh": "器件 .s2p 文件", "en": "Device .s2p File"},
        {
            "key": "require_unconditional",
            "type": "checkbox",
            "zh": "要求无条件稳定",
            "en": "Require Unconditional",
        },
    ],
    "hannan_element_gain_limit": [
        {"key": "cell_area_m2", "type": "number", "zh": "单元面积 (m²)", "en": "Cell Area (m²)"},
        {"key": "freq", "type": "text", "zh": "工作频率", "en": "Frequency"},
        {"key": "scan_angle_deg", "type": "number", "zh": "扫描角 (°)", "en": "Scan Angle (°)"},
        {
            "key": "element_efficiency",
            "type": "number",
            "zh": "单元效率",
            "en": "Element Efficiency",
        },
        {
            "key": "claimed_element_gain_dbi",
            "type": "number",
            "zh": "声称单元增益 (dBi)",
            "en": "Claimed Gain (dBi)",
        },
    ],
    "wheeler_grating_lobe_scan_limit": [
        {"key": "element_spacing", "type": "text", "zh": "单元间距", "en": "Element Spacing"},
        {"key": "f_max", "type": "text", "zh": "最高频率", "en": "Max Frequency"},
        {"key": "max_scan_deg", "type": "number", "zh": "最大扫描角 (°)", "en": "Max Scan (°)"},
        {
            "key": "lattice",
            "type": "select",
            "zh": "晶格类型",
            "en": "Lattice",
            "options": ["rectangular", "triangular"],
        },
    ],
    "array_scan_blindness_floquet": [
        {"key": "freq", "type": "text", "zh": "工作频率", "en": "Frequency"},
        {"key": "dx", "type": "text", "zh": "x 向间距 dx", "en": "Pitch dx"},
        {"key": "dy", "type": "text", "zh": "y 向间距 dy", "en": "Pitch dy"},
        {"key": "er", "type": "number", "zh": "基板介电常数 εr", "en": "Substrate εr"},
        {
            "key": "substrate_thickness",
            "type": "text",
            "zh": "基板厚度 h",
            "en": "Thickness h",
        },
        {"key": "max_scan_deg", "type": "number", "zh": "最大扫描角 (°)", "en": "Max Scan (°)"},
        {"key": "phi_deg", "type": "number", "zh": "扫描方位角 φ (°)", "en": "Azimuth φ (°)"},
    ],
    "mimo_ecc_3d_pattern": [
        {"key": "ecc", "type": "number", "zh": "3D 方向图 ECC", "en": "3D Pattern ECC"},
        {"key": "ecc_max", "type": "number", "zh": "目标 ECC 上限", "en": "ECC Limit"},
    ],
    "mimo_meg_trp_conservation": [
        {"key": "trp_w", "type": "number", "zh": "总辐射功率 TRP (W)", "en": "TRP (W)"},
        {"key": "p_in_w", "type": "number", "zh": "输入功率 Pin (W)", "en": "Pin (W)"},
        {"key": "meg1_db", "type": "number", "zh": "通道 1 MEG (dB)", "en": "MEG1 (dB)"},
        {"key": "meg2_db", "type": "number", "zh": "通道 2 MEG (dB)", "en": "MEG2 (dB)"},
        {
            "key": "max_meg_imbalance_db",
            "type": "number",
            "zh": "最大 MEG 差 (dB)",
            "en": "Max MEG Diff (dB)",
        },
    ],
    "ruze_surface_error_loss": [
        {"key": "sigma_rms", "type": "text", "zh": "表面 RMS 误差", "en": "RMS Surface Error"},
        {"key": "freq", "type": "text", "zh": "工作频率", "en": "Frequency"},
        {"key": "max_loss_db", "type": "number", "zh": "允许损耗 (dB)", "en": "Max Loss (dB)"},
    ],
    "pa_finite_knee_class_f_e_j": [
        {
            "key": "pa_class",
            "type": "select",
            "zh": "功放类别",
            "en": "PA Class",
            "options": ["class_b", "class_j", "class_f", "class_f_inv", "class_e"],
        },
        {"key": "vk_over_vdd", "type": "number", "zh": "拐点压比 Vk/Vdd", "en": "Vk/Vdd"},
        {"key": "harmonic_order", "type": "number", "zh": "谐波控制阶数", "en": "Harmonic Order"},
        {"key": "ron_over_rl", "type": "number", "zh": "导通电阻比 Ron/RL", "en": "Ron/RL"},
        {
            "key": "claimed_efficiency",
            "type": "number",
            "zh": "声称漏极效率",
            "en": "Claimed Efficiency",
        },
    ],
    "chireix_outphasing_efficiency": [
        {"key": "obo_db", "type": "number", "zh": "输出回退 OBO (dB)", "en": "OBO (dB)"},
        {"key": "theta_comp_deg", "type": "number", "zh": "补偿角 θc (°)", "en": "Comp Angle (°)"},
        {"key": "vk_over_vdd", "type": "number", "zh": "拐点压比 Vk/Vdd", "en": "Vk/Vdd"},
        {
            "key": "claimed_efficiency",
            "type": "number",
            "zh": "声称效率",
            "en": "Claimed Efficiency",
        },
    ],
    "hajimiri_lee_isf_phase_noise": [
        {"key": "offset", "type": "text", "zh": "频偏 Δf", "en": "Offset Δf"},
        {"key": "gamma_rms", "type": "number", "zh": "ISF RMS 值 Γrms", "en": "Γrms"},
        {"key": "q_max_c", "type": "number", "zh": "谐振电荷 q_max (C)", "en": "q_max (C)"},
        {"key": "i_n2_a2_per_hz", "type": "number", "zh": "噪声电流谱", "en": "i_n²/Δf"},
        {
            "key": "target_pn_dbc_hz",
            "type": "number",
            "zh": "目标相噪 (dBc/Hz)",
            "en": "Target PN (dBc/Hz)",
        },
    ],
    "pll_integrated_jitter_bound": [
        {"key": "f_carrier", "type": "text", "zh": "载波频率", "en": "Carrier Freq"},
        {"key": "f_low", "type": "text", "zh": "积分下限", "en": "Lower Freq"},
        {"key": "f_high", "type": "text", "zh": "积分上限", "en": "Upper Freq"},
        {
            "key": "inband_pn_dbc_hz",
            "type": "number",
            "zh": "带内相噪 (dBc/Hz)",
            "en": "In-band PN",
        },
        {"key": "loop_bw", "type": "text", "zh": "环路带宽", "en": "Loop BW"},
        {
            "key": "vco_pn_1mhz_dbc_hz",
            "type": "number",
            "zh": "VCO 1MHz 相噪",
            "en": "VCO PN @1MHz",
        },
        {"key": "max_jitter", "type": "text", "zh": "允许最大抖动", "en": "Max Jitter"},
    ],
    "radar_isac_range_doppler_crlb": [
        {"key": "bandwidth", "type": "text", "zh": "信号带宽 B", "en": "Bandwidth B"},
        {"key": "t_coh", "type": "text", "zh": "相干积累时间", "en": "Coherent Time"},
        {"key": "freq", "type": "text", "zh": "载波频率", "en": "Carrier Freq"},
        {"key": "snr_db", "type": "number", "zh": "SNR (dB)", "en": "SNR (dB)"},
        {"key": "target_range_std", "type": "text", "zh": "目标测距精度", "en": "Range Std"},
        {
            "key": "target_vel_std_mps",
            "type": "number",
            "zh": "目标测速精度 (m/s)",
            "en": "Vel Std",
        },
    ],
    "isac_angle_sensing_comm_tradeoff": [
        {"key": "n_ant", "type": "number", "zh": "阵元数 N", "en": "Elements N"},
        {"key": "element_spacing", "type": "text", "zh": "阵元间距 d", "en": "Spacing d"},
        {"key": "freq", "type": "text", "zh": "工作频率", "en": "Frequency"},
        {"key": "snr_db", "type": "number", "zh": "总 SNR (dB)", "en": "Total SNR (dB)"},
        {"key": "alpha_comm", "type": "number", "zh": "通信功率占比 α", "en": "Comm Share α"},
        {
            "key": "target_angle_std_deg",
            "type": "number",
            "zh": "目标测角精度 (°)",
            "en": "Angle Std (°)",
        },
    ],
    "emc_radiated_emission_dipole": [
        {
            "key": "mode",
            "type": "select",
            "zh": "辐射模式",
            "en": "Mode",
            "options": ["loop", "dipole"],
        },
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "current_a", "type": "number", "zh": "电流 (A)", "en": "Current (A)"},
        {"key": "distance", "type": "text", "zh": "测试距离", "en": "Distance"},
        {
            "key": "limit_dbuv_m",
            "type": "number",
            "zh": "用户限值 (dBµV/m)",
            "en": "Limit (dBuV/m)",
        },
    ],
    "emc_conducted_lisn_emission": [
        {"key": "noise_current_a", "type": "number", "zh": "噪声电流 (A)", "en": "Noise I (A)"},
        {"key": "z_lisn_ohm", "type": "number", "zh": "LISN 阻抗 (Ω)", "en": "LISN Z (Ohm)"},
        {"key": "filter_il_db", "type": "number", "zh": "滤波器插损 (dB)", "en": "Filter IL (dB)"},
        {"key": "limit_dbuv", "type": "number", "zh": "用户限值 (dBµV)", "en": "Limit (dBuV)"},
    ],
    "emc_common_mode_cable_current": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "cable_length", "type": "text", "zh": "线缆长度", "en": "Cable Length"},
        {
            "key": "limit_dbuv_m",
            "type": "number",
            "zh": "辐射限值 (dBµV/m)",
            "en": "Limit (dBuV/m)",
        },
        {"key": "measured_i_cm_a", "type": "number", "zh": "共模电流 (A)", "en": "CM Current (A)"},
    ],
    "emc_aperture_slot_shielding": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "max_dim", "type": "text", "zh": "最大开孔尺寸", "en": "Max Aperture"},
        {"key": "thickness", "type": "text", "zh": "壁厚", "en": "Wall Thickness"},
        {
            "key": "claimed_se_db",
            "type": "number",
            "zh": "声称屏蔽效能 (dB)",
            "en": "Claimed SE (dB)",
        },
    ],
    "esd_metallic_enclosure_se": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "thickness", "type": "text", "zh": "壳体厚度", "en": "Thickness"},
        {"key": "sigma_s_per_m", "type": "number", "zh": "电导率 σ (S/m)", "en": "Sigma (S/m)"},
        {
            "key": "claimed_se_db",
            "type": "number",
            "zh": "声称屏蔽效能 (dB)",
            "en": "Claimed SE (dB)",
        },
    ],
    "quantum_purcell_t1_limit": [
        {"key": "f_q_ghz", "type": "number", "zh": "比特频率 (GHz)", "en": "Qubit f_q (GHz)"},
        {"key": "f_r_ghz", "type": "number", "zh": "读出腔频率 (GHz)", "en": "Resonator f_r (GHz)"},
        {"key": "g_mhz", "type": "number", "zh": "耦合 g (MHz)", "en": "Coupling g (MHz)"},
        {"key": "kappa_mhz", "type": "number", "zh": "腔线宽 κ (MHz)", "en": "Linewidth κ (MHz)"},
        {"key": "claimed_t1_us", "type": "number", "zh": "目标 T1 (µs)", "en": "Target T1 (us)"},
    ],
    "quantum_dispersive_chi_bound": [
        {"key": "f_q_ghz", "type": "number", "zh": "比特频率 (GHz)", "en": "Qubit f_q (GHz)"},
        {"key": "f_r_ghz", "type": "number", "zh": "读出腔频率 (GHz)", "en": "Resonator f_r (GHz)"},
        {"key": "g_mhz", "type": "number", "zh": "耦合 g (MHz)", "en": "Coupling g (MHz)"},
        {"key": "alpha_mhz", "type": "number", "zh": "非谐性 α (MHz)", "en": "Anharm α (MHz)"},
        {"key": "claimed_chi_mhz", "type": "number", "zh": "声称 χ (MHz)", "en": "Claimed χ (MHz)"},
    ],
    "quantum_critical_photon_ncrit": [
        {"key": "f_q_ghz", "type": "number", "zh": "比特频率 (GHz)", "en": "Qubit f_q (GHz)"},
        {"key": "f_r_ghz", "type": "number", "zh": "读出腔频率 (GHz)", "en": "Resonator f_r (GHz)"},
        {"key": "g_mhz", "type": "number", "zh": "耦合 g (MHz)", "en": "Coupling g (MHz)"},
        {"key": "n_bar", "type": "number", "zh": "平均光子数 n̄", "en": "Mean Photons n_bar"},
    ],
    "quantum_caves_noise_limit": [
        {"key": "freq", "type": "text", "zh": "频率", "en": "Frequency"},
        {"key": "gain_db", "type": "number", "zh": "增益 (dB)", "en": "Gain (dB)"},
        {
            "key": "claimed_noise_temp_k",
            "type": "number",
            "zh": "噪声温度 Tn (K)",
            "en": "Noise Temp (K)",
        },
    ],
    "cryo_readout_power_budget": [
        {"key": "n_lines", "type": "number", "zh": "通道线数", "en": "Lines"},
        {"key": "p_in_dbm", "type": "number", "zh": "输入功率 (dBm)", "en": "Pin (dBm)"},
        {"key": "atten_db", "type": "number", "zh": "衰减 (dB)", "en": "Atten (dB)"},
        {
            "key": "cooling_power_w",
            "type": "number",
            "zh": "冷量上限 (W)",
            "en": "Cooling Cap (W)",
        },
    ],
}
