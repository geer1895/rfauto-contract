"""Core UI strings, check labels, RCA diagnoses & plain-language RF glossary (zh/en)."""

from __future__ import annotations

from typing import Any

# Every key MUST contain both "zh" and "en" with zero embedded HTML tags ("<" or ">").
I18N: dict[str, dict[str, str]] = {
    "brand_sub": {"zh": "物理契约", "en": "CONTRACT"},
    "kicker": {
        "zh": "rfauto 家族 · 离线只读检验 · 零外网依赖",
        "en": "rfauto Family · Offline Read-Only · Zero-CDN",
    },
    # Workflow rail
    "nav_home": {"zh": "总览", "en": "Home"},
    "nav_inspect": {"zh": "体检", "en": "Inspect"},
    "nav_bounds": {"zh": "极限", "en": "Bounds"},
    "nav_compare": {"zh": "对比", "en": "Compare"},
    "nav_contract": {"zh": "契约", "en": "Contract"},
    # Topbar
    "search_ph": {
        "zh": "搜索 2,580+ 样本、62 条规则、术语…",
        "en": "Search 2,580+ files, 62 rules…",
    },
    "search_empty": {"zh": "没有找到匹配项", "en": "No matching items"},
    "search_grp_ds": {"zh": "样本文件", "en": "Datasets"},
    "search_grp_rule": {"zh": "物理极限规则", "en": "Physics Bounds"},
    "search_grp_term": {"zh": "术语说明", "en": "Glossary"},
    "btn_guide": {"zh": "导览", "en": "Guide"},
    "btn_glossary": {"zh": "术语", "en": "Glossary"},
    "btn_lang": {"zh": "EN", "en": "中文"},
    "theme_dark": {"zh": "深色", "en": "Dark"},
    "theme_light": {"zh": "浅色", "en": "Light"},
    # Spotlight guide (6 steps)
    "guide_kicker": {"zh": "交互式新手导览", "en": "Interactive Walkthrough"},
    "guide_prev": {"zh": "上一步", "en": "Back"},
    "guide_next": {"zh": "下一步", "en": "Next"},
    "guide_done": {"zh": "完成", "en": "Done"},
    "guide_skip": {"zh": "关闭", "en": "Close"},
    "guide_try": {"zh": "试一试", "en": "Try it"},
    "guide_kbd_hint": {"zh": "← / → 翻步 · Esc 关闭", "en": "← / → Step · Esc Close"},
    "guide_s1_t": {"zh": "1. 顶栏 5 步射频闭环", "en": "1. 5-Step RF Workflow Rail"},
    "guide_s1_d": {
        "zh": "顶栏按工程顺序排布：总览 → ① 体检 → ② 极限 → ③ 对比 → ④ 契约。",
        "en": "Follow the loop: Home, Inspect, Bounds, Compare, and Contract.",
    },
    "guide_s2_t": {"zh": "2. 真实开源样本实时分屏预览", "en": "2. Live-Preview Real Specimens"},
    "guide_s2_d": {
        "zh": "首页展示真实开源 S 参数波形。点「试一试」立即载入 BFU520 进入体检台。",
        "en": "Click Try it to load NXP BFU520 straight into the VNA inspector.",
    },
    "guide_s3_t": {"zh": "3. 单文件 VNA 体检台与新工具", "en": "3. VNA Deck & Matrix Tools"},
    "guide_s3_d": {
        "zh": "支持分屏 S 参数、记忆迹线叠加、Smith 点击探针、S 矩阵网格与 L 型匹配。",
        "en": "Split S-plots, memory overlay, Smith probe, S-matrix grid, and L-match.",
    },
    "guide_s4_t": {"zh": "4. 右侧仪器检视器", "en": "4. Right Instrument Inspector"},
    "guide_s4_d": {
        "zh": "实时展示无源/互易/因果 LED 灯、Marker 差值与离线 HTML/YAML 报告导出。",
        "en": "Live passivity/reciprocity/causality LEDs, markers, and offline exports.",
    },
    "guide_s5_t": {
        "zh": "5. 62 条物理极限与 27 条权衡曲线",
        "en": "5. 62 Bounds & 27 Pareto Curves",
    },
    "guide_s5_d": {
        "zh": "左侧检索全部 62 条规则，右侧动态绘制 Pareto 曲线与级联链路瀑布图。",
        "en": "Browse all 62 rules with live Pareto curves and cascade waterfall plots.",
    },
    "guide_s6_t": {
        "zh": "6. 2,581 样本库、YAML 契约与裁判自检",
        "en": "6. 2,581 Corpus, YAML & Self-Test",
    },
    "guide_s6_d": {
        "zh": "一键运行 6 项正反物理对照自检，分页筛选分层样本与 20 工艺角良率。",
        "en": "Run 6-control referee self-test, browse 2,581+ files, and check PVT yield.",
    },
    # Home Launchpad
    "home_title": {"zh": "精密射频物理契约检验台", "en": "Precision RF Contract Bench"},
    "home_desc": {
        "zh": (
            "离线体检 Touchstone 波形、仿真前预审 62 条物理极限、"
            "跨求解器插值对齐、2,580+ 分层样本库与声明式 YAML 规格核验（全程只读）。"
        ),
        "en": (
            "Offline S-parameter forensics, 62 pre-solve physics bounds, "
            "cross-solver alignment, 2,580+ datasets, and declarative YAML spec checks."
        ),
    },
    "home_hero_cta1": {"zh": "打开 BFU520 体检", "en": "Inspect BFU520"},
    "home_hero_cta2": {"zh": "3 分钟交互导览", "en": "3-Min Guide"},
    "home_drop_t": {"zh": "拖入 Touchstone 文件立即分析", "en": "Drop Touchstone File Here"},
    "home_drop_sub": {
        "zh": ".s1p / .s2p / .s3p / .s4p / .s6p / .s8p / .ts · 本地解析不上传",
        "en": ".s1p / .s2p / .s3p / .s4p / .s6p / .s8p / .ts · Local only",
    },
    "home_samples_t": {"zh": "真实开源样本（实时缩略曲线）", "en": "Live Real-World Specimens"},
    "home_samples_sub": {"zh": "点击卡片直接进入 VNA 体检台", "en": "Click to open in VNA deck"},
    "home_ceilings_t": {"zh": "高频物理极限速查", "en": "Quick Physics Ceilings"},
    "home_ceilings_sub": {"zh": "仿真前先算底线，避免无效建模", "en": "Screen specs before EM"},
    "home_selftest_cta": {"zh": "裁判自检（6 项对照）", "en": "Self-Test (6 Controls)"},
    "qs_bfu_t": {"zh": "NXP BFU520 晶体管", "en": "NXP BFU520 Transistor"},
    "qs_bfu_d": {
        "zh": "2 端口有源器件 · 含 NFmin 与最优噪声源 Γopt",
        "en": "2-port active · NFmin & Gamma_opt noise",
    },
    "qs_ring_t": {"zh": "环形缝隙贴片（W 波段）", "en": "Ring Slot (W-Band)"},
    "qs_ring_d": {
        "zh": "2 端口实测 · 86 GHz 深回波谐振谷",
        "en": "2-port measured · 86 GHz resonance dip",
    },
    "qs_vna_t": {"zh": "Agilent E5071B 四端口", "en": "Agilent E5071B 4-Port"},
    "qs_vna_d": {
        "zh": "高速差分互连 · 支持 SDD/SCD 混合模",
        "en": "4-port interconnect · SDD/SCD mixed-mode",
    },
    "hc_coax_t": {"zh": "同轴击穿功率（30 Ω 最优）", "en": "Coax Breakdown (30 Ω Peak)"},
    "hc_coax_d": {"zh": "固定外径下击穿功率峰值曲线", "en": "Peak power vs Z0 ceiling"},
    "hc_chu_t": {"zh": "电小天线 Chu 极限", "en": "Chu-Harrington ESA Limit"},
    "hc_chu_d": {"zh": "尺寸 ka 与最大带宽权衡", "en": "Electrical size ka vs FBW"},
    "hc_3p_t": {"zh": "无耗三端口不可能定理", "en": "Lossless 3-Port Bound"},
    "hc_3p_d": {"zh": "Takagi 反射下界 -9.54 dB", "en": "Takagi match floor -9.54 dB"},
    "hc_doherty_t": {"zh": "Doherty 功放回退效率", "en": "Doherty Back-Off Efficiency"},
    "hc_doherty_d": {"zh": "Raab 1987 理想回退曲线对比", "en": "Ideal Doherty vs Class-B OBO"},
    "hc_pa_t": {"zh": "功放理想漏极效率（Class A–F）", "en": "PA Drain Efficiency (Class A–F)"},
    "hc_pa_d": {"zh": "导通角与效率天花板曲线", "en": "Conduction angle vs η_D ceiling"},
    # Inspect workspace
    "insp_title": {"zh": "单文件体检", "en": "S-Parameter Inspector"},
    "insp_desc": {
        "zh": "解析静态 Touchstone 文件，绘制交互式曲线、记忆迹线叠加、Smith 探针与 S 矩阵网格。",
        "en": "Parse Touchstone files with memory trace overlay, Smith probe, and S-matrix grid.",
    },
    "opt_em": {"zh": "电磁仿真", "en": "EM Sim"},
    "opt_vna": {"zh": "VNA 实测", "en": "VNA"},
    "btn_run_inspect": {"zh": "运行体检", "en": "Run"},
    "btn_browse_file": {"zh": "选择文件", "en": "Open File"},
    "drop_compact": {"zh": "拖入 .sNp / .ts", "en": "Drop .sNp / .ts"},
    "plot_sweep_t": {"zh": "频率响应", "en": "Frequency Sweep"},
    "plot_sweep_hint": {
        "zh": "点击标定 M1/M2 · 拖拽放大 · 双击还原",
        "en": "Click pin M1/M2 · Drag zoom · Dbl-click reset",
    },
    "plot_smith_t": {"zh": "Smith 圆图（可点击探针）", "en": "Smith Chart (Click Probe)"},
    "smith_probe_idle": {
        "zh": "点击圆图任意位置即时换算 Z / Y / VSWR / L·C",
        "en": "Click anywhere on Smith disk for instant Z / Y / VSWR",
    },
    "btn_pin_mem": {"zh": "存为记忆迹线", "en": "Pin Memory"},
    "btn_clear_mem": {"zh": "清除记忆", "en": "Clear Mem"},
    "mode_mag": {"zh": "幅值 dB", "en": "Mag dB"},
    "mode_phase": {"zh": "相位 °", "en": "Phase °"},
    "mode_gd": {"zh": "群时延 ns", "en": "Delay ns"},
    "mode_vswr": {"zh": "驻波比", "en": "VSWR"},
    "mode_mm": {"zh": "混合模", "en": "Mixed"},
    "btn_reset_zoom": {"zh": "还原", "en": "Reset"},
    "btn_clear_markers": {"zh": "清标记", "en": "Clear M"},
    "btn_smith_zoom": {"zh": "自动放大", "en": "Auto Zoom"},
    "btn_smith_full": {"zh": "全圆", "en": "Full"},
    "btab_checks": {"zh": "物理体检与根因", "en": "Checks & Diagnostics"},
    "btab_smatrix": {"zh": "S 矩阵网格", "en": "S-Matrix Grid"},
    "btab_tdr": {"zh": "TDR 阶跃阻抗", "en": "TDR Z(t)"},
    "btab_json": {"zh": "原始报告 JSON", "en": "Raw JSON"},
    "smatrix_hint": {
        "zh": "点击任意单元格高亮对应 S 参数波形（最多显示 4×4 端口矩阵）。",
        "en": "Click any cell to spotlight that S-parameter trace (up to 4×4).",
    },
    "card_rca": {"zh": "问题定位与排查建议", "en": "Root Cause & Next Steps"},
    "flt_all": {"zh": "全部", "en": "All"},
    "empty_inspect": {
        "zh": "尚未加载样本。拖入 Touchstone 文件，或点击下方真实样本。",
        "en": "No specimen loaded. Drop a file or pick a real specimen below.",
    },
    "th_rule": {"zh": "检验项", "en": "Check"},
    "th_status": {"zh": "结论", "en": "Status"},
    "th_margin": {"zh": "裕度条", "en": "Margin"},
    "th_detail": {"zh": "说明", "en": "Details"},
    # Status badges
    "st_pass": {"zh": "通过", "en": "PASS"},
    "st_fail": {"zh": "未通过", "en": "FAIL"},
    "st_warn": {"zh": "提醒", "en": "WARN"},
    "st_oos": {"zh": "暂不适用", "en": "OOS"},
    "st_idle": {"zh": "待检测", "en": "IDLE"},
    # Bounds workspace
    "bounds_title": {"zh": "物理极限速算", "en": "Physics Bounds"},
    "bounds_desc": {
        "zh": "62 条 SymPy 核验规则全部预置示例，含 27 条权衡曲线与级联链路瀑布图。",
        "en": "62 SymPy-verified bounds, 27 live Pareto curves, and RF cascade waterfall.",
    },
    "bounds_search_ph": {"zh": "筛选规则…", "en": "Filter rules…"},
    "dom_all": {"zh": "全部", "en": "All"},
    "dom_core": {"zh": "核心射频", "en": "Core RF"},
    "dom_sys": {"zh": "系统链路", "en": "System"},
    "btn_eval_bound": {"zh": "重新计算", "en": "Evaluate"},
    "card_params": {"zh": "参数调节", "en": "Parameters"},
    "adv_json": {"zh": "高级 JSON 编辑", "en": "Advanced JSON"},
    "plot_pareto": {"zh": "权衡天花板曲线（Pareto）", "en": "Pareto Ceiling Curve"},
    "pareto_empty": {
        "zh": "当前规则暂无解析扫描曲线（标有 ★ 的 27 条规则支持动态曲线）。",
        "en": "No analytical curve for this rule (27 rules marked ★ include live curves).",
    },
    "cascade_title": {
        "zh": "交互式级联链路分析（Gain / NF / IIP3 瀑布图）",
        "en": "RF Cascade Chain Builder & Waterfall",
    },
    "cascade_add": {"zh": "+ 添加一级", "en": "+ Add Stage"},
    "cascade_run": {"zh": "更新瀑布图", "en": "Compute"},
    "budget_title": {"zh": "级联链路预算", "en": "Cascaded Link Budget"},
    "budget_desc": {
        "zh": "基于 SymPy 核验公式计算级联增益、噪声系数、IIP3、SFDR、MDS、EVM 与 ADC 裕度。",
        "en": (
            "Compute cascaded gain, NF, IIP3, SFDR, MDS, EVM, and ADC headroom "
            "from SymPy-verified bounds."
        ),
    },
    "budget_demo_btn": {"zh": "载入 5.8 GHz 接收链路示例", "en": "Load 5.8 GHz RX Demo"},
    "budget_run_btn": {"zh": "计算预算", "en": "Run Budget"},
    "budget_kpi_gain": {"zh": "总增益", "en": "Total Gain"},
    "budget_kpi_nf": {"zh": "级联噪声系数", "en": "Cascaded NF"},
    "budget_kpi_iip3": {"zh": "IIP3（功率叠加）", "en": "IIP3 (Power-Sum)"},
    "budget_kpi_sfdr": {"zh": "SFDR 动态范围", "en": "SFDR"},
    "budget_kpi_mds": {"zh": "MDS 灵敏度底限", "en": "MDS Floor"},
    "budget_kpi_bn": {"zh": "瓶颈级", "en": "Bottleneck Stage"},
    "budget_th_nc": {"zh": "噪声占比", "en": "Noise %"},
    "budget_th_dc": {"zh": "失真占比", "en": "IM3 %"},
    "budget_th_dnf": {"zh": "dNF/dNFk", "en": "dNF/dNFk"},
    "budget_th_dip3": {"zh": "dIIP3/dIIP3k", "en": "dIIP3/dIIP3k"},
    "budget_th_dg": {"zh": "dIIP3/dGk", "en": "dIIP3/dGk"},
    "tip_elasticity": {
        "zh": (
            "裕度弹性（dB/dB）：单级 NF、IIP3 或增益每增加 1 dB 时"
            "系统级联 NF 与输入 IIP3 的解析变化率。"
        ),
        "en": (
            "Margin elasticity (dB/dB): analytic sensitivity of system NF and input IIP3 "
            "per +1 dB perturbation in stage NF, IIP3, or gain."
        ),
    },
    "budget_empty": {
        "zh": "点击「载入 5.8 GHz 接收链路示例」或「计算预算」查看逐级贡献与瓶颈级。",
        "en": "Click Load 5.8 GHz RX Demo or Run Budget to inspect per-stage attribution.",
    },
    "tip_iip3": {
        "zh": "IIP3（三阶输入截点）：衡量器件抗双音三阶互调失真的线性度指标，越高越线性。",
        "en": (
            "IIP3 (Input 3rd-Order Intercept): linearity figure for two-tone IM3 distortion; "
            "higher is more linear."
        ),
    },
    "tip_sfdr": {
        "zh": (
            "SFDR（无杂散动态范围）：热噪声底限到三阶互调抬起前的可用信号范围，"
            "公式 2/3 × (IIP3 - N)。"
        ),
        "en": (
            "SFDR (Spurious-Free Dynamic Range): usable range between noise floor and IM3 spur, "
            "equal to 2/3 × (IIP3 - N)."
        ),
    },
    "tip_mds": {
        "zh": "MDS（最小可检信号）：由热噪声 kTB、级联噪声系数与所需最低信噪比决定的灵敏度底限。",
        "en": "MDS (Minimum Detectable Signal): kTB + NF + SNR_min thermal sensitivity floor.",
    },
    "tip_enob": {
        "zh": "ENOB（有效位数）：计入量化噪声与时钟孔径抖动后的 ADC 实际有效分辨率。",
        "en": (
            "ENOB (Effective Number of Bits): actual ADC resolution after quantization "
            "and clock aperture jitter."
        ),
    },
    "tip_bottleneck": {
        "zh": (
            "瓶颈级（Bottleneck Stage）：在整条链路中对噪声恶化、失真或目标超限"
            "贡献最大的那一级。"
        ),
        "en": (
            "Bottleneck Stage: the stage contributing the largest share of noise, distortion, "
            "or a failed system target."
        ),
    },
    "kpi_meas": {"zh": "当前目标 / 实测", "en": "Measured"},
    "kpi_lim": {"zh": "物理极限 / 门限", "en": "Physical Limit"},
    "kpi_mgn": {"zh": "安全裕度", "en": "Margin"},
    # Compare workspace
    "cmp_title": {"zh": "双文件对比与对齐", "en": "Compare & Align"},
    "cmp_desc": {
        "zh": "在重叠频段执行真实频率插值对比，输出差值曲线与 ±1 dB 容差走廊。",
        "en": "Interpolate two sweeps across their shared band with ±1 dB tolerance corridor.",
    },
    "lbl_base": {"zh": "基准文件（Base）", "en": "Baseline File"},
    "lbl_cand": {"zh": "对比文件（Candidate）", "en": "Candidate File"},
    "btn_compare": {"zh": "开始对比", "en": "Compare"},
    "btn_cmp_demo1": {"zh": "Hammerstad vs Kirschning", "en": "Hammerstad vs Kirschning"},
    "btn_cmp_demo2": {"zh": "CABLE1 RX vs TX（4P）", "en": "CABLE1 RX vs TX (4P)"},
    "btn_cmp_demo3": {"zh": "时延偏移仲裁示例", "en": "Port-Delay Pair"},
    "drop_base": {"zh": "拖入基准文件或输入文件名", "en": "Drop baseline or type name"},
    "drop_cand": {"zh": "拖入对比文件或输入文件名", "en": "Drop candidate or type name"},
    "plot_overlay": {"zh": "重叠频段叠加（dB）", "en": "Overlay (dB)"},
    "plot_resid": {"zh": "逐频点残差 ΔdB（含 ±1 dB 走廊）", "en": "Residual ΔdB (±1 dB)"},
    "cmp_kpi_pts": {"zh": "重叠频段", "en": "Shared Band"},
    "cmp_kpi_max": {"zh": "最大幅差", "en": "Max |ΔdB|"},
    "cmp_kpi_rms": {"zh": "均方根误差", "en": "RMS ΔdB"},
    "empty_cmp": {
        "zh": "选择两个文件，或点击上方真实重叠频段示例。",
        "en": "Pick two files or click a real overlapping demo above.",
    },
    # Contract & library
    "cnt_title": {"zh": "规格核验与样本库", "en": "Contract Specs & Library"},
    "cnt_desc": {
        "zh": "一键运行 YAML 掩模、20 工艺角 PVT 良率批验、6 项裁判自检与 2,580+ 分页样本库。",
        "en": "Run YAML masks, 20-corner PVT yield, 6-control self-test, and browse 2,580+ files.",
    },
    "card_yaml": {"zh": "YAML 规格契约核验", "en": "YAML Contract Verifier"},
    "btn_verify": {"zh": "执行核验", "en": "Verify"},
    "btn_yaml_bad": {"zh": "反例：三端口全匹配", "en": "Fail: 3-Port Match"},
    "btn_yaml_good": {"zh": "正例：BFU520 噪声", "en": "Pass: BFU520 Noise"},
    "btn_yaml_mask": {"zh": "掩模：环形缝隙回波", "en": "Mask: Ring Slot S11"},
    "card_lib": {
        "zh": "分层 Touchstone 样本库（2,580+）",
        "en": "Tiered Touchstone Library (2,580+)",
    },
    "ph_search": {"zh": "搜索文件名、分类或工艺角族…", "en": "Search filename, category, family…"},
    "opt_all_cat": {"zh": "全部分类", "en": "All"},
    "origin_all": {"zh": "全部来源", "en": "All Origins"},
    "origin_real": {"zh": "真实开源实测", "en": "Real Open-Source"},
    "origin_phys": {"zh": "物理基准库", "en": "Physics Corpus"},
    "origin_adv": {"zh": "反物理阴性对照", "en": "Adversarial"},
    "band_all": {"zh": "全频段", "en": "All Bands"},
    "band_sub6": {"zh": "≤6 GHz", "en": "≤6 GHz"},
    "band_mid": {"zh": "6–30 GHz", "en": "6–30 GHz"},
    "band_mmw": {"zh": "30 GHz+", "en": "30 GHz+"},
    "lbl_noise_only": {"zh": "仅看含噪声块", "en": "With Noise"},
    "btn_prev_page": {"zh": "上一页", "en": "Prev"},
    "btn_next_page": {"zh": "下一页", "en": "Next"},
    "port_all": {"zh": "全部端口", "en": "All P"},
    "th_file": {"zh": "文件名", "en": "File"},
    "th_cat": {"zh": "分类 / 来源", "en": "Category / Origin"},
    "th_ports": {"zh": "端口", "en": "Ports"},
    "th_freqs": {"zh": "频点", "en": "Pts"},
    "th_act": {"zh": "操作", "en": "Actions"},
    "act_inspect": {"zh": "体检", "en": "Inspect"},
    "act_base": {"zh": "基准", "en": "Base"},
    "act_cand": {"zh": "对比", "en": "Cand"},
    "raw_json": {"zh": "原始 JSON 数据", "en": "Raw JSON"},
    "selftest_title": {
        "zh": "裁判自检（6 项正反物理对照）",
        "en": "Referee Self-Test (6 Controls)",
    },
    "selftest_btn": {"zh": "立即运行自检", "en": "Run Self-Test"},
    # Right Inspector
    "ri_title": {"zh": "仪器检视器", "en": "Inspector"},
    "ri_toggle": {"zh": "折叠/展开检视器", "en": "Toggle inspector"},
    "ri_none": {"zh": "尚未加载样本文件", "en": "No active specimen"},
    "ri_leds": {"zh": "物理状态灯", "en": "Physics LEDs"},
    "led_integrity": {"zh": "完整性", "en": "Integrity"},
    "led_passivity": {"zh": "无源性", "en": "Passivity"},
    "led_reciprocity": {"zh": "互易性", "en": "Reciprocity"},
    "led_causality": {"zh": "因果性", "en": "Causality"},
    "kpi_ports": {"zh": "端口 / 频点", "en": "Ports / Pts"},
    "kpi_band": {"zh": "频率范围", "en": "Sweep Band"},
    "ri_cursor": {"zh": "游标与 Marker", "en": "Cursor & Markers"},
    "ri_cursor_idle": {"zh": "在曲线上移动或点击标定 M1/M2", "en": "Hover or click plot for M1/M2"},
    "ri_actions": {"zh": "导出与报告", "en": "Exports"},
    "btn_exp_html": {"zh": "导出离线 HTML 报告", "en": "Export Offline HTML"},
    "btn_exp_yaml": {"zh": "生成 YAML 契约模板", "en": "Generate YAML Starter"},
    "btn_copy_json": {"zh": "复制结果 JSON", "en": "Copy Result JSON"},
    # Glossary & Footer
    "glossary_title": {"zh": "射频术语白话说明", "en": "Plain-Language RF Glossary"},
    "glossary_ph": {"zh": "筛选术语…", "en": "Filter terms…"},
    "foot_brand": {"zh": "rfauto · Contract", "en": "rfauto · Contract"},
    "foot_ver": {
        "zh": "v3.0.0rc1 · Bench Dark / Lab Paper",
        "en": "v3.0.0rc1 · Bench Dark / Lab Paper",
    },
    "skip_main": {
        "zh": "跳至主内容",
        "en": "Skip to main content",
    },
    "foot_note": {
        "zh": "零求解器耦合 · 零外网依赖 · 只读安全 · Ctrl+K 搜索",
        "en": "Zero-Solver · Zero-CDN · Read-Only · Ctrl+K Search",
    },
    # Loop Bench v3.1 keys
    "palette_title": {"zh": "全局搜索与快速跳转", "en": "Global Search & Jump"},
    "palette_hint": {
        "zh": "↑↓ 选择 · Enter 打开 · Esc 关闭",
        "en": "↑↓ Navigate · Enter Open · Esc Close",
    },
    "btn_guide_quick": {"zh": "快速导览", "en": "Quick Guide"},
    "btn_reopen_guide": {"zh": "快速开始向导", "en": "Quick Start"},
    "btn_close": {"zh": "关闭", "en": "Close"},
    "guide_card_title": {"zh": "3 步快速开始", "en": "3-Step Quick Start"},
    "guide_card_lead": {
        "zh": (
            "rfauto · Contract 是面向微波与射频工程师的只读物理契约检验台："
            "无需安装 HFSS/ADS 即可体检 Touchstone 波形、预审 62 条物理极限与核验 YAML 规格。"
        ),
        "en": (
            "rfauto · Contract is a read-only RF physics contract verifier: "
            "inspect Touchstone sweeps, screen 62 physics bounds, and verify YAML specs offline."
        ),
    },
    "guide_card_s1": {
        "zh": "浏览下方 3 个真实开源样本，点击卡片直接在首页展开实时分屏 S 参数预览。",
        "en": "Pick any of the 3 real specimens below to preview split-scale S-parameters inline.",
    },
    "guide_card_s2": {
        "zh": (
            "进入「① 体检」查看记忆迹线叠加、Smith 探针、S 矩阵网格与根因建议，"
            "或在「② 极限」预审 62 条规则。"
        ),
        "en": "Open ① Inspect for memory trace, Smith probe & S-matrix, or ② Bounds for 62 rules.",
    },
    "guide_card_s3": {
        "zh": "用「③ 对比」对齐双文件残差，用「④ 契约」检索 2,580+ 样本并跑 6 项裁判自检。",
        "en": "Use ③ Compare for residual alignment and ④ Contract for 2,580+ corpus & self-test.",
    },
    "guide_card_foot": {
        "zh": "关闭后会记住偏好，随时可在右上角「快速开始向导」重新打开；按 Ctrl+K 全局秒搜。",
        "en": "Dismissal is saved locally. Reopen anytime via Quick Start. Press Ctrl+K to search.",
    },
    "demo_eyebrow": {
        "zh": "3 个零配置真实样本（无需 HFSS/ADS，点击即看分屏 S 参数）",
        "en": "3 Zero-Config Real Specimens (click to preview split-scale S-parameters)",
    },
    "demo_btn_preview": {"zh": "预览 S 参数", "en": "Preview S-Params"},
    "demo_btn_active": {"zh": "当前显示", "en": "Showing"},
    "demo_btn_open_inspect": {"zh": "进入完整体检", "en": "Open Full Inspect"},
    "demo_btn_collapse": {"zh": "收起", "en": "Collapse"},
    "demo_m_min_s11": {"zh": "最低 S11 (dB)", "en": "Min S11 (dB)"},
    "demo_m_f_dip": {"zh": "谐振频点 (GHz)", "en": "Dip Freq (GHz)"},
    "demo_m_max_s21": {"zh": "峰值 S21 (dB)", "en": "Peak S21 (dB)"},
    "demo_m_nfmin": {"zh": "最低 NFmin (dB)", "en": "Min NFmin (dB)"},
    "demo_m_shape": {"zh": "端口 / 频点", "en": "Ports / Pts"},
    "home_kpi_title": {"zh": "检验台能力概览", "en": "Workbench Coverage"},
    "home_kpi_samples": {"zh": "分层样本总数", "en": "Total Datasets"},
    "home_kpi_bounds": {"zh": "物理极限规则", "en": "Physics Bounds"},
    "home_kpi_metrics": {"zh": "动态权衡曲线", "en": "Pareto Curves"},
    "home_kpi_deps": {"zh": "外部求解器依赖", "en": "Solver Deps"},
    "home_ceilings_open": {"zh": "打开计算 →", "en": "Open →"},
    "btn_split_on": {"zh": "分屏", "en": "Split"},
    "btn_split_off": {"zh": "合屏", "en": "Overlay"},
    "card_loader": {"zh": "样本载入", "en": "Load Specimen"},
    "card_help_label": {"zh": "这是什么", "en": "What is this?"},
    "help_inspect_checks": {
        "zh": (
            "只读核验数据完整性、无源性、互易性、Triverio 滤波色散因果性、"
            "欠采样与 TDR 阶跃阻抗；不会修改源数据。"
        ),
        "en": (
            "Read-only checks for integrity, passivity, reciprocity, "
            "Triverio FDR causality, undersampling, and TDR."
        ),
    },
    "help_yaml_verify": {
        "zh": "YAML 契约将规格掩模、前提假设与物理底线写成可版本化文件，供本地与 CI 一致核验。",
        "en": (
            "Declarative YAML contracts lock spec masks, assumptions, "
            "and physical floors for reproducible checks."
        ),
    },
    "side_curves_title": {"zh": "曲线读数与范围", "en": "Curve Readouts"},
    "side_markers_title": {"zh": "Marker 与游标", "en": "Markers & Cursor"},
    "no_marker_hint": {
        "zh": "在左侧曲线点击即可标定 M1 / M2 并自动计算差值。",
        "en": "Click on the S-parameter plot to pin M1 / M2 markers.",
    },
    "insp_expand_aria": {"zh": "展开右侧检视器", "en": "Expand inspector"},
    "insp_collapse_aria": {"zh": "收起右侧检视器", "en": "Collapse inspector"},
    "bounds_kpi_total": {"zh": "规则总数", "en": "Total Rules"},
    "bounds_kpi_core": {"zh": "核心射频", "en": "Core RF"},
    "bounds_kpi_sys": {"zh": "系统链路", "en": "RF System"},
    "bounds_help": {
        "zh": "每条规则均带 Assumptions-as-Code 前置守卫，前提未满足时返回「暂不适用」避免误判。",
        "en": (
            "Every bound enforces Assumptions-as-Code guards "
            "and returns OOS instead of false positives."
        ),
    },
    "btab_stab": {"zh": "稳定性与增益", "en": "Stability & Gain"},
    "btab_lmatch": {"zh": "L 型匹配综合", "en": "L-Match Synth"},
    "ovl_stab": {"zh": "稳定圆", "en": "Stability Circles"},
    "ovl_noise": {"zh": "等噪声圆", "en": "NF Circles"},
    "ovl_q": {"zh": "等 Q 线", "en": "Const-Q"},
    "imp_title": {"zh": "复阻抗与等效元件", "en": "Impedance & Equivalent"},
    "btn_to_contract": {"zh": "生成契约并核验", "en": "Verify as Contract"},
    "btn_export_svg": {"zh": "下载 SVG", "en": "Export SVG"},
    "stab_title": {
        "zh": "Edwards-Sinsky 稳定因子 μ / μ' 与增益天花板",
        "en": "Edwards-Sinsky μ / μ' Stability & Gain Ceilings",
    },
    "stab_help": {
        "zh": (
            "μ ≥ 1 且 μ' ≥ 1（严格大于 1）为二端口外部无条件稳定充要条件；"
            "MAG / MSG 与 Mason U 给出无源匹配与理想单向化理论增益上限。"
        ),
        "en": (
            "μ and μ' strictly above 1 guarantee unconditional 2-port stability; "
            "MAG/MSG and Mason U give exact passive-match and unilateral gain ceilings."
        ),
    },
    "stab_na": {
        "zh": "仅二端口网络支持稳定因子与 MAG / MSG 分析。",
        "en": "Stability & gain ceilings apply to 2-port networks only.",
    },
    "lm_title": {
        "zh": "L 型无耗阻抗匹配综合（Pozar §5.2）",
        "en": "L-Section Lossless Matching (Pozar §5.2)",
    },
    "lm_help": {
        "zh": (
            "读取实测 S11(f0) 复阻抗，纯解析求解全部可行二元件 L 型拓扑，"
            "绘制 Smith 圆图轨迹并计算精确宽带匹配前后回波损耗。"
        ),
        "en": (
            "Reads measured S11(f0), synthesizes exact 2-element L-networks, "
            "plots Smith trajectories, and computes broadband matched S11."
        ),
    },
    "lm_freq_lbl": {"zh": "目标匹配频率 (GHz)", "en": "Target Freq (GHz)"},
    "lm_btn_run": {"zh": "综合匹配网络", "en": "Synthesize"},
    "lm_pick_sol": {"zh": "选择拓扑方案", "en": "Select Topology"},
    "lm_before": {"zh": "匹配前 S11", "en": "Before S11"},
    "lm_after": {"zh": "匹配后 S11", "en": "After S11"},
    "lm_smith_t": {"zh": "匹配轨迹（Smith 圆图）", "en": "Matching Trajectory (Smith)"},
    "lm_sweep_t": {"zh": "匹配前后宽带 S11 对比", "en": "Broadband Before / After S11"},
    "lm_q_lbl": {"zh": "有载 Q", "en": "Loaded Q"},
    "lm_bw_lbl": {"zh": "-10 dB 带宽", "en": "-10 dB BW"},
    "bounds_assumptions": {"zh": "已核验前置假设", "en": "Verified Assumptions"},
    "bounds_design_pt": {"zh": "当前设计点", "en": "Design Point"},
    "bounds_pareto_count": {"zh": "含权衡曲线", "en": "Pareto Curves"},
    "cmp_pair_lbl": {"zh": "查看端口对", "en": "Port Pair"},
    "cmp_matrix_t": {"zh": "全矩阵端口对偏差汇总", "en": "Per-Pair Discrepancy Matrix"},
    "cmp_delay_lbl": {"zh": "估计参考面时延偏移", "en": "Est. Port Delay Offset"},
    "th_pair": {"zh": "端口对", "en": "Pair"},
    "th_max_diff": {"zh": "最大幅差", "en": "Max |ΔdB|"},
    "th_rms_diff": {"zh": "均方根差", "en": "RMS ΔdB"},
    "th_phase_diff": {"zh": "最大相差", "en": "Max Δ°"},
    "cnt_tab_single": {"zh": "单文件 YAML 核验", "en": "Single-File YAML"},
    "cnt_tab_batch": {"zh": "多工艺角批验与良率", "en": "Corner Yield Batch"},
    "mask_add_title": {"zh": "快速添加频段掩模", "en": "Visual Mask Builder"},
    "mask_add_btn": {"zh": "+ 添加并核验", "en": "+ Add & Verify"},
    "batch_demo_btn": {
        "zh": "载入 6 工艺角微带模型族",
        "en": "Load 6-Corner Microstrip",
    },
    "batch_pvt20_btn": {
        "zh": "载入 20 工艺角 5G 滤波器族",
        "en": "Load 20-Corner 5G BPF",
    },
    "batch_drop_t": {
        "zh": "拖入或多个选择本地工艺角 .sNp 文件",
        "en": "Drop or select multiple corner .sNp files",
    },
    "batch_kpi_yield": {"zh": "批验良率", "en": "Yield"},
    "batch_kpi_lcb": {"zh": "95% 置信下界", "en": "LCB95"},
    "batch_kpi_cpk": {"zh": "制程能力 Cpk", "en": "Cpk"},
    "batch_kpi_worst": {"zh": "最差裕度", "en": "Worst Margin"},
    "batch_cloud_t": {"zh": "多工艺角包络叠加与禁区掩模", "en": "Corner Envelope & Masks"},
    "batch_table_t": {"zh": "逐工艺角核验明细", "en": "Per-Corner Results"},
    "th_corner": {"zh": "工艺角文件", "en": "Corner"},
    "th_worst_mgn": {"zh": "最差裕度", "en": "Worst Margin"},
    "batch_empty": {
        "zh": "点击上方加载 6/20 工艺角示例，或拖入本地多份工艺角 .sNp 文件。",
        "en": "Load a 6/20-corner demo above or drop local corner .sNp files.",
    },
    # Toasts
    "toast_loaded": {"zh": "已完成体检", "en": "Inspection complete"},
    "toast_mem_pinned": {"zh": "已保存记忆迹线", "en": "Memory trace pinned"},
    "toast_mem_cleared": {"zh": "已清除记忆迹线", "en": "Memory trace cleared"},
    "toast_exported": {"zh": "文件已生成并下载", "en": "Export downloaded"},
    "toast_copied": {"zh": "已复制到剪贴板", "en": "Copied to clipboard"},
    "toast_need_file": {"zh": "请先加载一个样本文件", "en": "Load a specimen first"},
    "toast_need_pair": {"zh": "请同时指定基准和对比文件", "en": "Select both files first"},
    "toast_bad_json": {"zh": "JSON 格式有误", "en": "Invalid JSON syntax"},
    "toast_loading": {"zh": "正在计算…", "en": "Computing…"},
    # Inline plain-language hover tooltips (?)
    "tip_passivity": {
        "zh": (
            "无源性：不供电的器件不能凭空产生能量（最大奇异值 σmax ≤ 1）。"
            "若超限，常见于网格未收敛或误把有源器件标成无源。"
        ),
        "en": (
            "Passivity: passive networks cannot create power (sigma_max ≤ 1). "
            "Values above 1 suggest unconverged mesh or an active device."
        ),
    },
    "tip_reciprocity": {
        "zh": "互易性：常规无源对称介质网络满足 S = S^T；铁氧体隔离器、环形器与放大器除外。",
        "en": (
            "Reciprocity: standard passive media obey S = S^T "
            "(isolators, circulators, and amplifiers exempt)."
        ),
    },
    "tip_causality": {
        "zh": "因果性：响应不能早于激励出现；当扫频带宽过窄不足以判定时，会诚实标为暂不适用。",
        "en": "Causality: output cannot precede input; narrow sweeps return OUT_OF_SCOPE honestly.",
    },
    "tip_smith": {
        "zh": "Smith 圆图：将复数反射系数画在单位圆内，越靠近圆心表示阻抗越接近 50 Ω 匹配。",
        "en": (
            "Smith Chart: plots complex reflection inside the unit circle; "
            "closer to center means closer to 50 Ohm."
        ),
    },
    "tip_tdr": {
        "zh": "TDR 阶跃阻抗：将频域 S11 变换到时域，直观定位传输线上阻抗突变与连接器反射点。",
        "en": (
            "TDR Step Impedance: transforms S11 to time domain "
            "to locate impedance discontinuities."
        ),
    },
    "tip_pareto": {
        "zh": (
            "Pareto 权衡曲线：展示物理极限下两个核心指标"
            "（如带宽与回波损耗）不可同时突破的理论边界。"
        ),
        "en": (
            "Pareto Curve: theoretical boundary showing the best simultaneous "
            "trade-off between two RF specs."
        ),
    },
    "tip_pvt_yield": {
        "zh": "PVT 良率：统计全部工艺角文件同时满足规格掩模的比例，并给出 95% 置信下界与 Cpk。",
        "en": (
            "PVT Yield: fraction of corner files passing all spec masks, "
            "with 95% Clopper-Pearson LCB and Cpk."
        ),
    },
    # Loop Bench v4.0: Feasibility Polytope & RFPack v2 Inspector
    "poly_title": {
        "zh": "可行域多胞体与 Chebyshev 球",
        "en": "Feasibility Polytope & Chebyshev Ball",
    },
    "poly_desc": {
        "zh": "联合 62 条 SymPy 物理极限构建保守半空间，求解最大内接球并复核零误报。",
        "en": (
            "Synthesizes conservative half-spaces across all 62 SymPy bounds with "
            "max inscribed Chebyshev ball and zero-FP back-check."
        ),
    },
    "poly_demo_btn": {"zh": "载入 3.5 GHz 窄带示例", "en": "Load 3.5 GHz Demo"},
    "poly_run_btn": {"zh": "求解多胞体", "en": "Solve Polytope"},
    "poly_empty": {
        "zh": "点击「载入 3.5 GHz 窄带示例」或调整参数求解 2D 切片与先验参考点叠加。",
        "en": "Click Load 3.5 GHz Demo or adjust inputs to render certified 2D slices.",
    },
    "poly_lbl_fghz": {"zh": "中心频率 (GHz)", "en": "Center f0 (GHz)"},
    "poly_lbl_fbw": {"zh": "相对带宽 FBW", "en": "Fractional BW"},
    "poly_lbl_er": {"zh": "介电常数 εr", "en": "Substrate εr"},
    "poly_lbl_loss": {"zh": "插损预算 (dB)", "en": "Loss Budget (dB)"},
    "poly_kpi_r": {"zh": "最大内接球半径", "en": "Chebyshev Radius"},
    "poly_kpi_hs": {"zh": "保守半空间数", "en": "Half-Spaces"},
    "poly_kpi_bv": {"zh": "62 规则复核", "en": "62-Bound Check"},
    "poly_kpi_fp": {"zh": "误报数", "en": "False Positives"},
    "tip_polytope": {
        "zh": (
            "Chebyshev 球：可行域多胞体内能容纳的最大内接球，球心距离全部保守边界最远；"
            "所有球心与顶点均回代 62 条原始规则复核。"
        ),
        "en": (
            "Chebyshev Ball: largest inscribed ball inside the conservative polytope; "
            "center and slice vertices are back-checked against all 62 bounds."
        ),
    },
    "cnt_tab_rfpack": {"zh": "RFPack v2 证据包", "en": "RFPack v2 Bundle"},
    "rfpack_title": {"zh": "RFPack v2 证据包审阅器", "en": "RFPack v2 Bundle Inspector"},
    "rfpack_desc": {
        "zh": "本地只读校验 SHA-256 与清单，展开全部 v1 及 v2 载荷字段（不上传外部）。",
        "en": "Read-only SHA-256 and manifest check displaying all v1 and v2 payload blocks.",
    },
    "rfpack_drop_t": {"zh": "拖入或选择 .rfpack.zip 文件", "en": "Drop or pick .rfpack.zip bundle"},
    "rfpack_empty": {
        "zh": "拖入由 rfauto-contract 或 rfauto-helm 生成的 .rfpack.zip 证据包即可检视全部载荷。",
        "en": "Drop a .rfpack.zip bundle from rfauto-contract or rfauto-helm to inspect payloads.",
    },
    "rfpack_kpi_sha": {"zh": "SHA-256 校验", "en": "SHA-256 Check"},
    "rfpack_kpi_keys": {"zh": "载荷块总数", "en": "Payload Blocks"},
    "rfpack_kpi_v2": {"zh": "v2 扩展字段", "en": "v2 Blocks"},
    "rfpack_kpi_schema": {"zh": "清单版本", "en": "Manifest Schema"},
    "tip_rfpack": {
        "zh": (
            "RFPack 证据包：中立的 .rfpack.zip 归档格式，打包 S 参数、SHA-256 校验、"
            "契约报告、精度证书及热漂移、伴随梯度、远场等 v2 可选载荷。"
        ),
        "en": (
            "RFPack Bundle: neutral .rfpack.zip archive carrying S-parameters, SHA-256 hash, "
            "contract report, accuracy certificate, and optional v2 payloads."
        ),
    },
    # Loop Bench v5.x Suite keys
    "nav_v5": {"zh": "签核", "en": "Signoff"},
    "v5_title": {"zh": "Loop Bench v5.x 专项签核", "en": "Loop Bench v5.x Signoff Suite"},
    "v5_sub": {
        "zh": "只读 · SI/PI 瀑布 · 多物理场切片 · RFPack v3 · PDN · X-Param · Fleet · 形式化证明",
        "en": "Read-only · Waterfall · Multiphysics · RFPack v3 · PDN · X-Param · Fleet · Proof",
    },
    "v5_tab_sipi": {"zh": "SI/PI PAM4", "en": "SI/PI PAM4"},
    "v5_tab_mp": {"zh": "多物理场切片", "en": "Multiphysics Slice"},
    "v5_tab_rpv3": {"zh": "RFPack v3（10 键）", "en": "RFPack v3 (10 Keys)"},
    "v5_tab_pdn": {"zh": "PDN", "en": "PDN"},
    "v5_tab_xparam": {"zh": "Load-Pull / X-Param", "en": "Load-Pull / X-Param"},
    "v5_tab_fleet": {"zh": "Fleet 联合良率", "en": "Fleet Yield"},
    "v5_tab_formal": {"zh": "formal_proof", "en": "formal_proof"},
    "v5_btn_sipi": {"zh": "运行 112G PAM4 演示", "en": "Run 112G PAM4 Demo"},
    "v5_btn_sipi_opt": {"zh": "高损通道联合均衡 + 瀑布图", "en": "Optimize EQ + Waterfall"},
    "v5_tip_sipi": {"zh": "COM / ERL / 脉冲响应瀑布", "en": "COM / ERL / Pulse Waterfall"},
    "v5_btn_mp_ok": {"zh": "合规切片示例", "en": "Valid Slice Demo"},
    "v5_btn_mp_bad": {"zh": "击穿违约样例 (exit 2)", "en": "Breakdown Violation (exit 2)"},
    "v5_mp_temp": {"zh": "温度", "en": "Temp"},
    "v5_mp_vm": {"zh": "应力", "en": "Stress"},
    "v5_mp_ruze": {"zh": "Ruze 形变", "en": "Ruze RMS"},
    "v5_mp_mp": {"zh": "微放电裕量", "en": "Multipactor"},
    "v5_btn_rpv3_ok": {"zh": "载入 10 键演示包", "en": "Load 10-Key Demo Bundle"},
    "v5_btn_rpv3_bad": {"zh": "篡改与击穿负例 (exit 2)", "en": "Tamper / Breakdown (exit 2)"},
    "v5_rpv3_kpi_keys": {"zh": "已存在键数", "en": "Keys Present"},
    "v5_rpv3_kpi_status": {"zh": "整包判决", "en": "Overall Verdict"},
    "v5_btn_pdn": {"zh": "运行 PDN 阻抗签核演示", "en": "Run PDN Signoff Demo"},
    "v5_tip_pdn": {"zh": "目标阻抗与反谐振峰", "en": "Target Z & Anti-Resonance"},
    "v5_btn_xp_ok": {"zh": "合法 X 参数样例", "en": "Valid X-Param Demo"},
    "v5_btn_xp_bad": {"zh": "能量违约样例 (exit 2)", "en": "Energy Violation (exit 2)"},
    "v5_btn_fleet": {"zh": "计算联合角点 + MC 良率", "en": "Run Joint Corner+MC Yield"},
    "v5_tip_fleet": {"zh": "Clopper-Pearson 下置信界", "en": "Clopper-Pearson Lower Bound"},
    "v5_btn_fp_ok": {"zh": "可行见证证明", "en": "Feasible Witness Proof"},
    "v5_btn_fp_bad": {"zh": "不可行 UNSAT Core", "en": "Infeasible UNSAT Core"},
    "tip_v5_signoff": {
        "zh": (
            "只读专项签核工作区：整合 SI/PI 均衡瀑布图、"
            "热弹-Ruze-微放电切片及 RFPack v3 十键检视。"
        ),
        "en": (
            "Read-only signoff suite: COM waterfall, "
            "multiphysics slice, and RFPack v3 10-key view."
        ),
    },
    "tip_com_waterfall": {
        "zh": (
            "脉冲响应瀑布图：上方对比均衡前后单比特脉冲，"
            "下方展示前光标/主光标/后光标残余 ISI 幅度。"
        ),
        "en": (
            "Pulse waterfall: top compares no-EQ vs equalized pulse; "
            "bottom shows cursor ISI bars."
        ),
    },
    "tip_mp_slice": {
        "zh": (
            "多物理场耦合切片：在同一 2D 网格查看温度、"
            "von Mises 热应力、Ruze 表面形变及微放电安全裕量。"
        ),
        "en": (
            "Coupled 2D slice of temperature, von Mises stress, "
            "Ruze RMS, and multipactor margin."
        ),
    },
    "tip_rfpack_v3": {
        "zh": (
            "RFPack v3 十键检视器：逐键校验 10 个扩展 JSON 载荷的 "
            "SHA-256 指纹与硬物理判决（exit 2 禁绕过）。"
        ),
        "en": (
            "RFPack v3 inspector: checks SHA-256 and exit-code verdicts "
            "for all 10 §15.1 payloads."
        ),
    },
}

CHECK_LABELS: dict[str, dict[str, str]] = {
    "checks.forensics.integrity": {"zh": "数据完整性", "en": "Data Integrity"},
    "checks.forensics.passivity": {"zh": "无源性检验", "en": "Passivity"},
    "checks.forensics.reciprocity": {"zh": "互易性检验", "en": "Reciprocity"},
    "checks.causality": {"zh": "因果性检验", "en": "Causality"},
    "checks.undersampling": {"zh": "欠采样检测", "en": "Undersampling"},
    "checks.tdr": {"zh": "TDR 阻抗分析", "en": "TDR Impedance"},
}

GLOSSARY: list[dict[str, str]] = [
    {
        "term_zh": "S11（回波损耗 / 反射）",
        "term_en": "S11 (Return Loss)",
        "desc_zh": "信号打到端口 1 后被反射回来的比例；越负（如 -15 dB）匹配越好。",
        "desc_en": "Power reflected at port 1; more negative (e.g. -15 dB) means better match.",
    },
    {
        "term_zh": "S21（插入损耗 / 增益）",
        "term_en": "S21 (Insertion Loss / Gain)",
        "desc_zh": "信号从端口 1 传到端口 2 的大小；无源器件 ≤ 0 dB，放大器大于 0 dB。",
        "desc_en": "Forward transmission port 1 to 2; ≤ 0 dB passive, positive for amplifier.",
    },
    {
        "term_zh": "VSWR（电压驻波比）",
        "term_en": "VSWR",
        "desc_zh": "衡量匹配好坏的常见指标；1.0 为理想匹配，VSWR ≤ 2.0 约对应 S11 ≤ -9.5 dB。",
        "desc_en": "Match quality ratio; 1.0 ideal, ≤ 2.0 corresponds roughly to S11 ≤ -9.5 dB.",
    },
    {
        "term_zh": "Smith 圆图",
        "term_en": "Smith Chart",
        "desc_zh": "把复数反射系数画在单位圆内的经典工具；越靠近圆心代表阻抗越接近 50 Ω。",
        "desc_en": "Complex reflection chart; closer to the center means closer to 50 Ohm.",
    },
    {
        "term_zh": "无源性（Passivity）",
        "term_en": "Passivity",
        "desc_zh": "无源器件不能凭空产生能量（最大奇异值 ≤ 1）。若异常大于 1，常见于网格未收敛。",
        "desc_en": "Passive networks cannot create power (sigma_max ≤ 1).",
    },
    {
        "term_zh": "互易性（Reciprocity）",
        "term_en": "Reciprocity",
        "desc_zh": "常规无源对称介质网络满足 S = S^T；铁氧体隔离器、环形器和放大器除外。",
        "desc_en": "Standard passive media obey S = S^T (isolators/circulators/amps exempt).",
    },
    {
        "term_zh": "因果性（Causality）",
        "term_en": "Causality",
        "desc_zh": "响应不能早于激励出现；带宽过窄时本工具会诚实标为「暂不适用」而不是误报。",
        "desc_en": "Output cannot precede input; narrow sweeps return OOS instead of guessing.",
    },
    {
        "term_zh": "TDR（时域反射阻抗）",
        "term_en": "TDR (Step Impedance)",
        "desc_zh": "把频域 S11 变换到时域，直观看出传输线上哪里阻抗突变或接触不良。",
        "desc_en": "Transforms S11 to time domain to spot impedance discontinuities.",
    },
    {
        "term_zh": "混合模（SDD / SCD）",
        "term_en": "Mixed-Mode (SDD / SCD)",
        "desc_zh": "高速差分 4 端口指标：SDD21 是差模传输，SCD21 衡量有多少信号串成了共模干扰。",
        "desc_en": "4-port differential metric: SDD21 is thru, SCD21 measures mode conversion.",
    },
    {
        "term_zh": "Doherty 回退效率",
        "term_en": "Doherty Back-Off Efficiency",
        "desc_zh": "主/辅功放负载调制在 6 dB 回退处维持 78.54% 理想峰值效率（Raab 1987）。",
        "desc_en": "Load modulation holds 78.54% ideal drain efficiency at 6 dB output back-off.",
    },
    {
        "term_zh": "Fraunhofer 远场距离",
        "term_en": "Fraunhofer Far-Field",
        "desc_zh": "口径天线暗室远场判定门限 2D²/λ，保证中心与边缘球面波相位差 ≤ 22.5°。",
        "desc_en": "2D²/λ criterion keeping spherical wavefront phase taper ≤ 22.5°.",
    },
    {
        "term_zh": "IIP3（三阶输入截点）",
        "term_en": "IIP3 (Input Third-Order Intercept)",
        "desc_zh": "衡量接收机或放大器抗双音三阶互调失真的线性度指标；数值越高线性度越好。",
        "desc_en": (
            "Hypothetical input power where IM3 equals fundamental output; "
            "higher values indicate better linearity."
        ),
    },
    {
        "term_zh": "SFDR（无杂散动态范围）",
        "term_en": "SFDR (Spurious-Free Dynamic Range)",
        "desc_zh": "从噪声底限到三阶互调杂散抬起前的可用信号跨度，定义为 2/3 × (IIP3 - N)。",
        "desc_en": (
            "Usable range between thermal noise floor and emerging IM3 distortion: "
            "2/3 × (IIP3 - N)."
        ),
    },
    {
        "term_zh": "MDS（最小可检信号）",
        "term_en": "MDS (Minimum Detectable Signal)",
        "desc_zh": "热噪声 kTB 叠加级联噪声系数与解调最低信噪比决定的接收机灵敏度下界。",
        "desc_en": (
            "Thermal sensitivity lower bound computed as 10log10(kTB) + NF + SNR_min."
        ),
    },
    {
        "term_zh": "ENOB（有效位数）",
        "term_en": "ENOB (Effective Number of Bits)",
        "desc_zh": "同时考虑理想量化噪声与采样时钟孔径抖动后，ADC 实际能达到的有效分辨率位数。",
        "desc_en": (
            "Effective ADC resolution combining ideal quantization noise and clock aperture jitter."
        ),
    },
    {
        "term_zh": "瓶颈级（Bottleneck Stage）",
        "term_en": "Bottleneck Stage",
        "desc_zh": "整条级联链路中对噪声系数恶化、三阶互调失真或未达标项贡献最大的一级器件。",
        "desc_en": (
            "Stage in a cascaded chain causing the largest excess noise, IM3 distortion, "
            "or failed target margin."
        ),
    },
    {
        "term_zh": "Chebyshev 球（可行域多胞体）",
        "term_en": "Chebyshev Ball (Feasibility Polytope)",
        "desc_zh": "多维物理约束交集内能容纳的最大内接球，用来衡量最稳健的先验设计中心与裕度。",
        "desc_en": (
            "Largest inscribed ball inside the intersection of conservative physics half-spaces, "
            "identifying the most robust nominal target."
        ),
    },
    {
        "term_zh": "RFPack v2 证据包",
        "term_en": "RFPack v2 Bundle",
        "desc_zh": "跨仓中立 .rfpack.zip 归档，绑定 S 参数、SHA-256 指纹与契约/梯度/热漂移等载荷。",
        "desc_en": (
            "Neutral .rfpack.zip archive binding S-parameters, SHA-256 checksum, "
            "and optional v2 payloads such as gradients and thermal drift."
        ),
    },
    {
        "term_zh": "暂不适用（Out of Scope）",
        "term_en": "Out of Scope",
        "desc_zh": "当数据缺少必要前提或带宽不足时主动弃权，宁可不判也不制造误杀。",
        "desc_en": "Honest abstention when required physical assumptions or bandwidth are missing.",
    },
    {
        "term_zh": "形式化不可行核（UNSAT Core）",
        "term_en": "UNSAT Core (Formal Proof)",
        "desc_zh": "当多条物理与规格约束同时无法满足时，由证明器提取的最小冲突约束子集。",
        "desc_en": (
            "Minimal conflicting constraint subset extracted when a spec is provably infeasible."
        ),
    },
    {
        "term_zh": "X 参数（非线性谐波散射）",
        "term_en": "X-Parameters",
        "desc_zh": "表征器件在大信号谐波激励下的入射/散射波关系，需满足能量守恒。",
        "desc_en": "Large-signal harmonic wave scattering model subject to energy conservation.",
    },
    {
        "term_zh": "COM 脉冲响应瀑布图",
        "term_en": "COM Pulse-Response Waterfall",
        "desc_zh": (
            "同步展示均衡前后单比特脉冲曲线及前/主/后光标 ISI 柱状分布，"
            "用于快速评估 CTLE/FFE/DFE 抑制残余码间串扰的效果。"
        ),
        "desc_en": (
            "Compares no-EQ vs equalized single-bit pulse and cursor ISI amplitudes "
            "across pre/main/post offsets."
        ),
    },
    {
        "term_zh": "微放电安全裕量（Multipactor Margin）",
        "term_en": "Multipactor Margin",
        "desc_zh": (
            "真空腔体或波导间隙内射频击穿阈值功率相对工作功率的 dB 裕量；"
            "低于 0 dB 表示击穿（exit_code=2）。"
        ),
        "desc_en": (
            "dB margin between vacuum RF breakdown threshold and operating power; "
            "below 0 dB signals breakdown (exit_code=2)."
        ),
    },
]

RCA_LABELS: dict[str, dict[str, Any]] = {
    "PASSIVITY_VNA_RIPPLE": {
        "summary_zh": "VNA 实测存在轻微无源性越界波动",
        "summary_en": "Minor VNA passivity ripple slightly above unity.",
        "actions_zh": [
            "复测前先核查 SOLT/TRL 校准件与测试线缆漂移。",
            "切勿静默执行 Enforce Passivity 掩盖夹具误差。",
        ],
        "actions_en": [
            "Verify SOLT/TRL calibration kit and cable drift before re-measuring.",
            "Do NOT silently enforce passivity to mask fixture errors.",
        ],
    },
    "PASSIVITY_UNCONVERGED_MESH": {
        "summary_zh": "检测到能量大于 1，违背无源能量守恒",
        "summary_en": "Artificial power gain violates passive energy conservation.",
        "actions_zh": [
            "若该器件是有源放大器/振荡器，请在契约中设置 device.passive: false。",
            "否则请加密电磁网格 Delta-S 并排查端口/边界反射。",
        ],
        "actions_en": [
            "If this is an active amplifier/oscillator, set device.passive: false.",
            "Otherwise tighten EM mesh Delta-S and inspect port/boundary reflections.",
        ],
    },
    "BANDWIDTH_TOO_NARROW_CAUSALITY": {
        "summary_zh": "扫频带宽过窄，无法得出确定的因果性结论",
        "summary_en": "Bandwidth too narrow for conclusive FDR causality check.",
        "actions_zh": [
            "将扫频范围向低频 DC 方向和/或更高 f_max 延伸后再做因果签核。",
        ],
        "actions_en": [
            "Extend sweep closer to DC and/or higher f_max for rigorous causality signoff.",
        ],
    },
    "NON_CAUSAL_TDR_PRECURSOR": {
        "summary_zh": "色散或因果拟合残差超出容差门限",
        "summary_en": "Dispersion / causality residual exceeded tolerance.",
        "actions_zh": [
            "在电磁求解器中开启因果介质模型（如 Djordjevic-Sarkar）。",
            "检查插值扫频 / 快速扫频精度及低频覆盖情况。",
        ],
        "actions_en": [
            "Enable causal dielectric materials (Djordjevic-Sarkar) in the EM solver.",
            "Check interpolation/fast-sweep accuracy and low-frequency DC coverage.",
        ],
    },
    "UNDERSAMPLED_HIDDEN_RESONANCE": {
        "summary_zh": "扫频步长可能跳过尖锐谐振峰或产生相位混叠",
        "summary_en": "Sweep grid may skip a sharp resonance or alias phase delay.",
        "actions_zh": [
            "在告警频点附近加密频率步长（推荐使用自适应扫频）。",
        ],
        "actions_en": [
            "Refine frequency step around the flagged frequency (use adaptive sweep).",
        ],
    },
    "HARD_PHYSICS_BOUND_VIOLATION": {
        "summary_zh": "目标规格超出物理极限红线",
        "summary_en": "Target spec exceeds a hard physical bound.",
        "actions_zh": [
            "放宽目标指标，或调整器件拓扑/尺寸/带宽预算。",
        ],
        "actions_en": [
            "Relax target spec or revise device topology/volume/bandwidth budget.",
        ],
    },
    "DUAL_SOLVER_PORT_DELAY_OR_FLIP": {
        "summary_zh": "主/次求解器结果偏差超出容差范围",
        "summary_en": "Primary and secondary solvers diverge beyond tolerance.",
        "actions_zh": [
            "核查端口去嵌参考面、网格收敛性及介质参数设置。",
        ],
        "actions_en": [
            "Audit port de-embedding planes, mesh convergence, and dielectric models.",
        ],
    },
    "MASK_SPEC_MARGIN_DEFICIT": {
        "summary_zh": "部分规格掩模未达标，存在负安全裕度",
        "summary_en": "One or more declarative spec masks failed with negative margin.",
        "actions_zh": [
            "优先调整最差频点附近的几何尺寸或匹配网络以恢复裕度。",
        ],
        "actions_en": [
            "Tune geometry or matching around the worst failing band to recover margin.",
        ],
    },
}
