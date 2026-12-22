# 系统架构与模块化设计规格（Architecture Specification）

## 1. 架构总原则：六边形解耦 + 零求解器/零 LLM 红线

`rf-contract` 采用严格的**分层解耦 + 协议注册表（Hexagonal / Plugin Architecture）**设计：

```text
                       ┌─────────────────────────────────────────────┐
                       │              交付入口层 (Interfaces)          │
                       │  CLI (Typer) | pytest Plugin | GitHub Action │
                       │  Python API  | Optional MCP Server & SKILL   │
                       └──────────────────────┬──────────────────────┘
                                              │
                       ┌──────────────────────▼──────────────────────┐
                       │           编排与基准层 (Engine & Bench)       │
                       │   ContractRunner | SuiteValidator | Scorer   │
                       │   (Pass@k, Pass^k, Continuous Margin, RLVR)  │
                       └──────┬───────────────┬───────────────┬──────┘
                              │               │               │
           ┌──────────────────▼───┐   ┌───────▼────────┐   ┌──▼──────────────────┐
           │ 事前物理极限 (bounds/) │   │ 事后核验 (checks/)│   │ 报告渲染 (reporters/) │
           │ BoundRegistry        │   │ CheckRegistry  │   │ JSON / Rich CLI     │
           │ - network_axioms     │   │ - mask_assert  │   │ Markdown PR Diff    │
           │ - bode_fano          │   │ - forensics    │   │ Single-File HTML    │
           │ - nevanlinna_pick    │   │ - causality    │   │ JUnit XML           │
           │ - chu_harrington     │   │ - undersample  │   │                     │
           │ - active_two_port    │   │ - corners      │   │                     │
           │ - friis_noise        │   │ - arbitration  │   │                     │
           │ - cohn_loss          │   │                │   │                     │
           └──────────┬───────────┘   └───────┬────────┘   └─────────────────────┘
                      │                       │
           ┌──────────▼───────────────────────▼──────────────────────────────────┐
           │                核心领域模型与 I/O 适配层 (core/ & io/)                │
           │  Pydantic v2 ContractSpec | Measurement/CheckResult | NetworkData   │
           │  SI Unit Parser | Relative Path Resolver | Touchstone Adapter       │
           └─────────────────────────────────────────────────────────────────────┘
```

### 强边界约束（Dependency Rules）
1. `core/` 不得依赖 `io/`, `bounds/`, `checks/`, `engine/`, `reporters/`, `integrations/` 或 `scikit-rf`。仅依赖标准库、`pydantic`、`numpy`。
2. `io/` 是**唯一允许直接 `import skrf`**（或其他文件格式解析库）的适配层（例外：`checks/causality.py` 如使用 `skrf.VectorFitting`，也应封装在可替换适配器函数中）。下游所有 `bounds/` 与 `checks/` 仅消费不可变的 `NetworkData` 对象（频率数组 `freq_hz: np.ndarray`、复数 S 参数张量 `s: np.ndarray` 形状 `(F, N, N)`、端口参考阻抗 `z0: np.ndarray` 及来源元信息）。
3. `bounds/` 与 `checks/` 中的每条规则都是无状态、可独立单元测试的纯函数/类，遵循统一 Protocol，并通过 Registry 动态发现，支持未来社区第三方插件扩展（如未来的 `OpenCAT` 耦合矩阵诊断插件）。
4. `engine/` 绝不执行 `subprocess` 调用外部商业或开源电磁求解器。
5. `integrations/mcp_server.py` 必须通过可选依赖 `[mcp]` 延迟导入，确保未安装 MCP SDK 时主包和 CLI 正常运行。

---

## 2. 目录结构契约

```text
rf-contract/
├── pyproject.toml                  # Apache-2.0, 轻量依赖, CLI & pytest11 entry points
├── README.md                       # 60 秒 Quickstart + 15 行 YAML 示例
├── .github/workflows/ci.yml        # CI 流水线骨架
├── docs/
│   ├── DESIGN_RATIONALE.md         # 战略定位、竞品审计与跨领域借鉴
│   ├── ARCHITECTURE.md             # 本文件：分层架构、协议与接口契约
│   ├── MATHEMATICAL_SPEC.md        # 物理极限、S 参数取证、仲裁数学定义与自检
│   ├── BENCHMARK_ALIGNMENT.md      # 未来 L1-L3 RF Benchmark 与 RLVR 原生设计
│   ├── FIDELITY.md                 # 透明验证层级、前提清单与已知盲区
│   └── ROADMAP_AND_TASKS.md        # M0-M5 里程碑任务与验收命令
├── schemas/
│   └── rf_contract_v0_1.schema.json
├── skills/
│   └── rf-contract/
│       └── SKILL.md                # 内置 Agent Skill 规范（兼容 Claude/Gemini/Codex）
├── examples/
│   ├── passive_filter_3p5ghz/
│   │   └── rf-contract.yaml
│   ├── active_lna_small_signal/
│   │   └── rf-contract.yaml
│   └── benchmark_task_card/
│       └── rf-contract.yaml
├── src/
│   └── rf_contract/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── enums.py            # VerdictTier, CheckStatus, DeviceTopology, BenchmarkTier
│       │   ├── units.py            # 物理单位解析（Hz/kHz/MHz/GHz, dB, ns, ps, Ohm, mm/um/mil）
│       │   ├── models.py           # ContractSpec, CheckResult, ContractReport, NetworkData
│       │   └── protocols.py        # BoundRule, CheckRule, Reporter 抽象协议
│       ├── io/
│       │   ├── __init__.py
│       │   ├── contract_loader.py  # YAML 解析 + 相对路径锚定 + JSON Schema 校验
│       │   └── touchstone.py       # .sNp 加载为 NetworkData（含多端口 Z0 与元数据）
│       ├── bounds/
│       │   ├── __init__.py
│       │   ├── registry.py
│       │   ├── network_axioms.py   # 无耗互易三端口不可能定理等网络公理
│       │   ├── bode_fano.py        # 经典 RC/RL 解析 Bode-Fano 界
│       │   ├── nevanlinna_pick.py  # 任意离散 .s1p 负载的 Pick 矩阵正半定可行性检验
│       │   ├── chu_harrington.py   # 带地平面/自由空间守卫的 Chu/Thal 电小天线界
│       │   ├── active_two_port.py  # K, mu, MAG, MSG, Mason U 有源小信号精确不变量
│       │   ├── friis_noise.py      # 级联 Friis 噪声系数下界
│       │   └── cohn_loss.py        # Tier 3 窄带有限 Qu 滤波器插损理想参考
│       ├── checks/
│       │   ├── __init__.py
│       │   ├── registry.py
│       │   ├── mask_assertions.py  # 通带/阻带/纹波/群时延/相位平衡掩模与精确裕度
│       │   ├── forensics.py        # 无源性、互易性、数据完整性
│       │   ├── causality.py        # 因果有理拟合残差代理检验（防带限截断误报）
│       │   ├── undersampling.py    # 欠采样窄陷波/相位跳变探测
│       │   ├── corners.py          # 多工艺角批量评估与良率统计
│       │   └── arbitration.py      # 主/次求解器跨引擎差异仲裁
│       ├── engine/
│       │   ├── __init__.py
│       │   └── runner.py           # ContractRunner: Bounds -> Specs -> Forensics -> Corners -> Arbitration
│       ├── benchmark/
│       │   ├── __init__.py
│       │   ├── validator.py        # 题库发布前批量物理可行性与 Schema 体检
│       │   └── scoring.py          # Pass@k, Pass^k, 连续裕度汇总, RLVR 奖励字典
│       ├── reporters/
│       │   ├── __init__.py
│       │   ├── cli_rich.py
│       │   ├── json_reporter.py
│       │   ├── markdown_pr.py
│       │   ├── html_singlefile.py
│       │   └── junit_xml.py
│       └── integrations/
│           ├── __init__.py
│           ├── cli.py              # Typer CLI: check / bounds / diff / validate-suite / score-runs / init
│           ├── pytest_plugin.py    # pytest 插件：自动发现或显式断言 rf-contract.yaml
│           └── mcp_server.py       # 轻量 MCP 工具：check_contract, check_bounds, audit_sparam, diff_sparams
└── tests/
    ├── unit/                       # 单元测试（含 SymPy 符号对照、量纲、渐近退化）
    ├── bracketing/                 # 数值综合夹逼自检（LC 匹配 vs Bode-Fano / Pick）
    ├── corpus/                     # 公开物理裁决语料库（HOLDS / VIOLATED / OUT_OF_SCOPE）
    └── integration/                # CLI / pytest / Benchmark 端到端测试
```

---

## 3. 核心接口契约

### 3.1 CLI 命令面（面向人类、CI 与脚本）
```bash
# 1. 运行完整契约验收（默认输出彩色终端表，支持同时导出 JSON/HTML/JUnit/Markdown）
rf-contract check rf-contract.yaml \
  --format json,html,markdown \
  --out-dir ./reports/

# 2. 仅运行事前物理极限裁决（5ms 立项体检，无需任何 .sNp 仿真结果）
rf-contract bounds rf-contract.yaml --json

# 3. 语义 Diff（对比改版前后的两个 .sNp 或两份契约报告，适配 GitHub PR 评论）
rf-contract diff base.s2p pr.s2p --contract rf-contract.yaml --markdown

# 4. Benchmark 题库体检（批量校验目录下所有题卡 YAML，拦下无解废题）
rf-contract validate-suite ./tasks/ --strict

# 5. Benchmark 多候选运行结果聚合（计算 Pass@k, Pass^k, 连续裕度与帕累托汇总）
rf-contract score-runs ./runs_dir/ --k 1,5 --out leaderboard.json
```

**标准退出码（Exit Codes）约定**：
- `0`：全部必需规则通过（允许存在 `OUT_OF_SCOPE` 跳过项或 `Tier 3` 告警项）。
- `1`：存在至少一条 `FAIL`（指标违约、物理取证失败、工艺角良率不足或跨求解器分歧超标）。
- `2`：存在 `Tier 1 HARD_VIOLATION`（事前物理不可能或硬公理违背）。
- `3`：契约 YAML 语法/Schema 错误或输入文件缺失。

### 3.2 MCP Tool 接口（面向 AI Coding Agents）
在源码目录安装可选依赖 `pip install -e ".[mcp]"`（仅 GitHub 分发，不上 PyPI）后提供 4 个原子只读工具：
1. `rf_check_bounds(contract_yaml: str)` → 返回事前物理可行性 JSON（含生效前提与 `OUT_OF_SCOPE` 说明）。
2. `rf_check_contract(contract_path: str, artifact_overrides: dict | None = None)` → 返回完整 `ContractReport` JSON（含精确 `margin`、`worst_freq_hz` 与 `remediation_hint`）。
3. `rf_audit_sparam(touchstone_path: str, passive: bool = True, reciprocal: bool = True)` → 快速单文件物理取证（无源、互易、带限因果代理、欠采样告警）。
4. `rf_diff_sparams(base_path: str, candidate_path: str, contract_path: str | None = None)` → 返回结构化变更摘要，帮助 Agent 判断上一轮改动究竟变好还是变差。

### 3.3 路径解析与可移植性约定
借鉴 `SpiceXplorer` 与 `CACE`：YAML 中出现的所有文件路径（`artifacts.nominal`, `artifacts.secondary_solver`, `artifacts.corners`, `bounds.device_sparam` 等）若为相对路径，**必须以 `rf-contract.yaml` 所在父目录为基准解析**，而非以进程当前工作目录（CWD）解析。
