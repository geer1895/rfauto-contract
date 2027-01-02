# 实战教程（`rfauto-contract`）

[English](TUTORIAL.md) | [简体中文](TUTORIAL_zh.md)

以下 5 个简短示例全部基于仓库内置的真实开源与基准 Touchstone 数据集，复制即可运行，无需安装任何电磁仿真器、无需商业许可证、无需大模型 API Key。

---

## 1. 五秒钟完成 Touchstone 体检

对包含噪声块的真实 NXP BFU520 晶体管实测文件做零配置体检，并生成离线单文件 HTML 报告：

```bash
rfauto-contract diagnose datasets/real_world/BFU520_05V0_010mA_NF_SP.s2p \
  --origin vna_measurement \
  --html rf_reports/bfu520_xray.html
```

或启动本地零外网 Web 工作台（深浅双主题、中英双语）：

```bash
rfauto-contract web --host 127.0.0.1 --port 8765
```

进入 **① 体检** 后，可切换 S 参数分屏/合屏、固定虚线**记忆迹线**、点击 **Smith 圆图**即时换算 `Z / Y / VSWR / L·C`、查看 **Edwards-Sinsky `μ/μ'` 与 `NFmin`**、浏览 **N×N S 矩阵缩略网格**，以及一键综合二元件 **L 型匹配网络**。

---

## 2. 快速生成声明式 `rf-contract.yaml`

从任意已有 `.sNp` 文件 5 秒生成合法的起始契约：

```bash
rfauto-contract inspect datasets/real_world/data_ring_slot.s2p --init -o rf_reports/ring_slot.yaml
```

一份最小契约如下：

```yaml
schema_version: "0.1"
name: "Ring Slot W-Band Return Loss"
device:
  passive: true
  reciprocal: true
  num_ports: 2
specs:
  - id: s11_band
    metric: s_db
    port_out: 1
    port_in: 1
    band: ["83 GHz", "90 GHz"]
    op: "<="
    limit: "-10 dB"
forensics:
  check_passivity: true
  check_reciprocity: true
  check_causality: true
  causality_mode: warn
```

执行校验并导出多格式报告：

```bash
rfauto-contract check rf_reports/ring_slot.yaml --format cli,json,markdown --out-dir rf_reports/
```

统一退出码含义：
- `0`：通过（含自动识别的有源器件预期 `WARN`）
- `1`：规格掩模、工艺角良率、无源/Tier-2 检查未达标，或证据不全 `OUT_OF_SCOPE` 弃权
- `2`：数据损坏或 Tier 1 硬物理公理违例（如违背能量守恒或无耗互易三端口定理）
- `3`：YAML Schema 语法错误、未知物理极限字段（`41/41` 严格白名单）或文件解析失败

> **切勿将报告输出目录命名为 `contract/`**，以免误触 `rm -rf contract` 清理脚本。请使用默认目录 `rf_reports/` 与 `.rfauto_contract_cache/`。

---

## 3. 仿真前物理极限预审（省掉无效全波仿真）

在启动全波求解器前几毫秒拦截违背物理规律的指标：

```bash
rfauto-contract bounds benchmarks/suite_v1/L1_01_rc_matching.yaml
```

*（示例已使用规范字段 `matching_network_lossless: true`、`load_type: parallel_rc` 与 `target_s11_db: -10.0`；若删除 `matching_network_lossless`，规则会返回 `OUT_OF_SCOPE`，体现“前置假设未满足即诚实弃权”的守卫机制。）*

也可以使用 Python 链式 API：

```python
from rfauto_contract.dsl import Contract

report = (
    Contract("My 2-Port Device")
    .passive(2)
    .verify("datasets/real_world/data_ring_slot.s2p")
)
print(report.overall_status.value, report.exit_code)
```

查看全部 **41 条内置物理极限规则**（`31 core_rf` + `10 rf_system`）与 29 项指标：

```bash
rfauto-contract rules
```

在 Web 工作台 **② 极限** 中拖动滑块，可实时观察 **27 条动态 Pareto 权衡曲线**与级联链路 Gain/NF/IIP3 瀑布图变化。

---

## 4. 多工艺角 PVT 良率与跨求解器时延仲裁

在 Web 工作台进入 **④ 契约 → 多工艺角批验与良率 → 载入 20 工艺角 5G 滤波器族**，即可查看：
- 批验良率（`yield_rate`）
- 精确单侧 **95% Clopper-Pearson 置信下界**（`LCB95`）
- 制程能力指数（`Cpk`）
- 叠加红色禁区掩模的多工艺角包络图与逐角明细

对比两个求解器（或两个网格版本）的输出偏差：

```bash
rfauto-contract diff \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p \
  datasets/physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p \
  --markdown
```

或在 Web 工作台进入 **③ 对比 → 时延偏移仲裁示例**，仲裁器会把纯参考面微移识别为 `PORT_REFERENCE_OFFSET_OR_FLIP`（标出 `P2: -4.00 ps`），而非误判为求解器不收敛（`SOLVER_DIVERGENCE`）。

---

## 5. CI 门禁、`pytest`、只读 MCP 与 `rfauto` 零耦合挂载

### 裁判自检（6 项正反物理对照）
```bash
rfauto-contract self-test
```

### GitHub Actions PR 门禁
直接引用 `.github/actions/rfauto-contract-gate/action.yml`，自动执行自检、契约核验、生成 `$GITHUB_STEP_SUMMARY` Markdown 卡片，并可选上传 `report.sarif`。

### `pytest` 插件集成
```bash
pytest --rf-contract path/to/rf-contract.yaml
```

### 可选 MCP Server（25 个原子工具：24 只读 + 1 写夹具）
```bash
pip install -e ".[mcp]"
# 或从 GitHub Tag 安装（不上 PyPI）：
# pip install "rfauto-contract[mcp] @ git+https://github.com/geer1895/rfauto-contract.git@v1.10.1"
```
提供 24 个严格只读 MCP 工具与 1 个写夹具工具（`rf_inject_fault`）：含 `rf_check_bounds`、`rf_check_contract`、`rf_audit_sparam`、`rf_diff_sparams`、`rf_calc_link_budget`、`rf_audit_fixture`、`rf_analyze_stability`、`rf_verify_batch`、`rf_audit_filter`、`rf_plan_spurious`、`rf_audit_cam_signoff`、`rf_analyze_tdr`、`rf_audit_vna_12term`、`rf_audit_trl_kit`、`rf_audit_array_scan`、`rf_audit_ndf_stability`、`rf_audit_large_signal` 以及 2 个只读目录资源。

### 挂载至 `rfauto` 宿主（零耦合 `entry_points`）
只要将 `rfauto-contract` 安装在 `rfauto` 所在的 Python 环境中，即自动注册以下 3 组已预实例化单例入口点：
- `rfauto.hooks` → `contract`（`pre_solve`、`post_solve`、`arbitrate`）
- `rfauto.exporters` → `contract-report`（`html`、`json`、`markdown`、`sarif`、`junit`）
- `rfauto.candidate_gates` → `rfauto_contract`（严格返回 `dict[str, bool]`）

`src/rfauto_contract/` 内部零行 `import rfauto`，卸载或单独使用均不受影响。
