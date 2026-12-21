# 设计动机、竞品审计与跨领域开源借鉴（Design Rationale）

本文档完整沉淀立项前的战略讨论、2026 年 12 月开源生态摸底审计以及跨领域标杆架构拆解，确保后续开发始终守住核心差异化，不走弯路。

---

## 1. 核心战略：为什么最终立项 `rf-contract`？

在 2026 年底，大模型与编码 Agent（如结合官方 `ansys/pyaedt-mcp`、Keysight ADS 2027 MCP Server、开源求解器包装等）的能力迭代极快：
- **薄套壳编排容易迅速被下一代模型吞噬**：2026 年 12 月发表的 `Freehand`（`arXiv:2612.02442`）表明，对前沿模型移除僵化工作流并只提供极简 bash + 记忆 + 预算表盘，反而在 11/11 设置中超越臃肿的第一方 Harness；同期 `arXiv:2611.37276v1` 也展示了通用 Agent 直接调工具在约 6 分钟内完成 2.45 GHz 贴片天线建模调优。
- **但“苦涩的教训”反过来证明了三件事越发值钱**：
  1. **独立物理裁判与控制边界**：`Freehand` 明确指出安全、沙箱与验收边界必须留在模型外部；`arXiv:2611.37276v1` 甚至记录了一次经典翻车——当主求解器自身缺陷输出误导结果时，前沿模型编造了极具说服力的“物理合理解释”，最终依靠**独立第二求解器**才拆穿误差。
  2. **高速生成引发的“验证瓶颈”**：以前工程师一周画 1 版，肉眼扫曲线还能勉强应付；现在 Agent 一小时可以生成 20 个设计，**立项可行性拦截、S 参数物理取证、工艺角良率验收与跨求解器仲裁**成为最大瓶颈。
  3. **基准评测的公信力底座**：AI-for-RF 领域急需抗污染、防 Reward Hacking、可复现的真实工程评测集，而一套中立、声明式的物理契约裁判正是 Benchmark 的地基。

一句话类比：编码大模型越强，**`pytest`、`mypy`、`ruff` 和 CI 门禁**越不可或缺。`rf-contract` 的目标就是成为**射频工程界的 `pytest` + `mypy`**。

---

## 2. 2026 年 12 月开源生态摸底与方向排雷记录

在锁定 `rf-contract`（内置 `RF-Bounds`）之前，系统评估了 50+ 个方向并对高潜力候选做了 GitHub 撞车排查，结果如下：

| 候选方向 | 审计结论 | 放弃或降级原因 |
| :--- | :--- | :--- |
| **`RF-LSP`（KiCad 实时场诊断）** | **高撞车，暂不主推** | 2026 年下半年已涌现 `afkiwers/GroundTruth`（KiCad 10 内置场求解回流/EMI/PDN/串扰）、`riehlies/kisi`、`NBalciunas/kicad-rfsim`（集成 `openEMS`/`EMerge`）及 `tpt-solutions/tpt-electronics` |
| **`RF-Falstad`（浏览器实时电磁沙盒）** | **中高撞车，维护重** | 已有 `SpaceEngineerSS/PhotonLab`（Rust→WASM + WebGL2 实时 2D FDTD）、`Ttl/js_2d_fields`、`timdrysdale/webgl-fdtd` 及 `qucs-s-web` |
| **`RF-SOA`（击穿/微放电/热漂移审计）** | **技术悬崖过深，劝退** | 理想尖角网格奇异性（$|E|\to\infty$ 随网格加密失真）、金属表面 SEY 曲线与热接触电阻高度不标准、3D 场格式碎片化，且误判安全功率的硬件烧毁风险极高 |
| **投机电磁求解 / Multi-LoRA Woodbury** | **单点数学撞车，定位偏研究** | 已有 `PNGF`（`arXiv:2501.18054`）、`MAPES`（`arXiv:2511.21274`）深耕像素消元微扰，`NeuroForge`（`arXiv:2607.10333`）与 Gopakumar（ICML 2025）探索残差门控；且 2D FDFD 难以直接解决大多数工程日常痛点 |
| **`OpenCAT`（滤波器实时耦合矩阵调谐）** | **留作未来垂直插件** | 零训练数据且商业软件昂贵，但严重失谐下多解歧义、端口相位剥离脆弱、VNA 驱动碎片化，适合作为未来专用诊断模块扩展 |
| **`emprep` + `cavity-cam`（2.5D 脏几何清洗与刀补）** | **留作未来独立几何仓** | 实用性强但属于版图前处理，不具备全局物理验收与 Benchmark 统一裁判的生态位 |
| **`RF-Contract` + `RF-Bounds`（本项目）** | **确认空白，全面胜出** | Python 射频圈有 `scikit-rf`（相当于 NumPy 级计算库），但缺失“声明式物理契约 + 物理极限预言 + CI 门禁 + Benchmark 裁判”；物理极限侧仅有 MATLAB/AToM 绑定的 `FunBo` 与极简 `Matcha`，开源社区（如 `fairbeam` Issue #245）仍缺失通用 Python Chu/Yaghjian-Best 实现 |

**命名排雷**：绝对禁止使用 `touchstone` 作为仓库或包名——该名称已被 Python SMT 契约验证器 `CharlesCNorton/touchstone` 与 `touchstone-python` 占用。本项目统一采用：
- 仓库 / PyPI 包名：`rf-contract`
- Python 模块名：`rf_contract`
- CLI 入口命令：`rf-contract`

---

## 3. 跨领域 6 大成熟开源项目的架构借鉴清单

尽管射频界尚无直接竞品，相邻工程领域已反复验证了“声明式契约 + 确定性验证门 + CI/Agent 协同”的成功范式。本项目明确吸收以下 6 组精华并规避已知坑位：

1. **模拟 IC 验证（`fossi-foundation/cace` & `MacAnalog/SpiceXplorer`）**
   - **吸收**：把单份 YAML 打造为“活的数据手册（Executable Datasheet）”；所有外部文件路径严格**以 YAML 文件所在目录为相对路径基准**（保证仓库移动后可移植）；输出 CI 汇总卡片与交互式 HTML 报告。
   - **避坑**：绝不像 `CACE` 那样耦合底层仿真器与 PDK（避免被迫依赖 Nix 或重型本地环境），坚持纯 Python `pip`/`uvx` 秒装。
2. **嵌入式 / PCB 硬件 CI（`w1ne/labwired-core` & `atopile/atopile`）**
   - **吸收**：根目录/文档设立 `FIDELITY.md`，透明公开每条物理规则的验证层级、适用前提与已知盲区；YAML 原生支持物理单位与公差（`3.5 GHz`, `-15 dB`）；支持 JUnit XML 输出对接 CI；**从 v0.1 起即在仓内自带 `skills/rf-contract/SKILL.md`**，方便各类 AI Agent 即插即用。
3. **数据契约测试（`datacontract/datacontract-cli`, `soda-core`, `Pandera`）**
   - **吸收**：公开 JSON Schema 规范 `rf-contract.yaml`；支持 `uvx rf-contract check` 零安装体验；将验证报错设计为可供 Agent 自动修复的结构化信号。
   - **避坑**：汲取 `Great Expectations` 概念过重导致新人学习曲线长达数周的教训，强制守住 **“15 行 YAML、60 秒跑通第一次验收”** 的极简体验底线。
4. **硬件产测框架（Google `OpenHTF` & `TofuPilot`）**
   - **吸收**：严禁只输出 `True/False`；每条断言输出完整测量对象（`measured`, `limit`, `margin`, `units`, `worst_freq_hz`, `status`, `remediation_hint`）。
5. **AI 回归门禁（`promptfoo/promptfoo`）**
   - **吸收**：彩色终端对比矩阵、离线单文件 HTML 报告、以及面向 GitHub Actions 的 PR Diff 评论模式（直观对比 `base.s2p` vs `pr.s2p` 的指标进退与工艺角良率变化）。
6. **形式化契约自审（`CharlesCNorton/touchstone`）**
   - **吸收**：在仓库内构建公开的 `tests/corpus/`（类似 `peer_bench`），包含经过人工核验的 `HOLDS`（真实合法器件）、`VIOLATED`（毒算例）与 `OUT_OF_SCOPE`（越界前提）三大语料库，每次发布在 CI 自动证明“零误杀 + 全拦截”。

---

## 4. 与 `rfauto` / `rfauto-kb` 的明确关系声明

- **现阶段（v0.x）**：`rf-contract` **完全独立**，与 `rfauto`、`rfauto-kb` 零代码依赖、零目录共享、零隐式耦合。涉及静态门禁、双引擎比对或基准评估统计的能力均在本仓内按更高抽象标准独立设计与实现。
- **未来演进（可选）**：当 `rf-contract` 稳定发布至 PyPI 后，`rfauto` 可以像调用 `pytest` 一样通过 Python API / CLI / MCP 将其作为中立外部裁判接入，`rfauto-kb` 也可将通过 `rf-contract` 验收的产物设为入库门槛。但在本仓设计中，严禁假设上游调用者一定是 `rfauto`。
