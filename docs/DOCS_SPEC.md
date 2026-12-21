# `rfauto` 开源家族统一公开仓库与文档规范（DOCS_SPEC）

**English Summary**: Canonical public-repository documentation standard for the four decoupled repositories in the **RFAuto Ecosystem** (`rfauto`, `rfauto-kb`, `rfauto-contract` / `rf-contract`, and `rfauto-helm`). Every repository must be standalone-first, bilingual (`README.md` + `README_zh.md`), visually clear, free of AI hype and invented terms, and free of hardcoded local paths or fabricated URLs.

---

## 1. 家族全景与四层完全解耦架构

`rfauto` 不是臃肿的单体工具，而是一套面向**射频/微波工程自动化与 AI-for-RF 科研**的四层松耦合基础设施。四个核心仓库之间**零循环依赖**，每一个都可以单独 `pip install` 独立使用，也通过中立数据契约按需串联。

| 仓库 / 包名 | 架构分层（Plane） | 一句话定位与核心职责 | 合规与运行特征 | 是否依赖其他家族仓库 |
| :--- | :--- | :--- | :--- | :--- |
| **`rfauto`** | **执行与编排层**<br>*(Orchestration & Agent Plane)* | Agent 驱动的射频设计自动化框架，统筹优化闭环、多智能体协同与商业/开源仿真器调度（HFSS / ADS / 开源引擎） | 面向端到端自动设计工作流；支持接入本地与云端大模型 | 核心入口，可选对接其余三层 |
| **`rfauto-kb`**<br>*(`design-kb` / `dkb`)* | **记忆与先验层**<br>*(Memory & Prior Plane)* | Local-First 结构化射频电路资产检索与设计空间先验引擎，从历史工程中沉淀可复用结构与热启动先验 | 默认纯本地离线运行；保留可选云端 NDA 脱敏网关；经由 MCP/JSON 对外服务 | **100% 独立可用**（只读扫描，进程解耦） |
| **`rfauto-contract`**<br>*(CLI 别名 `rf-contract`)* | **法典与验收层**<br>*(Verification & Law Plane)* | 中立的 Python 射频物理契约检验框架、物理极限预言机（`RF-Bounds`）与 S 参数法医级取证裁判 | **求解器无关、零 LLM 依赖**；消费 Touchstone `.sNp` 与声明式 YAML 契约 | **100% 独立可用**（中立裁判，零 `rfauto` 导入） |
| **`rfauto-helm`** | **物理算力层**<br>*(Compute & Physics Plane)* | Apache-2.0 净室开源频域麦克斯韦/亥姆霍兹电磁加速引擎，面向宽带高 Q 扫频与百轮参数优化并发 | **纯数学引擎、零 LLM 依赖、零 GPL/AGPL 传染**；Python 编排 + Rust (`PyO3`/`rayon`) CPU + 可选 GPU | **100% 独立可用**（可独立加速或被 `rfauto` 调用） |

> **生态配套（放在 README 底部轻量列出，不与四大核心代码仓混淆）**：
> - **RF-AI 科普教程与术语文档站**：面向射频工程师的 AI/Agent 系列教程，以及面向 AI 从业者的核心射频术语指南。
> - **Open RF Benchmark（规划/推进中，`Roadmap`）**：基于 `rfauto-contract` 物理法典与开源求解底座构建的抗污染射频工程评测基准。*在公开 URL 正式上线前，禁止在文档中虚构任何链接。*

### 三条松耦合数据流（严禁画出网状强依赖）

1. **记忆流**：`rfauto` ↔ `rfauto-kb`（`MCP / JSON`：只读归档历史运行记录，回传结构化资产与设计空间先验）。
2. **算力流**：`rfauto` → `rfauto-helm` *（或可互换的商业求解器 `HFSS / ADS / CST`）*（`Geometry / Sweep` → `Touchstone .sNp`）。
3. **法典验收流**：`rfauto-helm` / `HFSS` / `ADS` / `VNA 实测` → `rfauto-contract`（输入 `.sNp` + `rf-contract.yaml`，输出 `Pass / Margin / FSI` 与根因诊断，反馈给 `rfauto` 驱动下一轮迭代）。

---

## 2. README 顶部前 1.5 屏强制结构（打消“全家桶劝退”与术语门槛）

每个公开仓库的 `README.md` 与 `README_zh.md` 顶部前 1.5 屏必须严格遵循以下 7 段顺序：

1. **语言切换行**：`English | 简体中文`（居中顶部一行）。
2. **双语家族架构首图（GitHub 亮/暗双主题自动切换）**：
   - 英文主版 `README.md` 引用 `assets/rfauto-ecosystem-dark.svg` / `assets/rfauto-ecosystem-light.svg`；
   - 中文镜像 `README_zh.md` 引用 `assets/rfauto-ecosystem-zh-dark.svg` / `assets/rfauto-ecosystem-zh-light.svg`；
   ```html
   <p align="center">
     <picture>
       <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
       <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
       <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
     </picture>
   </p>
   ```
3. **标题 + 统一徽章行**：
   - 必备徽章：`License`、`Language (Python / Rust)`、`RFAuto Ecosystem`；
   - 对 `rfauto-kb`、`rfauto-contract`、`rfauto-helm` **必带** `100% Standalone` 徽章；
   - **禁止使用指向不存在仓库/PyPI 页面的假链接徽章**，未正式上架前使用静态声明徽章。
4. **“30 秒看懂”通俗速览（严禁一上来堆砌术语墙）**：
   - 用一句日常类比 + 3 条极短清单说明“你给它什么 → 它帮你解决什么”；
   - 将严谨公式、底层算法与文献出处下沉至 `<details>` 折叠块或 `docs/FIDELITY.md`、`docs/MATHEMATICAL_SPEC.md`。
5. **去绑定声明引用块（Blockquote）**：明确声明独立安装方式与可选协同关系，打消“必须装全家桶”的顾虑。
6. **4 行家族定位矩阵 + 4 条分流指引**：当前仓库行加粗并标注 `👉 This Repo` / `👉 本仓库`，其余三行一句话划清边界。
7. **🤖 AI Coding Agent 快速入口**：显式指向本仓库根目录的 `AGENTS.md` 与 `skills/<pkg>/SKILL.md`（以及可选 MCP Server），让用户下载仓库后可直接交给 Agent 上手操作。

各仓库可直接复制使用的双语顶部片段存放在 [`docs/readme_headers/`](readme_headers/)：
- 英文版：[`header_rfauto.md`](readme_headers/header_rfauto.md)、[`header_rfauto_kb.md`](readme_headers/header_rfauto_kb.md)、[`header_rf_contract.md`](readme_headers/header_rf_contract.md)、[`header_rfauto_helm.md`](readme_headers/header_rfauto_helm.md)
- 中文版：[`header_rfauto_zh.md`](readme_headers/header_rfauto_zh.md)、[`header_rfauto_kb_zh.md`](readme_headers/header_rfauto_kb_zh.md)、[`header_rf_contract_zh.md`](readme_headers/header_rf_contract_zh.md)、[`header_rfauto_helm_zh.md`](readme_headers/header_rfauto_helm_zh.md)

### 2.1 家族统一 AI Agent 就绪规范（`AGENTS.md` + `SKILL.md`）

每个 `rfauto` 家族公开仓库必须在根目录提供一份精炼的 **`AGENTS.md`**（建议 2–3 KB，避免上下文膨胀），并在 `skills/<pkg>/SKILL.md`（及 `.agents/skills/<pkg>/SKILL.md` 镜像）提供渐进式参考。`AGENTS.md` 至少包含：
- 两行定位说明（本仓库是什么、不依赖什么）；
- **任务 → 精确命令** 速查表（优先带 `--json` 等机器可读参数）；
- **退出码 / 返回状态契约**；
- **最小 Python / CLI 调用模板**与可选 MCP 启动命令；
- **本仓库不可违背的 3–5 条安全与物理红线**（例如禁止静默修改源数据、禁止编造前置假设、修改后必跑自检命令）。

---

## 3. 中英文同步、术语准确与“去 AI 味”写作准则

### 3.1 双语同步
- `README.md`（英文主版，面向全球 GitHub 与学术社区）与 `README_zh.md`（简体中文镜像版）**结构、表格、命令、指标与版本口径必须严格同步**。
- 面向新手的长教程同样提供双语版本（如 `docs/TUTORIAL.md` 与 `docs/TUTORIAL_zh.md`）。

### 3.2 射频专业术语标准（严禁生造词）

| 英文原词 | 规范中文译法 | 禁止使用的错误/生造译法 |
| :--- | :--- | :--- |
| `Touchstone (.sNp / .ts)` | 保留 `Touchstone` | 试金石文件 |
| `Passivity` | 无源性 | 被动性 |
| `Reciprocity` | 互易性 | 相互性 |
| `Return Loss` | 回波损耗 | 回归损失 / 返回损耗 |
| `Insertion Loss` | 插入损耗 | 插入损失 |
| `Out of Scope` | 暂不适用（`OUT_OF_SCOPE`） | 超出作用域 / 范围之外 |
| `Corner Yield` | 工艺角良率 | 角落产出 |
| `De-embedding` | 去嵌（参考面去嵌） | 反嵌入 |
| `Standalone` | 独立可用 | 单机版（易误解为无 CLI/CI） |

常用缩写（`S11`/`S21`、`VSWR`、`Smith 圆图`、`TDR`、`NFmin`、`IIP3`、`PAE`、`EVM`、`Cpk`、`YAML`、`JSON`、`SVG`、`MCP`）保持英文原词或“中文 + 括号英文”。

### 3.3 彻底去除 AI 味
- **禁用词清单**：赋能、一站式、全链路、极致体验、颠覆性、智能洞察、全面革新、无缝衔接、AI 驱动、深度赋能、革命性、Empower、Revolutionize、Next-generation、Seamless、Game-changing、All-in-one。
- **推荐文风**：资深射频工程师写给同事的说明书——短句、克制、列真实数字与可复现命令、诚实交代适用范围与已知盲区（`docs/FIDELITY.md`）。

---

## 4. 图文并茂与视觉资产规范

1. **架构大图禁用粗糙默认 Mermaid**：家族架构首图使用 `1280 × 640` 手工精密矢量 SVG，提供**中英文 × 浅暗双主题共 4 版**（`assets/rfauto-ecosystem-{light,dark}.svg`、`assets/rfauto-ecosystem-zh-{light,dark}.svg`），通过严格 XML 校验与 2× 浏览器渲染自检确认零文字裁切、零线条交叉、零重叠。
2. **四层统一配色（高质感低饱和 Accent）**：
   - `rfauto`（编排与控制面）：深靛蓝（亮 `#4F46E5` / 暗 `#818CF8`）
   - `rfauto-kb`（记忆与先验面）：青碧绿（亮 `#0D9488` / 暗 `#2DD4BF`）
   - `rfauto-helm`（物理算力面）：暖琥珀橙（亮 `#EA580C` / 暗 `#FB923C`）
   - `rfauto-contract`（法典与验收面）：翡翠绿（亮 `#059669` / 暗 `#34D399`）
3. **产品工作台截图规范**：
   - 同时展示 `Bench Dark`（深色仪器台）与 `Lab Paper`（浅色工程纸）真实界面截图；
   - 必须包含真实数据（严禁空状态截图），分辨率统一 `1280 × 800` 左右，图片放入 `assets/` 并配简明中英图注。

---

## 5. 公开仓库发布前硬核自检清单（Pre-Release Checklist）

任何 `rfauto` 家族仓库执行公开推送前，必须逐项勾选：

- [ ] **隐私与本机路径清零**：扫描全部 Git 跟踪文件，确认 **0 处** 本机绝对盘符路径、私有邮箱、API Key / Token 或内部临时交接文档残留。
- [ ] **许可证与第三方署名完备**：根目录含完整 `LICENSE`（与 `pyproject.toml` 一致）；包含任何第三方数据集或资源时提供 `THIRD_PARTY_LICENSES.md` 逐项列明上游协议（确认零意外 GPL/AGPL 传染）。
- [ ] **隔离环境开箱即用校验**：构建 `.whl` 安装包并安装到临时隔离目录后，在**仓库外的空白工作目录**（无 `datasets/` 与 `examples/`）验证核心 CLI、Python API、内置演示数据/Web API 与 `self-test` 全部正常退出码 `0`。
- [ ] **AI Agent 就绪完备**：根目录含精炼的 `AGENTS.md`，且 `skills/<pkg>/SKILL.md` 与文档版本口径一致。
- [ ] **零虚构链接**：检查 `README.md`、`README_zh.md` 与 `docs/` 中全部本地图片/文件链接有效；尚未创建的外部站点或 `Roadmap` 项目不得填写假 URL。
- [ ] **社区基础文件齐全**：`CONTRIBUTING.md`、`SECURITY.md`、`CHANGELOG.md`、`.gitignore`（忽略缓存/`.coverage`/`runs/`）、双平台 CI（Ubuntu + Windows）。
- [ ] **全套 QA 门禁通过**：Lint / Typecheck / 测试套件 / 自检命令 / JS 语法检查（如有前端）全部 0 报错。
