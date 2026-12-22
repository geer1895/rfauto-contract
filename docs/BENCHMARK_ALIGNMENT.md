# 面向未来 RF Engineering Benchmark 的原生架构设计

`rf-contract` 从 v0.1 起即被设计为未来开源射频 Agent 基准（如三层抗污染竞技场 `rf-arena` 及国产/本地开源模型评测体系）的**中立裁判内核与统一题卡标准**。

---

## 1. 为什么 Benchmark 应该建在 `rf-contract` 之上？

1. **题卡即契约（Task Card = `rf-contract.yaml`）**：每道评测题统一用声明式 YAML 表达指标、物理边界、工艺角与跨求解器要求，无需每题手写脆弱判分脚本。
2. **出题防废题（Pre-flight Suite Sanity）**：批量变异教科书参数或编写新工程题时，发布前执行 `rf-contract validate-suite ./tasks/`，利用 `RF-Bounds` 自动拦截物理无解废题。
3. **封死 Reward Hacking**：默认开启无源性、互易性、带限因果、欠采样谐振峰探测、工艺角存活率与独立第二求解器抽查，杜绝粗扫频或假收敛侥幸过关。
4. **高分辨率诊断 + RLVR 友好**：原生输出连续裕度、物理极限逼近比与平滑分项奖励字典，可区分“差 0.4 dB 惜败”与“拓扑完全跑偏”，并直接充当过程验证强化学习（RLVR）的确定性物理极限检验与奖励核算器。
5. **绝对裁判中立性**：完全独立于 `rfauto` 与任何模型厂商，版本可冻结。

---

## 2. 三层抗污染题库数据结构支持（L1 / L2 / L3）

| 层级 | 题源特征 | 关键元数据字段 | 防污染 / 版权护栏 |
| :--- | :--- | :--- | :--- |
| **L1** | 参数化变异教科书原型（贴片、发夹/耦合线滤波器、枝节匹配、耦合器、移相器） | `tier: L1`, `prototype_family`, `mutation_seed` | 不复制原题与插图；强制打乱非标频率（如 `4.73 GHz`）、非常规阻抗（如 `37 Ω`）与非标板厚 |
| **L2** | 全新未公开工程需求题（核心主榜，含异形约束、多工艺角与公差良率） | `tier: L2`, `holdout: bool`, `min_yield` | 完全零网络污染；纯确定性物理裁判，无需昂贵 LLM-as-a-Judge |
| **L3** | 滚动新论文复现轨（近几个月 arXiv/OA 论文，类 `LiveCodeBench`） | `tier: L3`, `paper_id`, `published_date`, `clarification_addendum` | 仅存原文链接 + 自写规格 YAML + 人工核验澄清附录（借鉴 `PaperBench`），绝不打包侵权 PDF |

---

## 3. 统一评测指标与聚合规范（`rf_contract.benchmark.scoring`）

针对每个模型/Agent 在每道题上的 $n$ 次独立尝试：
1. **无偏 $\text{Pass@}k$**：$\mathbb{E}\!\left[1 - \binom{n - c}{k}/\binom{n}{k}\right]$（仅计通过全部严格门禁的尝试）。
2. **可靠性 $\text{Pass}^k$**：同时支持 $(c/n)^k$ 与组合无偏形式 $\binom{c}{k}/\binom{n}{k}$（显式标注口径）。
3. **连续质量分与帕累托仪表盘**：`worst_spec_margin_db`, `bound_proximity_ratio`, `corner_survival_rate`, `forensics_clean_rate`, `wall_clock_s`, `em_solves`, `total_tokens`。
4. **RLVR 分项过程奖励（`rlvr_reward`）**：`bounds_valid`, `forensics_score`, `spec_progress_score`, `robustness_score`, `arbitration_score`。
