# Round-2 独立审稿与 ARIS 合规审计

**审稿结论：Borderline，5.5/10。课程作业预估 88/100。**

二审版本有实质性进步，尤其是研究主线、多种子统计透明度和实验局限性披露。但 `REVIEW_CHANGES_V2.md` 中声称的 **“全部问题已经解决”并不成立**。

我已阅读全部指定文件，并交叉检查原始 JSON、实验代码、训练日志、ARIS traces 和部分官方引用。全程只读，未修改任何文件。

---

## 一、Round-1 问题逐项核验

| 编号 | 一审问题 | 二审判定 | 核验结果 |
|---|---|---|---|
| P0-W1 | Dustbin 多种子统计及选择性报告 | 🟡 **PARTIAL** | 核心结论已纠正，但仍存在 SD 与 variance 混淆、正文与表格数字冲突 |
| P0-W2 | 物理扰动协议与实现不一致 | 🟡 **PARTIAL** | Stage-1 已正确披露，但 WM 强扰动仍存在未经验证的 post-grasp 描述 |
| P0-W3 | World-model 失败因果归因 | 🟡 **PARTIAL** | 删除了主要数学错误，但摘要、正文与结论仍存在因果过度解释 |
| P1-W4 | 方法公式、参数及实验单位 | 🟢 **RESOLVED** | 一审列出的公式、参数数量、频率和主要样本单位均已修正 |
| P1-W5 | Language 实验混杂变量 | 🟡 **PARTIAL** | 已降为辅助实验并披露混杂因素，但仍存在错误的基准比较 |
| P1-W6 | 引用错误 | 🟢 **RESOLVED** | Fast-WAM、Qwen4、ARIS 三项主要问题已修复 |
| P1-ARIS | 工作流与定量审计可信度 | 🟡 **PARTIAL** | 计划、追踪和审稿闭环显著改善，但审计覆盖不足，V2 原生 traces 仍缺失 |

**汇总：2 RESOLVED，5 PARTIAL，0 UNRESOLVED。**

所有一审问题都得到了处理，但其中五项还没有完全闭环。

---

## 二、残留的事实错误与统计硬伤

### W1｜标准差与方差仍然混淆

根据实际种子结果独立复算：

| 指标 | E1 | C* |
|---|---:|---:|
| Seed 0 Clean/Push Avg | 75 | 85 |
| Seed 1 | 70 | 54 |
| Seed 2 | 66 | 73 |
| Mean | 70.33 | 70.67 |
| Sample SD | 4.509 | 15.631 |
| Sample variance | 20.33 | 244.33 |

因此：

\[
\frac{SD_{C^\star}}{SD_{E1}}=3.47
\]

\[
\frac{Var_{C^\star}}{Var_{E1}}=12.02
\]

当前仍有三处错误：

- `main.tex:189` 写成 **15.7%**，正确值为 **15.6%**。
- Introduction 与 `tab_multiseed.tex` 写成 **3.5× variance**，实际是 **3.5× sample SD**。
- `EXPERIMENT_PLAN_V2.md` 同样混用了 variance。

不过，E1 Slip 的 \(n=2\)、平均值、样本标准差计算以及 Dustbin 探索性定位均已正确处理。

**结论：核心统计结论可信，仍需修正统计术语和一个数字。**

### W2｜WM 的 post-grasp 描述依然不严谨

Stage-1 的修订基本正确，41/250 提前终止也已诚实披露。

但检查 `wam_code/wm/phase1_coverage_k.py:131–170` 后发现，强扰动实际采用：

```python
p_tick = int(rng.integers(35, 55)) if args.perturb == "strong_push" \
    else int(rng.integers(75, 105))
```

这里同样没有验证抓取状态。

更重要的是，第 166–168 行允许提前成功的 episode 直接记录：

```python
{"cov1": 1, "cov4": 1, "cov8": 1, "cand_succ": [1]*8}
```

随后跳过物理分叉。第 216–219 行也允许首个候选成功后提前退出。

这意味着：

- `post_grasp_slip` 只是实验条件名称，不能保证实际发生抓取后滑落。
- `main.tex:237` 声称全部 100 个 episode 都完成了扰动后快照和八候选执行，证据不足。
- Cov@K 的二值覆盖率仍可通过提前退出正确计算，但不能把填充的候选结果当成八次真实执行。

**这是本轮发现的最重要实验协议遗留问题。**

### W3｜MPC 负结果成立，失败机制尚未证明

我重新汇总了 Phase 4 的原始分片 JSON。

| 阶段 | Pairs | Rescues | Regressions | 净变化 |
|---|---:|---:|---:|---:|
| Phase 4a | 150 | 4 | 63 | −39.3 pp |
| Phase 4b | 150 | 10 | 49 | −26.0 pp |

论文报告的负结果完全成立。

但仍有三项问题：

1. `main.tex:242` 使用 **“driving destructive geometric overrides”**，直接把随机动作获得高分解释为闭环退化原因。现有实验没有完成这条因果链的验证。
2. Phase 4b 原始 JSON 存在 `margin=0.15`。87.5% 是无条件均匀随机选择的理论参考值，尚未运行相同 margin 下的随机对照，不能使用统计意义上的 **“indistinguishable”**。
3. `main.tex:267` 又将 Goodhart 和 frequent replacement 定性为 **“primary obstacles”**，与正文承认无法分离各因素贡献的表述冲突。

此外，`EXPERIMENT_PLAN_V2.md` 仍保留了确定性的 `due to`。

**我的判断：失败现象有充分证据，失败机制目前属于合理假设。** 课程作业可以通过收紧措辞解决，无须强制补跑实验。

### W4｜主要修订通过，但发现一个新统计问题

已确认修正：

- Memory update 自引用。
- 双摄像头两个 Dustbin logits。
- Confidence proxy 联合变化。
- 41 Hz 推理能力与 10 Hz / 5 Hz 重规划频率。
- 223 fork groups / 892 transitions。
- 150 pairs / 300 rollouts。
- 91.4× slot sensitivity。
- 15.9% 语言模型延迟降幅。

但是，`main.tex:107` 使用了 **1,173 independent fork groups**。

实际 `phase2_collect_forks.py:95–121` 从同一条 rollout 中采集多个 fork 时间点。因此这些 fork groups 存在轨迹内相关性，不能直接称为统计独立样本。

建议删除 `independent`，保留 `1,173 same-state fork groups`。

### W5｜语言实验仍存在明确事实错误

独立检查原始文件结果如下。

| Model | Clean | Push | Paraphrase |
|---|---:|---:|---:|
| C10 | 78% | **76%** | — |
| R2-H10 | 78% | **78%** | 8/30 |
| L39 seed 0 | — | — | 17/30 |
| L39 seed 1 | — | — | 18/30 |

`main.tex:258` 声称：

> R2-H10 matches C10 (78.0% Clean / 78.0% Push)

与 `tab_lang.tex` 和原始 JSON 冲突。C10 Push 实际是 **76%**。

另一个问题是，78% Clean 来自全部十个任务，而 26.7% 来自三个任务。直接将两者之差解释为 paraphrase degradation 存在任务构成混杂。

我复算了 R2-H10 在任务 3、4、8 上的 canonical clean：

\[
12/15=80.0\%
\]

三个 paraphrase 文件的任务分布均为 15、10、5 个 episode。若希望严格比较，还应按相同任务权重计算 canonical baseline。

语言实验降级、混杂因素披露、cosine inversion 的表述均已明显改善。

### W6｜引用主要问题通过

- Fast-WAM 四位作者与[原始论文](https://arxiv.org/abs/2603.16666)一致。
- 已添加 [Qwen4-35B-A3B 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)。
- ARIS 引用中的 `ae2e4ae` 与本地 `.tools/aris` 实际 Git HEAD 一致。

剩余小问题是 Qwen4 未注明具体 checkpoint revision，影响严格复现，但不构成课程提交的主要障碍。

---

## 三、ARIS 合规性复审

### 3.1 工作流证据

| 检查项 | 一审 | 二审 |
|---|---|---|
| V2 Experiment Plan | ⚠️ | ✅ |
| V2 Experiment Tracker | ❌ | ✅ |
| V2 独立审稿报告 | ❌ | ✅ |
| Reviewer revision log | ❌ | ✅ |
| 定量 Claim Audit | ⚠️ | 🟡 |
| 数据来源说明 | ❌ | 🟡 |
| V2 原生 paper-write trace | ❌ | ❌ |
| V2 原生 claim-audit trace | ❌ | ❌ |
| V1 → V2 研究转向说明 | ❌ | ✅ |

过程证据已经显著增强，尤其是完整的一审报告和修订记录。

但 `.aris/traces/` 仍然只有两个 `2026-12-12_run01` 目录，未发现新的 V2 专属运行记录。

### 3.2 `9/9 PASS` 仍然不能代表全文审计通过

`wam_audit.py` 确实比一审版本严格得多，但 **“Strict cell-by-cell” 仍然名不副实**。

| 审计对象 | 实际检查情况 |
|---|---|
| Multi-seed Clean | ✅ |
| Multi-seed Slip 和样本数量 | ✅ |
| Multi-seed Push | ❌ 读取但未验证表格 |
| Clean/Push Avg 及 SD | ❌ |
| SD 与 variance 的语义 | ❌ |
| MPC 全部条件与样本数量 | ⚠️ 主要验证汇总值 |
| Language Clean/Push | ❌ |
| BibTeX | ⚠️ 字符串存在性检查 |
| WM 强扰动真实触发 | ❌ |

本次发现的 **15.7/15.6 错误、variance 错误以及 C10 Push 错误**，全部能够在当前脚本 `9/9 PASS` 的情况下存在。

这说明审计脚本的覆盖率仍然有限。

### 3.3 数据来源仍有缺口

附录已经披露 Goodhart 和 cosine probe 由实验报告转录，值得肯定。

但在当前项目目录中，我没有找到附录引用的：

- `WM_SUITE_REPORT.md`
- `HANDOFF_NEW_SESSION.md`

此外，`wam_figures.py:177` 仍直接写入部分 WM audit 数值，附录对于自动生成和原始数据来源的描述还需要进一步精确。

**合规判断：已有较可信的 ARIS 使用基础和独立审稿闭环，但尚不足以证明 V2 全流程均具备完整原生运行记录。** 未获得课程原始评分细则，因此不能据此认定违规。

---

## 四、二审重新打分

以下为模拟评分，沿用一审量表。

| 评价维度 | Round-1 | Round-2 | 变化 |
|---|---:|---:|---:|
| Soundness 科学严谨性 | 4 | **6** | +2 |
| Presentation 表达 | 7 | **8** | +1 |
| Contribution 研究贡献 | 6 | **6** | 0 |
| Originality 创新性 | 5 | **5** | 0 |
| Experimental Depth 实验深度 | 8 | **8** | 0 |
| Reproducibility 可复现性 | 5 | **6.5** | +1.5 |
| **CVPR Overall** | **4/10** | **5.5/10** | **+1.5** |
| AI 自动审稿预估 | 85/100 | **91/100** | +6 |
| 人工课程 TA 预估 | 82/100 | **88/100** | +6 |
| 严格 ARIS 合规预估 | 65–78 | **80–86** | 明显改善 |

**Reviewer Confidence：4/5。**

新标题和统一叙事是本轮最成功的修改。论文目前已经具备较清晰的研究问题，但核心机制贡献仍受限于缺失的随机选择、真实未来重排序等对照实验。因此我暂时不会给出严格 CVPR Weak Accept。

---

## 五、最终 Verdict

### 🟡 Minor Revision — 修正后可以提交课程作业

**当前版本不建议原样直接提交，但已经不需要大规模重写或重新训练。**

提交前建议完成以下六项：

| 优先级 | 必须处理的问题 | 是否需要补实验 |
|---|---|---|
| P0 | 15.7 → 15.6，3.5× variance → 3.5× sample SD | 否 |
| P0 | WM 强扰动注明随机触发、未验证抓取状态及提前退出机制 | 否 |
| P0 | 删除确定性的 MPC 失败因果归因，统一摘要、正文和结论 | 否 |
| P1 | 修正 C10 Push=76%，明确语言实验任务组成差异 | 否 |
| P1 | 删除 independent fork groups，收紧统计描述 | 否 |
| P1 | 补齐审计覆盖和来源文件，诚实说明 V2 ARIS trace 边界 | 否 |

完成上述修订后，我预计：

- **CVPR 模拟评分：6/10，Borderline / Weak Accept**
- **课程作业：90–94/100**
- **ARIS 合规：85–91/100**，取决于实际过程证据及课程要求。

**最终评价：这已经是一篇实验工作量突出、具有真实研究价值的课程论文。距离可靠提交主要差最后一轮事实校对与证据边界修订。现阶段最大的风险仍然是论文声称已经验证的内容超过了实际实验所能证明的范围。**

