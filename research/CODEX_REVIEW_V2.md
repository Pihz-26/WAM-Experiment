# 独立审稿意见 — Paper V2

**审稿结论：Weak Reject，4/10。课程作业层面约 82/100，但 ARIS 使用证据存在明显合规风险。**

我读完了指定文件，并额外检查了 `wam_code/`、`wam_results/`、表格生成脚本和审计脚本，独立复算了部分原始实验结果。

**这篇论文的实验工作量远超一般课程作业，但目前最大的风险是论文结论的强度超过了实验能够支持的程度。** 尤其是多种子结果、物理扰动协议、世界模型失败归因，以及 ARIS 使用记录。

全程只读，没有修改任何文件。

---

# 一、审稿打分

以下按照严格 CVPR reviewer 和课程助教两套标准模拟评分，均采用十分制。

| 评价维度 | V1 旧稿 | V2 当前稿 | 评价 |
|---|---:|---:|---|
| Soundness 科学严谨性 | 7 | **4** | 多项因果结论缺少直接证据 |
| Presentation 表达 | 7 | **7** | 专业度提升，但叙事过载 |
| Contribution 贡献 | 4 | **6** | 新架构与规划负结果具备研究价值 |
| Originality 创新性 | 4 | **5** | 模块组合创新，机制创新有限 |
| Experimental Depth 实验深度 | 6 | **8** | 实验规模明显扩大 |
| Reproducibility 可复现性 | 8 | **5** | 代码、论文、审计存在不一致 |
| **CVPR Overall** | **5/10** | **4/10** | **Weak Reject** |
| AI 自动审稿（预估） | 7.5 | **8.5** | 结构、公式和实验丰富度有优势 |
| 人工课程 TA（预估） | 8.5 | **8.2** | 深查证据后会扣分 |

**Reviewer Confidence：4/5。**

### 为什么 V2 工作量大幅增加，评分反而下降？

V1《After the Bottle Slips》的研究问题非常集中：

> 机器人发生滑落后，动作发生变化，是否意味着真正完成了恢复？

它清楚地区分了视觉敏感性、物理进展、恢复成功和干预价值。

V2 同时尝试解决：

1. Visual memory collapse。
2. World-model test-time planning failure。
3. VLM paraphrase generalization。

三个问题分别都可以发展成独立论文，但目前缺乏足够强的统一机制。

**V1 更像一篇范围有限但严谨的研究论文，V2 更像一个完成度很高的研究项目汇报。**

V2 的研究上限更高，值得继续修改。

---

# 二、主要优点（Strengths）

### S1. 实验规模和工程实现具有实质价值

实际工作包括：

- LIBERO-Goal 全部 10 个任务。
- 8 种 architecture variants。
- 自研 Flow Matching action expert。
- 1,173 组 same-state physical forks，共 4,692 条 transitions。
- 18.5M latent world model。
- 两阶段闭环 MPC 实验。
- Qwen4 语言条件实验。
- 部分架构的 multi-seed replication。

对于课程作业，这是非常突出的投入。

### S2. Memory collapse 是目前最有说服力的正向结果

| Model | Relative RMS | PR | Slot Δ | Clean SR |
|---|---:|---:|---:|---:|
| C0 | 0.140 | 1.36 | 0.0038 | 40% |
| C1 | 0.861 | 1.67 | 0.3502 | 80% |
| C2 | 0.106 | 1.34 | 0.0032 | 50% |
| C3 | 0.884 | 2.10 | 0.2735 | 64% |

两个分辨率下，anchored memory 都优于 free Perceiver。

尤其是使用 representation probe 和 slot intervention 来解释性能差异，比只报告成功率更有研究价值。

### S3. World-model planning 的负结果非常有潜力

我从原始分片 JSON 独立统计了以下结果。

| 阶段 | Paired episodes | Rescues | Regressions | 净变化 |
|---|---:|---:|---:|---:|
| Phase 4a | 150 | 4 | 63 | −39.3 pp |
| Phase 4b | 150 | 10 | 49 | −26.0 pp |

这些数字与论文主体基本一致。

这个结果回答了一个有意义的问题：

> 当候选动作中存在更好的动作，世界模型也具有一定的动作区分能力时，为什么增加 test-time computation 仍然显著降低成功率？

**这是整篇论文最值得保留和深化的核心研究问题。**

### S4. Offline–online inversion 值得报告

八个架构的 Pearson correlation：

\[
r=+0.8169
\]

与论文报告的 \(+0.82\) 一致。

E2 的 validation loss 最低，却取得最低平均闭环成功率，这确实构成有价值的 observational evidence。

---

# 三、关键漏洞（Major Weaknesses & Red Flags）

## W1. 【致命】Multi-seed 实验实际上没有证明 Dustbin 有效

这是最容易被认真审稿人击穿的地方。

### 原始种子结果

我根据 `wam_results/verified_summary.json` 和对应 JSON 文件重新整理了数据。

| Model | Seed | Clean | Push | Slip | Clean/Push Avg |
|---|---:|---:|---:|---:|---:|
| E1 | 0 | 72 | 78 | **缺失** | 75 |
| E1 | 1 | 70 | 70 | 70 | 70 |
| E1 | 2 | 60 | 72 | 70 | 66 |
| C* | 0 | **84** | **86** | 68 | **85** |
| C* | 1 | 52 | 56 | 44 | 54 |
| C* | 2 | 76 | 70 | 76 | 73 |

### 实际平均结果

| 指标 | E1 | C* | C* 增益 |
|---|---:|---:|---:|
| Clean | 67.3 ± 5.2 | 70.7 ± 13.6 | +3.3 pp |
| Push | **73.3 ± 3.4** | 70.7 ± 12.3 | **−2.7 pp** |
| Slip | 70.0 ± 0.0（n=2） | 62.7 ± 13.6 | −7.3 pp，样本不等 |
| Clean/Push Avg | 70.3 ± 3.7 | 70.7 ± 12.8 | **+0.3 pp** |

这里有四个严重问题。

**① E1 Slip 根本没有三个种子。**

`wam_tables.py:51–65` 中，E1 Slip 只读取了 seed 1 和 seed 2，却用 Clean 的 seed 数量为整行标记 `n=3`。

这是明确的统计报告错误。

**② Dustbin 的平均收益几乎为零。**

平均闭环成功率只提高约 0.33 pp，波动却扩大至原来的约 3.5 倍。

**③ 当前摘要选择性突出最佳 seed。**

摘要、Introduction、Conclusion 都在强调：

> 84% Clean / 86% Push

但这是 seed 0 的结果。对读者而言，这会产生显著的 selection bias。

**④ 表格把 C* 全部加粗，包括表现更差的 Push 和 Slip。**

专业审稿人会直接质疑 cherry-picking。

此外，代码使用 `np.std(ddof=0)`，属于总体标准差。应当明确标注统计定义，并优先报告 sample SD 和配对种子差异。

**我的审稿判断：Dustbin 当前只能作为一个存在高方差的探索性设计，不能作为已经验证有效的核心贡献。**

---

## W2. 【致命】物理扰动协议与实际代码不一致

这是我额外检查源代码后发现的严重问题。

论文 Experimental Protocol 声称：

> post-grasp slip，acceleration 14 with −6z downward impulse for 5 ticks。

但 `wam_code/eval/eval_stage1_pilot.py:182–239` 实际执行的是：

| 项目 | 论文 | Stage-1 评测代码 |
|---|---|---|
| Slip 水平加速度 | 14 | **6** |
| 向下扰动 | −6z | **没有** |
| 持续时间 | 5 ticks | **3 ticks** |
| 触发条件 | Post-grasp | **随机第 90–139 tick** |
| 扰动物体 | 暗示目标物体 | 名称匹配的首个候选 body |

World-model Stage 1 coverage 代码确实使用了更强的另一套扰动参数，说明项目存在两套不同协议。

更关键的是，我统计了 Slip 原始日志：

| 实验 | 总 episode | 第 90 步之前已经结束 |
|---|---:|---:|
| C* seed 0 | 50 | 10 |
| C* seed 1 | 50 | 12 |
| C* seed 2 | 50 | 5 |
| E1 seed 1 | 50 | 6 |
| E1 seed 2 | 50 | 8 |

**250 个 episode 中至少 41 个在最早可能施加扰动之前就结束了，占 16.4%。**

实际未触发扰动的比例还可能更高。

此外，开抽屉、开炉灶等任务是否存在有意义的 post-grasp slip，本身就值得质疑。

因此，目前这些数据可以支持 scheduled perturbation evaluation，但无法直接支持 post-grasp slip recovery 能力。

这是比多种子方差更基础的实验有效性问题。

---

## W3. 【致命】World-model 失败的因果归因没有成立

### 3.1 “Matches true physics to three decimal places” 数学上错误

论文提供的数值：

| Branch | True future score | Predicted future score | 绝对误差 |
|---|---:|---:|---:|
| k0 | 0.6137 | 0.6100 | 0.0037 |
| k1 | 0.6173 | 0.6144 | 0.0029 |
| k2 | 0.6400 | 0.6458 | 0.0058 |
| k3 | 0.7267 | 0.7183 | 0.0084 |

四组数值都没有达到小数点后三位一致。

而且，平均 critic score 接近，无法证明逐样本物理预测准确，更无法证明候选动作排序准确。

完全可能发生：

\[
\mathbb E[V(\hat{s})]\approx\mathbb E[V(s)]
\]

同时

\[
\arg\max_k V(\hat{s}_k)
\neq
\arg\max_k V(s_k).
\]

需要补充：

- Per-state ranking accuracy。
- Top-1 agreement。
- Spearman / Kendall correlation。
- Ground-truth future reranking。
- Selection regret。

### 3.2 87% override rate 无法证明 chattering

这是全文最明显的统计推理漏洞之一。

假设 8 个 Flow candidates 可交换，随机选择一个候选替换第一个：

\[
P(\mathrm{override})=1-\frac18=87.5\%.
\]

论文观测到：

\[
86.1\%\sim87.1\%.
\]

**几乎等于随机选择的理论基准。**

即使实际 selection rule 含 margin，仍然必须提供对应的随机基线。

Override rate 本身无法证明：

- Mode switching。
- Extreme-noise selection。
- Winner's curse。
- 动作轨迹抖动。

需要测量真实的 action discontinuity、chunk overlap disagreement、trajectory jerk，以及降低重规划频率后的效果。

目前推荐改成：

> The high override rate is consistent with frequent candidate replacement, but its contribution to closed-loop degradation remains unresolved.

### 3.3 81.7% Action ID 不等于具备 MPC 所需的预测精度

四类 fork 包含 nominal、XY perturbation、Z shift + gripper flip 和 random action。

这些动作之间可能存在非常明显的机械臂运动差异。

模型即使主要预测机械臂运动，也可能取得较高的 action identification accuracy。

尤其是 Phase 4b 使用八个相似的 in-distribution Flow samples，验证任务和实际规划候选的分布不同。

**当前结果证明了特定 MPC 实现失败，尚不能排除 world-model error。**

---

## W4. 【重大】方法公式与实现存在不一致

| 问题 | 审稿意见 |
|---|---|
| Dustbin shift 公式 | 代数推导正确 |
| Patch 维度 \(2d_v+3\) | 正确 |
| Memory update | 右侧出现尚未定义完成的 \(h_t\)，存在自引用 |
| Single learnable logit | 代码为 agent、wrist 分别实例化 encoder，各自具有参数 |
| Dustbin ablation | 同时改变 confidence 定义，未隔离单一 logit 的效果 |
| PR 提升 | 1.36→1.67，无法支撑“完全消除 collapse” |
| Slot sensitivity | 表中 0.3502/0.0038≈92.2，91.4× 需要提供未舍入数值 |
| 40 Hz control | 24.2 ms 对应推理吞吐能力，真实重规划为 10 Hz |
| MPC frequency | 5 Hz，与核心政策的 10 Hz 需要明确区分 |

Memory 公式应写为：

\[
\tilde h_t=(1-g_t)\odot h_{t-1}+g_t\odot u_t,
\]

\[
h_t=\tilde h_t+\mathrm{FFN}(\tilde h_t).
\]

其余值得立即核对的数字还有：

- 892 个 validation transitions 实际对应 **223 个独立 fork groups**。
- Phase 4 每阶段为 **150 pairs / 300 rollouts**，正文部分位置写成了 300 paired episodes per phase。
- 30.5−24.2=6.3 ms，表中为 6.2 ms，需要说明使用了哪组未舍入延迟。
- 38.4→32.3 ms 的降幅约 **15.9%**，18% 对应的是 seed 0 的 31.5 ms。

---

## W5. 【重大】Language 实验混入太多变量

论文希望证明 sparse conditioning 优于 dense conditioning。

实际对比如下：

| 因素 | R2-H10 | L39+SupCon |
|---|---|---|
| Conditioning layers | 10 | 1 |
| 参数量 | 117.7M | 98.8M |
| SupCon | 无 | 有 |
| Paraphrase augmentation | 需明确对齐 | 15/task |
| Seeds | 1 | 2 |
| Paraphrase SR | 26.7% | 58.3% |
| Clean SR | **78%** | 71% |
| Push SR | **78%** | 68% |

这里同时改变了 architecture、parameter count、regularization 和语言增强策略。

无法判断提升究竟来自哪一个因素。

另外，我检查了 L39 seed 1 的原始 paraphrase JSON：

- Task 3：15 episodes。
- Task 4：10 episodes。
- Task 8：5 episodes。

仅覆盖 **3/10 个任务**。

论文不能让读者误以为语言泛化也覆盖全部十个任务。

更重要的是：

\[
0.9839>0.9633
\]

只能说明这组特征存在 cosine similarity inversion，不能直接证明模型发生 bag-of-words memorization，更不能证明它是闭环失败的根本原因。

语言部分建议降为辅助实验或移入 Appendix。

---

## W6. 引用存在可以直接查出的硬伤

我核查了部分原始来源。

| Citation | 核查结果 | 严重程度 |
|---|---|---|
| `fastwam2026` | **第一作者错误** | 高 |
| `aris2026` | 项目名称与官方当前名称不一致，作者字段不规范 | 中 |
| Qwen4 | **缺少直接引用** | 高 |
| DINOv3 | 有引用 | 正常 |
| SupCon | 有引用 | 正常 |

### Fast-WAM

目前 BibTeX：

```bibtex
author={Chen, Tianyuan and others}
```

实际作者为：

> Tianyuan Yuan, Zibin Dong, Yicheng Liu, Hang Zhao.

[Fast-WAM 原始论文](https://arxiv.org/abs/2603.16666)

这是确定错误，必须改。

### ARIS

官方项目使用的名称是 **ARIS (Auto-Research-In-Sleep)**，当前文献将仓库名称直接作为正式名称。

建议使用 software citation，注明项目维护者、仓库、实际使用的 commit 和访问日期。[ARIS 官方仓库](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep)

### Qwen4

模型名称是真实存在的，但论文没有直接引用模型来源。Gated DeltaNet 和 Hyper-Connections 的引用无法替代 Qwen4 checkpoint 的引用。

应补充 [Qwen4-35B-A3B 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)，并注明实际使用的 revision。

此外，这篇文章适合作为使用 CVPR 2026 模板的课程论文。Qwen4 等材料的发布时间也意味着不宜将其描述成真实的 CVPR 2026 投稿记录。

---

# 四、ARIS 作业要求合规性审查

## 我的判断：有真实使用基础，但 V2 的过程证据不足

如果我是检查作业的助教，我会重点检查以下内容。

| 检查项 | V1 | V2 |
|---|---|---|
| Experiment plan | ✅ | ✅ |
| Paper plan | ✅ | ✅ |
| Experiment tracker | ✅ | ❌ 仍为 V1 |
| Paper-write trace | ✅ | ❌ 未发现 |
| Claim-audit trace | ✅ | ❌ 未发现 |
| 定量审计报告 | ✅ | ⚠️ 存在但覆盖不足 |
| Reviewer feedback | ✅ | ⚠️ 检查时 V2 文件为空 |
| 修改闭环 | ✅ | ❌ 未找到完整记录 |
| 代码及结果 | ✅ | ✅ |

### 4.1 `.aris/traces/` 全部指向旧论文

发现的两个运行目录：

```text
.aris/traces/
├── paper-write/
│   └── 2026-12-12_run01/
└── paper-claim-audit/
    └── 2026-12-12_run01/
```

它们确实包含 request、response 和 metadata。

但是内容明确讨论：

- Bottle slip。
- Aperture baseline。
- DreamWAM。
- `paper/*.tex`。
- 21,000 decision rows。

这些全部属于 V1。

**没有找到针对 `paper_v2/`、Dustbin、Qwen4 或 latent world model 的对应 ARIS trace。**

另外，原有 trace 本身明确记录了：

```json
"review_independence": "same-family",
"acceptance_status": "provisional"
```

以及：

```json
"independence_verified": false
```

这些记录可以作为流程证据，但不能包装为经过验证的跨模型独立审稿。

### 4.2 V2 的定量审计存在明显漏洞

`research/WAM_CLAIM_AUDIT.md` 显示全数 PASS。

但检查 `wam_audit.py` 后发现，Multi-seed 部分的判断条件实际上是：

```python
len(ms) > 0
```

也就是说，**只要有一个 multi-seed 文件，就能够通过该项检查。**

它没有验证：

- 每个实验是否具有三个种子。
- E1 Slip seed 0 是否存在。
- Mean 和 standard deviation 是否正确。
- 论文描述是否与统计结论一致。
- 两组实验是否使用相同的扰动协议。

此外，`wam_figures.py` 中的部分 critic scores 与 cosine similarity 数值直接以常量写入。

因此论文附录中：

> All quantitative tables and figures ... directly from raw JSON records.

这一表述过强。目前无法完整追溯所有数字。

### 4.3 旧计划与新论文脱节

`refine-logs/EXPERIMENT_TRACKER.md` 仍然是旧版的 bottle recovery 实验。

`EXPERIMENT_PLAN_V2.md` 中仍然保留：

- Seeds 1–2 running。
- Seed 1 running。
- 单种子解释被排除的预设结论。

但结果已经完成，且多种子结果并不支持该预设结论。

这会让助教怀疑 V2 的计划文档是否只是实验之后补写的总结。现有材料无法确认其实际生成顺序。

### 合规评分

| 场景 | 预计得分 |
|---|---:|
| 只检查英文论文和 PDF | 90–94 |
| 检查代码、实验结果与论文质量 | 82–88 |
| 严格检查 ARIS 过程与可追溯性 | **65–78** |

由于没有看到课程原始评分细则，以上属于审稿预估，无法据此断言违反课程硬性规定。

**我不会认定你没有使用 ARIS，但目前确实无法凭这些文件充分证明 V2 完整经历了 ARIS 工作流。**

最干净的补救方法是实际针对 V2 执行一次完整的 ARIS review、claim audit 和 revision 流程，保留真实产生的记录，并明确说明从 V1 转向 V2 的过程。不要伪造历史 trace，也不要将旧 trace 改名冒充新版。

---

# 五、最值得立即修改的 Top 5

| 优先级 | 行动 | 预期收益 |
|---|---|---|
| **P0** | 修复物理扰动协议，记录实际触发时间、目标物体与抓取状态，区分两套扰动实验 | 恢复实验有效性 |
| **P0** | 补跑 E1 seed 0 Slip，按种子报告所有结果，降低 Dustbin 主张 | 消除统计硬伤 |
| **P0** | 删除三位小数一致、87% 证明 chattering 等错误结论，增加 random selection 和 GT reranking 对照 | 提升核心贡献可信度 |
| **P1** | 将论文收束为一条主线，语言部分降为辅助实验 | 提升叙事和创新性 |
| **P1** | 对 V2 真正运行 ARIS 审稿与审计，更新 tracker、修正引用、建立 claim-to-evidence 对照 | 降低课程合规风险 |

---

# 六、如果由我担任 Area Chair，建议如何重新定位？

我建议保留 V2，重新确定主贡献。

推荐标题：

> **When Better Predictions Fail to Improve Control: A Closed-Loop Audit of World-Action Manipulation**

全文围绕一个问题展开：

> Why do improved offline metrics and predictive capabilities fail to translate into improved closed-loop manipulation?

三个实验模块重新建立主次关系：

- **第一部分：** Spatial anchoring 建立一个可靠的 reactive policy，并揭示 offline loss 与闭环能力的脱节。
- **第二部分（核心）：** 验证候选动作存在改善空间，研究为什么 latent world-model planning 仍然失败。
- **第三部分（辅助）：** 语言条件实验进一步展示 representation quality 与实际控制能力之间的差异。

Dustbin 作为 ablation 保留，诚实报告其高方差。

这样即使多种子结果没有显著提升，论文的核心研究问题依然成立。

---

**最终评价：**

这篇论文已经拥有足够支撑优秀课程作业的实验材料。当前最需要做的是减少未经证实的因果结论、修正实验协议，并补齐可追溯的研究过程。

如果上述 P0 问题得到解决，我预计其严格 CVPR 模拟评分能够提升至 **6/10（Borderline / Weak Accept）**，课程作业具备达到 **90–95 分**的潜力。

**当前版本不建议直接提交。**

