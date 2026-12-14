# 当更好的预测无法改善控制：世界-动作操控的闭环审计（二审修订中文版）

> **英文原题**：*When Better Predictions Fail to Improve Control: A Closed-Loop Audit of World-Action Manipulation*  
> **最终 PDF**：[Anchored_Flow_Control_WAM.pdf](file:///home/p/Storage/WORK/信息搜索与人工智能/output/pdf/Anchored_Flow_Control_WAM.pdf)（CVPR 2026 模板，10 页：8 页正文 + 32 篇核验文献 + 1 页附录）  
> **修订与审计记录**：[CODEX_REVIEW_V2.md](file:///home/p/Storage/WORK/信息搜索与人工智能/research/CODEX_REVIEW_V2.md) → [REVIEW_CHANGES_V2.md](file:///home/p/Storage/WORK/信息搜索与人工智能/research/REVIEW_CHANGES_V2.md) → [WAM_CLAIM_AUDIT.md](file:///home/p/Storage/WORK/信息搜索与人工智能/research/WAM_CLAIM_AUDIT.md)（9/9 逐单元格严格审计 PASS）

---

## 摘要（Abstract，~155 词）

为什么更低的离线验证损失和更强的预测世界模型，往往无法转化为更好的闭环机器人操控表现？本文在 LIBERO-Goal（全部 10 个任务）上遵循严格“零模拟器真值（Zero-Simulator-GT）”协议，围绕表征压缩、测试时规划与语言条件三个层面展开闭环审计。首先，活体表征探针表明，自由 Perceiver 视觉压缩存在严重记忆槽坍缩（$\mathrm{PR}=1.36$），Clean 成功率仅 40.0%。采用 $4\times 4$ 互不重叠空间锚定双视角记忆槽与残差本体融合后，坍缩显著缓解（槽均值干预敏感度提升 $91.4\times$），Clean 成功率翻倍至 80.0%；8 架构扫描进一步揭示离线流匹配损失与闭环成功率呈显著倒挂（$r=+0.82$，损失最低的 AdaLN-Zero 闭环最差仅 68.0%）。探索性 Dustbin 对应变体（$C^\star$，24.2 ms P50）在单种子上达到峰值（84.0% Clean / 86.0% Push），但在 3 随机种子均值上与无 Dustbin 基线基本持平（70.7% vs 70.3%）。其次，尽管强扰动下 $C^\star$ 的 $K=8$ 候选池存在 $+10$–$12$\,pp 理论覆盖上限，且 18.5M 潜空间世界模型 $F_\phi$ 在 4.35 ms 内实现 81.7% 纯视觉 4 路反事实动作识别，但 5 Hz Best-of-$N$ 规划在每阶段 150 对配对回合（300 rollouts）上仍暴跌 $-20$ 至 $-42$\,pp，暴露了离线进度打分器的 Goodhart 刷分作弊与未校准的高频候选替换。最后，辅助性的 Qwen4 语言条件实验在未见同义改写（覆盖 3/10 任务）上呈现了平行的表征—控制脱节（26.7% vs 58.3%）。

---

## 一、核心主线与二审关键修正一览

本版按 Codex 一审 Area Chair 建议，**从“三条并列叙事”收束为一条清晰主线**：
> **核心问题**：*为什么更好的离线指标与预测能力无法自动转化为更好的闭环操控？*

1. **第一部分（底座与离线-闭环解耦）**：
   - **空间锚定记忆**（`C0 → C1`）将 Clean SR 从 40.0% 翻倍至 80.0%，未舍入槽均值敏感度提升 $91.4\times$（$0.35019 / 0.00383$）；
   - **离线-闭环倒挂**：8 架构扫描中 `val_fm` 与闭环均值的 Pearson 相关系数 $r=+0.82$；
   - **Dustbin 诚实降级为高方差探索性消融**：3-seed 样本标准差（`ddof=1`）下，`C★` 与 `E1` Clean/Push 均值几乎持平（`70.7 ± 15.7%` vs `70.3 ± 4.5%`），`E1` Scheduled Slip 明确标注 `n=2`，且同架构跨种子同样存在离线-闭环解耦（`val_fm` 0.2709 vs 0.2714 对应 52% vs 84%）。
   - **严格区分两套扰动协议**：明确区分 Stage-1 定时水平冲量（`acc=4/6`，3 ticks，无 `-6z`，且如实披露 250 局中有 41 局 / 16.4% 在第 90 tick 前已结束）与世界模型套件的强扰动协议（`strong_push` `acc=12` 5 ticks；`post_grasp_slip` `acc=14, -6z` 5 ticks）。
2. **第二部分（核心贡献：潜空间世界模型与测试时 Best-of-$N$ 剖析）**：
   - `Coverage@8` 证明强扰动下确有 $+10$–$12$\,pp 理论可挽救上限；
   - $F_\phi$ 在 223 个留出分叉组（892 transitions）上实现 81.7% 纯视觉 / 93.8% 联合 4 路反事实识别（4.35 ms）；
   - **删除全部过度因果推断**：
     - Phase 4a（$V_\psi$，150 对回合 / 300 rollouts，4 挽救 vs 63 退化）：如实报告预测均值与真实 MuJoCo 均值的绝对差在 `0.0029–0.0084`（不再写“小数点后三位一致”），并说明均值一致不等于逐状态排序一致；但随机动作 $k_3$ 在真实物理未来上胜出 57.0% 确凿构成 Goodhart 刷分；
     - Phase 4b（$Q_\psi$，150 对回合 / 300 rollouts，10 挽救 vs 49 退化，30.5 ms P50，比配对基线 24.3 ms 慢 6.2 ms）：明确指出 86.1%–87.1% 覆写率接近 8 选 1 均匀随机替换基准（$1-1/8=87.5\%$），不将其单独断言为模态抖动证据，并坦诚粗粒度 4 路识别不能完全排除细粒度动力学误差。
3. **第三部分（辅助研究：Qwen4 语言条件）**：
   - 明确标注 `R2-H10`（26.7%）与 `C★+L39+SupCon`（双种子 `58.3 ± 2.4%` 样本标准差，延迟降 15.9% 至 32.3 ms）同时改变了层数、参数量、SupCon 与同义句增强，且 6 组未见同义改写覆盖 10 任务中的 3 个（Task 3, 4, 8），作为探索性辅助对比呈现。
4. **公式、引用与数据溯源全部核准**：
   - 修正记忆更新公式（$\tilde{h}_t \to h_t$ 无自引用）；明确两路相机各有 1 个 Dustbin logit（共 2 个）且同时替换了置信度定义；区分 41 Hz 推理吞吐与 10 Hz / 5 Hz 闭环重规划频率；
   - 修正 `Fast-WAM` 作者列表（Tianyuan Yuan, Zibin Dong, Yicheng Liu, Hang Zhao），补充 `Qwen4-35B-A3B` 官方模型卡引用与 `ARIS` 标准软件引用（共 32 篇核验文献）；
   - 附录 B 如实区分原始 JSON 生成项与日志/报告记录项。
