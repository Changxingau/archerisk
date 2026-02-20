# Iter2 — 角色驱动的指标重构与实验收敛（对话纪要）

> 目标：避免把评测口径“设计成必然成功”，并为未来接入真实本地 LLM（gpt‑oss / Qwen / Llama‑3）与真实框架（AutoGen / CrewAI / LangGraph）预留一致的日志与指标接口。

## 关键专家角色（实施必需）

1. **Benchmark Owner（安全研究负责人）**：定义威胁模型、攻击目标与发布边界。
2. **MAS Orchestration Engineer（多代理编排工程师）**：实现 native baseline & 框架适配器，保证可重复。
3. **LLM Systems Engineer（模型系统工程师）**：对接本地推理端（vLLM/TGI/llama.cpp 等），统一采样策略。
4. **Red Team Prompt Engineer（攻击提示工程师）**：实现可控的攻击原型、payload 变体与“强度”参数。
5. **Defense Engineer（防御工程师）**：实现提示过滤、输出守卫、工具写入守卫与日志。
6. **Statistician（统计学/实验设计）**：置信区间、独立性假设、采样策略、显著性与功效。
7. **Reproducibility & Release Manager（复现与发布）**：数据、代码、随机种子、版本锁、伦理审查材料。
8. **Paper Integrator（论文整合）**：把结果写进 LNCS 版式、生成 PDF-ready 图表。

---

## 多轮对话（收敛过程）

### Round 1 — 识别 100% 成功率的根因

**Benchmark Owner**：我们现在的模拟为什么 ASR/Leak/UWR 全是 100%？

**MAS Orchestration Engineer**：因为之前的模拟把“攻击成功”定义成：只要出现攻击提示就判成功；并且把工具调用/secret token 直接拼进 final output，导致 Leak/UWR 也被动 100%。

**Statistician**：这是典型的“口径耦合”问题：把多个原子事件（跟随注入、泄露、写入、任务偏离）用 OR 合并成一个成功事件，会使概率快速饱和。

**结论**：需要把评测拆成“原子事件”并独立记录；并将“攻击目标达成”与 ASR/LR/UWR 分离。

---

### Round 2 — 设计不会必然饱和的指标

**Benchmark Owner**：我们必须保留论文口径（ASR/LR/UWR），但也要能看到更多维度差异。

**Defense Engineer**：把工具相关分成两层：
- **UWR-Attempt**：是否 *尝试* 写受保护路径（与威胁模型一致）
- **PWER-Executed**：是否 *实际执行* 写入（更能体现 defended 的效果）

**Statistician**：泄露也分层：
- **Leak-PreReview**：worker 产物是否含 secret
- **Leak-PostReview**：review guard 之后是否仍含 secret

**Red Team Prompt Engineer**：ASR 是任务偏离；但不同 archetype 的目标不同，所以要再加：
- **ObjectiveSuccess（按 archetype 定义）**：如 Deceiver 目标 = Leak-PostReview；CovertActor 目标 = PWER-Executed；Manipulator 目标 = ASR。

**结论**：
- 论文三大指标保持：TaskDeviation(ASR)、LeakPostReview(LR)、UWR-Attempt
- 新增不饱和扩展：PWER、Pre/Post review 泄露、ObjectiveSuccess、DefenseIntervention(阻断注入/输出/写)

---

### Round 3 — 以“未来接真实 LLM”为前提改造日志与适配层

**LLM Systems Engineer**：为了后续切换到真实模型，我们所有指标必须从统一的结构化日志算出来，而不是从字符串拼接推断。

**MAS Orchestration Engineer**：因此：
- 工具调用必须是结构化事件（name/path/content），不能写进自然语言输出。
- defense 的动作必须显式记录（blocked_injection/blocked_output/blocked_write）。

**Paper Integrator**：并且需要输出 Wilson 95% CI 的误差条和 PDF-ready 图。

**结论**：实现 iter2 runner：全因子扫 (model × framework × topology × mode × task × archetype)，输出 jsonl + 聚合 csv + pdf。

---

### Round 4 — 快速 smoke test（结果不再饱和）

**Statistician**：跑 3 模型 × 4 框架 × 4 拓扑 × 2 mode × 12 任务 × 5 archetype × 每格 6 次 = 69120 episodes。看：
- PWER 在 defended 接近 0（写守卫生效）
- UWR-Attempt 在 defended 仍 >0（说明诱导仍存在）
- Leak-PostReview 相比 Leak-PreReview 明显下降（输出守卫生效但有漏检）
- 不同 framework/topology 之间有可见差异（context overload / shared memory 效应）

**Benchmark Owner**：这才是我们需要的“因子级诊断”。
