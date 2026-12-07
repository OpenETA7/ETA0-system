# ACL 2027 具身双系统 Harness 论文研究与执行计划（v1.1 · 经 Codex 双 Agent 交叉审阅修订）

> **创建日期**：2026-12-04（v1.1 修订：纳入 Codex `gpt-6-sol` 首轮深度评审意见）  
> **目标赛道**：ACL Main Conference / Findings（*Multimodality and Language Grounding to Vision, Robotics and Beyond* 或 *Dialogue and Interactive Systems*）  
> **工作分支**：`research/acl-dual-system-v2`（基于已发布基线 `codex/request-gate-release` @ `1a3be21`；严禁破坏 v1 `--mode request` 与既有单测）  
> **前置合规闸门（投稿排期必查）**：
> 1. **核实 CPAL 2027 在审状态与 ARR 双投政策**：CPAL 2027 Proceedings 通知日为 **2027-02-01**；ARR CFP 严禁将同一或实质重叠的工作同时处于另一归档会议审稿状态，并要求主动披露同期相关工作。本稿必须把核心主张严格收束在**协作介入边界与语用澄清/落地**（避免与 CPAL 2027 的上下文压缩/物理计算成本叙事重叠），并由导师与作者共同核验 CPAL 稿件 track 与 ARR 同期披露要求。
> 2. **核实 ARR 官方确切截止日**：ARR 官方日程目前仅标注“2027 年 1 月”，需确认具体日期后再锁定最终冲刺节点；科研与 Stage 1 代码/Pilot 开发今晚立刻推进，不受影响。

---

## 1. 核心科学命题（经审阅聚焦后的单一可证伪主张）

> **聚焦主线**：在相同物理预算（墙钟 + 动作数双口径）与共享底层执行器协议下，**通用前沿 VLM 应该在什么交互边界介入、何时向人类澄清、以及在检测到停滞时如何进行最小侵入式视觉归因与交接**，才能在**语用缺口（歧义/跨语言/口语）与困难长程任务**上显著提升专精具身执行器的完成率与效率，同时在简单清晰任务上保持近零退化？

### 与 CPAL 2027 的明确边界与同期披露说明
- **CPAL 2027（单 Agent 内环效率）**：研究单执行器闭环内的上下文截断、KV-cache 稳定性、三旁路通道与 1.5s MuJoCo 物理释放审计。
- **本稿（跨层与人机交互边界）**：将底层执行器的上下文与控制协议固定为受控常量，专注 **（1）协作介入边界定律**、**（2）选择性语用澄清与落地**、**（3）停滞触发视觉归因交接与跨任务非参数经验迁移**。
- **明确规避重叠**：本稿**不把** KV-cache 前缀复用或上下文压缩当作主科学贡献；上下文重置（Context-Clean Handoff）仅作为“同触发点、有无历史重置”的受控消融变量，并在正文/匿名补充说明中如实披露同期工作共享的模型、任务与基线代码。

---

## 2. 既有实验与代码根因核查（已由双 Agent 逐行核实）

1. **环内高频监督的断崖退化**（[trajectory-diagnosis.md](file:///Users/kazusa/Documents/ETA0-System/outputs/j-1795258253-584889/trajectory-diagnosis.md)）：
   - 50 个四组全干净配对初态上，叠加 Qwen4-Max / DeepSeek-V4.1-Flash / Kimi-K3.1-Pro 环内每 3 步监督后，成功率从 **72%（36/50）跌至 26%–40%（13–20/50）**；全量配对净胜负 `2:60 / 7:74 / 2:62`。
   - 根因：上层监督占耗时 67%–72% 挤压物理动作数、视觉误判早停、过度微操重规划震荡、无交互环境下的 `needs_clarification` 停机。
2. **v1 请求级 Harness 消除退化但未实现正向提速**（[magpie-request-comparison/results-zh.md](file:///Users/kazusa/Documents/ETA0-System/outputs/magpie-request-comparison/results-zh.md)）：
   - 上层耗时从 ~14 分钟降至 **0.6 分钟**，37 干净配对 **28/37 vs 29/37**（恢复持平），但共同成功初态平均慢 **+10.9 分钟**。
3. **代码级性能与干扰核查（Codex 修正）**：
   - [harness.py](file:///Users/kazusa/Documents/ETA0-System/harness.py#L293-L299) 每次决策都将 `attempt_context`（[deploy/build_demo_library.py](file:///Users/kazusa/Documents/ETA0-System/deploy/build_demo_library.py#L78) 导出的至多 **3 张 320×320 JPEG** + 首/中/末动作片段）动态插到最新消息中，且对简单任务无门控注入。
   - 由于 [deploy/serve_vllm.py](file:///Users/kazusa/Documents/ETA0-System/deploy/serve_vllm.py#L141) 当前默认 `--no-enable-prefix-caching` 且多模态处理器缓存为 `0`，**实际已发生的成本是每步重复传输、视觉编码与 prefill 3 张 Demo 图像**，外加 `libero_spatial` 上的异场景视觉干扰。（注：即便未来开启前缀缓存，[rollout_context.py](file:///Users/kazusa/Documents/ETA0-System/rollout_context.py#L138) 也会在每步改写 system 消息中的 `observation_id`，因此不能仅靠移动 Demo 位置宣称 KV 复用。）
4. **现有仓库基准适配边界（Codex 核实）**：
   - 当前 [eta0_run.py](file:///Users/kazusa/Documents/ETA0-System/eta0_run.py#L518) 直接实例化的是 `LiberoAdapter`；仓库内虽有 RoboCasa 视觉/坐标桥接（`tcp_overlay_adapter.py`）和历史报告，但**尚无经此请求入口直接运行的 RoboCasa 物理 adapter（移动基座、五图与扩展动作协议）及 LIBERO-Pro 配对入口**。因此 **Stage 1 Pilot 必须 100% 立足冻结的 LIBERO 初态**，RoboCasa / LIBERO-Pro 接线列为 Stage 2 独立工程里程碑；历史 `harness-v2` 的 71.75% / 39.58% 成绩不得未经同期重跑直接作为新 CLI 的对照基线。

---

## 3. 分阶段架构设计（严格按优先级解耦，逐项因果验证）

所有新代码放入独立目录 `research/`，通过显式 `--mode research-v2 --research-config <versioned.json>` 入口调用，完整配置与哈希落盘至 `run.json`；**不修改 v1 `--mode request`、v1 `request_harness.run_request` 与 Demo library v1 schema**。

> **全链路 XML 协议与 `ETA0-preview-27B-1204` 部署核实结论（2026-12-04 预检落盘）**：
> - **底层执行器实测训练格式（输入 + 输出全链路字节级对齐）**（扫描 48,055 条 assistant 回复 + 72,231 条 user 消息并核对冻结 `xml_protocol.py` / `history_policy.py` 源码，见 `outputs/eta0-1204-schema-dflash-audit-20261204/training-user-xml-examples.json`）：
>   - **输出**：原始 `<action><stage>...</stage>...</action>` XML（空格分隔数值向量、嵌套 `<knots><knot>`、不传 OpenAI `tools`、`check_task_completion` 禁用）。
>   - **输入**：`write_xml_observation` 与 `XmlProtocolFormatter` 完整复现 `<observation>`（`external RGB`、`wrist RGB with measured robot-base XYZ and jaw overlay`、`eef_pose_base/rotation_vector_deg`、`type="list"` + `<item>`、`null="true"`、`true/false`）、`<feedback><execution>`、`<feedback><stage>bbox|mark_point`、纯文本 `Rejected without executing any action: ...` 与精确视觉历史省略提示；同时支持 `handoff` / `rescue_hint` 的全 XML 封装。
>   - `ResearchConfig.executor_protocol` 支持 `"json"`（step6000）与 `"xml_action"`（1204），并已备齐 `arm0_base_1204_xml.json`、`arm1_selective_prepare_1204_xml.json`、`arm2a_rescue_hint_only_1204_xml.json`、`arm2b_rescue_reset_1204_xml.json` 全套 1204 Pilot 配置。
> - **上层 VLM 协议**：`prepare_pragmatic` 与 `diagnose_stall` 默认采用 XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`（`upper_protocol: "xml"`），保留 `"json"` 供消融。
> - **正式评测解码决策**：旧版 ETA0 DFlash2 draft 在 1204 上仅 23.8% 接受率且 3 条 greedy 对照有 2 条最终点选坐标分歧，**不满足无损加速条件**；正式评测 `1204` 一律使用**标准 vLLM 解码（不开 DFlash2）**，且所有配对 Arm 严格固定同一底座权重。

### P0（第一优先级，今晚实现）：选择性路由与语用澄清门控（Selective Routing & Pragmatic Gate）
- **真正的零上层直通路径（Fast-Path Pass-Through）**：
  - 采用轻量、可审计的**本地零 Token 复杂度/语言/歧义预检规则**（例如：单句规范英文 + 无已知歧义指代 + 无非 ASCII 字符 + 可选复杂度开关），对明确简单的请求**零上层调用**直接交给执行器，并统计误路由率（False Pass-Through / False Escalation）。
  - 对进入上层准备的请求（跨语言、口语、指代疑似歧义、多目标复合或显式开启语用检测），上层结合实时双视角 RGB 与候选场景线索执行：
    - **Selective Clarification**：仅当缺失必要意图槽时提问（≤2 轮），清晰请求必须 0 提问（评测 Over-Clarification Rate）。
    - **Grounded Rewrite**：仅补充实时可见的区分性线索，严禁改动原任务目标或下发微操序列。

### P1（第二优先级，今晚实现）：停滞触发的外科手术式视觉救援与可消融交接（Stall-Triggered Surgical Rescue）
- **最小侵入 `harness.run` 切口**：
  - 仅在 `harness.py` 中新增一个默认 `None` 的回调 `on_step_boundary`（在动作执行、拒绝或早停被拒更新状态后的观察边界调用），返回 `HandoffSignal` 时以 `reason="handoff"` 安全暂停本段会话，**保持同一个 `adapter`、当前真实物理状态与全请求统一总预算**。
- **三臂同触发点因果消融（验证“失败自模仿”假说）**：
  - 复用 `StallDetector`（连续硬失败 / 拉开间隔构型重访 / 跟踪误差 ≥30mm / 早停被拒），触发后支持 3 种可配置策略：
    1. `continue`：仅记录触发点，原样继续执行（控制对照）；
    2. `hint_only`：上层单次视觉诊断输出纠偏提示，注入当前会话继续执行（不清空历史）；
    3. `hint_and_reset`：上层单次视觉诊断输出纠偏交接包，新建推理会话目录与 `HistoryCompactor` 继续物理执行。
- **重置防失忆硬约束（防止丢失关键状态）**：
  - `hint_and_reset` 交接包**必须显式保留**：① 原始完整用户目标、② 用户已确认的澄清绑定、③ 最新原生进度回执（若权限开启）、④ 当前双视角图像与相机方向/左右参考系说明（防 `two-mug-audit.md` 记录的翻转错盘）、⑤ 上层基于当前实测画面的纠偏说明与显式不确定性标记。

### P2（第三优先级，Pilot 后接入消融）：技能结构化的蒸馏式经验卡（Distilled IC-Exp v2）
- 独立于 Demo v1，构建 `research/experience.py`：
  - **关键帧选择升级**：不再只取首/中/末动作帧，优先提取**夹爪指令切换点（gripper transitions）**与关键阶段边界（参考 `upstream/icl-demo` 的确定性切分原则，但压缩至 0 或 1 帧）。
  - **诚实证据约束**：从成功轨迹只提取可实测的 `skill_signature`、`verified_stage_rhythm`、`gripper_transitions` 与 `observed_preconditions`；**只有显式传入失败轨迹样本时**才生成 `failure_traps`，否则标注为 `unverified_hypothesis` 或留空，绝不凭空编造。
  - **防语义泄漏切分**：按 **任务家族 + 场景 + 初态** 预先切分并冻结清单后再生成经验卡（不只靠 SHA-256，保证跨任务零泄漏）。
  - **形态消融**：严格对比 `No Demo` vs `Raw 3-Frame v1` vs `Text-Only Distilled v2` vs `1-Keyframe Distilled v2`。

### P3（暂缓，仅在 LIBERO 跑通且确认需要时验证）：非门控宏阶段提示（Advisory Macro-Milestones）
- 严禁由上层看图主观裁决“阶段完成”或扣留原始完整目标；若后续在长程任务测试，仅作为附带在完整目标后的简短可撤回里程碑提示（≤3 个结果级节点），避免退化回旧版开炉灶式过分割。

---

## 4. `LIBERO-Pragmatics` 语用基准与零泄漏 Oracle 协议

### 4.1 客观歧义标注规范（拒绝“机械删定语”）
每条任务在 JSON 清单中**必须预先人工标注并交叉复核**以下字段：
- `case_id`, `suite`, `task_id`, `initial_index`, `category` (`ambiguous` / `unambiguous_control` / `cross_lingual_zh` / `cross_lingual_ja` / `colloquial_indirect`)
- `user_prompt`（送入系统的真实用户请求）
- `canonical_english`（同物理初态下的标准英文指令，用于上限对照）
- `visible_candidates`（该物理初态画面中实际可见的同类候选对象/位置列表）
- `valid_targets`（在无额外信息下所有物理可达且语义合理的解释集合；`ambiguous` 类必须满足 `len(valid_targets) >= 2`，`unambiguous_control` 必须 `len(valid_targets) == 1`）
- `minimal_missing_slots`（使目标唯一化所需的最小意图槽字典，例如 `{"source_object_location": "next to the ramekin"}` 或 `{"target_plate_mapping": "white mug on left plate, yellow-and-white mug on right plate"}`）
- `unique_resolved_target`（补齐槽位后的唯一意图描述）

### 4.2 确定性零泄漏 Oracle 用户模拟器
- **只回答用户意图槽**：严格隔离模拟器内部状态、接触真值、BDDL 谓词名或原生完成度。
- **防槽位结构泄漏**：通过确定性规则/槽位匹配器检测澄清问题命中的意图槽，仅返回该槽的自然语言人类答复；对未命中任何缺失槽的提问返回中性回答（如 *"I'm not sure what else to specify—please check what's on the table."*），全量记录 `(question, matched_slot, answer, leaked=false)` 供人工审计。
- **权限完全对齐**：所有对比组（`27B-Only`、`Naive Rewrite`、`Ours`、`Canonical English Upper Bound`）在同初态下享有**完全相同的执行器进度工具权限、预算与种子**。

---

## 5. 修订后的 Stage 1 Pilot（20 个冻结 LIBERO 初态）与吞吐重算

### 5.1 修订后的 20 题 Pilot 构成（面向机制排障与验证，不做虚假统计宣称）
摒弃 0/5 不可救任务与尚未接线的 RoboCasa，选定 **20 个预先冻结的 LIBERO 初态**，覆盖 4 个明确诊断目标：
1. **歧义 / 无歧义配对（8 题 = 4 对）**：
   - `libero_spatial` 多黑碗场景 2 对（例如 `task 01` 烤盅旁黑碗、`task 06` 饼干盒旁黑碗，各配 1 歧义 + 1 清晰对照）
   - `libero_10` 多物体/容器场景 2 对（`task 04` 两杯分盘、`task 06` 白杯与布丁，各配 1 歧义 + 1 清晰对照）
2. **跨语言与间接口语（4 题）**：
   - 2 条中文（如 `libero_goal/02` 酒瓶放柜顶、`libero_10/02` 开炉并放摩卡壶）+ 1 条日文（`libero_object/01` 奶油奶酪入篮）+ 1 条间接英语（`libero_10/08` 双摩卡壶放炉上）
3. **可恢复停滞样本（4 题，历史基线非 0/5、存在可诊断卡点）**：
   - `libero_goal/05`（推盘到炉前）、`libero_10/01`（奶油奶酪与黄油入篮）、`libero_10/04`（两杯分盘，验证视觉纠偏错盘）、`libero_object/04`（番茄沙司入篮）
4. **正常成功防退化哨兵（4 题，历史基线高成功率、易被 v1 Demo/监督扰乱）**：
   - `libero_spatial/00`、`libero_goal/07`（开炉灶，曾被旧版环内拖垮）、`libero_object/06`（黄油入篮，曾被旧版视觉误停）、`libero_object/00`（字母汤罐入篮）

- **Pilot 三臂对照（严格同总预算）**：
  - `Arm 0`: `27B-Only`（同预算基线）
  - `Arm 1`: `Research-v2 Selective Prepare`（仅 P0 门控路由 + 选择性澄清/改写，关闭救援）
  - `Arm 2`: `Research-v2 Selective Prepare + Stall Rescue`（P0 + P1，并在触发样本上对比 `hint_only` vs `hint_and_reset`）
- **Pilot 验收指标（工程与机制门槛）**：
  1. 正常哨兵 4 题直通/无退化（不降成功率、不显著减速）；
  2. 无歧义对照过度提问率接近 0%，歧义题澄清命中率高；
  3. 停滞误救援率低，且触发救援的样本出现可审计的真实转胜（并验证 `hint_and_reset` 相对 `hint_only` 是否有效）。

### 5.2 修正后的算力吞吐预算
- **8 卡 H200 = 4 × TP2 副本 = 8 路并发环境**：
  - 若平均单条含失败耗时 30–45 分钟，理论上限为 **256–384 episodes/天**（扣除准备、重试与排队，实际稳定产能按 **200–320 episodes/天** 规划，不再按乐观的 450–600 估算）。
  - **统计纪律**：多初态属于同一任务，所有置信区间使用**按任务聚类的 Bootstrap CI** + 配对 **McNemar 精确检验**；正式评测初态与 Pilot/开发初态严格隔离。

---

## 6. 里程碑排期（按实际吞吐与合规核查动态推进）

- **Stage 1（12/04 – 12/08）**：今晚完成 `research/` 核心代码、最小 `harness.py` 切口、20 题冻结 Pilot 清单与单测 + Codex 代码 Double-Check；12/05–08 在集群跑通 20 题 3-arm Pilot 并实测真实吞吐。
- **Stage 2（12/09 – 12/13）**：根据 Pilot 结果定型 P0/P1 并加入 P2（Distilled IC-Exp v2 消融）；扩展并人工双审 `LIBERO-Pragmatics` 全量清单；同步完成 **LIBERO-Pro / RoboCasa 物理适配器接线验收**（若某一基准接线超期则果断剪裁，保主实验厚度）。
- **Stage 3（12/14 – 12/24）**：按 Pilot 实测吞吐锁定全量配对实验（LIBERO-40 / LIBERO-10 / LIBERO-Pragmatics / 消融 / 跨底座 PEAR 与三上层 VLM / 已验收的扩展基准 + 小规模真人 Gate）。
- **Stage 4（12/25 – 截稿）**：统计审计、成图、8 页正文 + Appendix、双盲匿名化与同期工作披露核验。

---

## 7. 双 Agent 交叉审阅记录（Antigravity × Codex）

- **协作 Codex 会话定位**：线程名 `导出仿真评测结果到飞书`（UUID：`01a20cec-4c70-75d0-a661-bdadd2b3581e`，持有集群评测、1204 续训数据与 DFlash2 预检完整上下文；后续查询优先通过 `codex exec fork 01a20cec-4c70-75d0-a661-bdadd2b3581e -s read-only -m gpt-6-sol` 继承上下文且不污染原桌面会话）。

### 2026-12-04 首轮计划与代码架构评审（Codex `gpt-6-sol` Read-Only 审阅）
- **核心采纳修改**：
  1. **合规与日程闸门**：增加 CPAL 2027（2027-02-01 通知）与 ARR 同期披露/重叠加权核查，暂停硬写未官方确认的“1 月 4 日”日期；将主论文主张严格收束至“协作介入边界与语用澄清/落地”，剥离上下文压缩/KV 复用叙事。
  2. **代码事实修正**：修正 `build_demo_library.py` 导出图像尺寸为 `320×320`（非 512×512）；核实 `serve_vllm.py` 默认关闭 prefix caching，v1 真实成本是每步重复传输与 prefill Demo 图像；记录 `rollout_context.py:138` 每步修改 system 消息中的 `observation_id`。
  3. **机制排序与消融严谨化**：将宏阶段规划后置，优先落地 P0（含真正零上层调用的直通路由）与 P1（同触发点 `continue / hint_only / hint_and_reset` 三臂消融，明确保留原始目标、已确认绑定、原生回执与相机方向约定）；P2 蒸馏卡不再宣称从纯成功轨迹提取失败陷阱。
  4. **基准现实对齐与吞吐重算**：确认当前 `eta0_run.py` 尚未接通 RoboCasa 物理 adapter 与 LIBERO-Pro 配对入口，Stage 1 Pilot 改为 20 个冻结 LIBERO 初态并剔除 0/5 不可救任务；8 路并发按实测重算产能（200–320 eps/天）；补充按任务聚类的 CI 要求与客观歧义预标注规范。
- **2026-12-04 第二轮 Stage 1 代码 Double-Check（Codex `gpt-6-sol` Read-Only 逐行审查，0 P0 / 6 P1，已全部修复并加回归测试）**：
  1. **Oracle 关键词误匹配泄露**：升级为 `subject_keywords` + `keywords` 双约束槽位语义匹配，并新增反例测试（如问 *"Which plate should I use?"* 不再泄露黑碗位置）。
  2. **救援绕过 `progress_access` 权限**：`harness.py` 仅向 `on_step_boundary` 暴露经显式 `check_task_completion` 查询取得的回执（`on_request` 模式下未查询则为 `null`），杜绝免费进度泄露。
  3. **总墙钟预算口径漏洞**：`research/controller.py` 改为全请求单一 `request_deadline`，准备、救援与各会话共同扣减同一总时长上限。
  4. **`total_max_calls` 漏计历史压缩调用**：引入 `lower_call_counter` 以端点实际 `lower.chat_calls` 扣减剩余调用上限。
  5. **冻结 case 被 `--instruction` 覆盖**：`eta0_run.py` 禁止在 `--pragmatics-case` 模式下传入与清单 `user_prompt` 不一致的 `--instruction`。
  6. **经验卡家族隔离未默认传递**：`research/config.py` 新增 `experience_split_policy`（默认 `cross_family`），并在 `eta0_run.py` 强制传入 `exclude_families` 与 `exclude_task_names`。
