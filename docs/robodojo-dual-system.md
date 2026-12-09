# RoboDojo Event-Driven Dual-System Prototype

A modular, APC-preserving dual-system prototype (`robodojo_dual/`) pairing a **System-2 frontier VLM supervisor** (XML `<tool_call>` protocol) with a **System-1 `ETA0-preview-27B-1204` executor** (native `<action><stage>...</stage>...</action>` XML protocol, `reasoning_effort="low"`) for RoboDojo manipulation tasks.

## Why Event-Driven (Lessons from LIBERO & RoboDojo Wave 0–7)

1. **No periodic in-loop micromanagement**: Calling a frontier VLM every 2–3 steps starves physical actions, triggers premature stop errors, and induces replanning oscillation. Here System-2 runs **only** on:
   - **Turn 0**: Scene grounding, subgoal decomposition, arm assignment/lock, and calibrated RGB-D target anchoring.
   - **Physical Milestones**: Post-grasp lift (`>= 45 mm`) and post-release lift (`>= 25 mm`) visual closed-loop verification.
   - **Deterministic Stalls**: Repeated physical stops (`physical_contact_penetration_limit`, `ik_candidates_in_collision`, `ik_search_no_valid_solution`), repeated schema/guardrail rejections, spatial stagnation, or low-frequency gated heartbeat audits (`>= 7` macros, suppressed after recent intervention).
2. **Volatility-Ordered 4-Block Prefix-Stable & Stage-Compacted Context (`robodojo_dual/context.py`)**:
   - **Block 1 (Episode-Static Prefix)**: `messages[0]["content"]` plus the optional pinned Turn-0 external RGB reference (`include_init_image=true`, preserving initial object colors on visual-memory tasks such as `cover_blocks`) stay 100% bit-identical across every turn, across stage rollovers, and across System-2 clean-session resets.
   - **Block 2 (Stage Snapshot $v_m$)**: Under `context_layout="stage_compact"` (default, `stage_stride=6`), earlier observations fold deterministically (zero extra LLM calls) into a bounded `<stage_snapshot>` JSON block carrying dual-arm TCP boundary state, subgoal ledger, grounded System-2 anchor, confirmed 3D `mark_point`/`bbox` landmarks, compact executed actions, and recent errors.
   - **Block 3 (Within-Stage Append-Only History)**: Strictly append-only within each $K$-observation stage — zero in-place image eviction and zero in-place visual-query preview stripping — preventing vLLM APC KV-cache thrashing and keeping multi-worker KV occupancy bounded.
   - **Block 4 (Dynamic Turn Tail)**: Live camera frames, measured TCP overlay, budget counters, and `<supervisor_directive>` XML sit strictly at the tail.
   - Supports `"stage_compact"` ($K=6$ default, bounded-context Pareto optimum), `"prefix_stable"` ($K=\infty$ lossless append-only), and `"legacy_batch_evict"` for controlled ablations (via config JSON or `--context-layout` / `--stage-stride` CLI flags).
3. **Zero-Physics Grounding & Surgical Override Hooks**:
   - **Visual Grounding Anchor (`anchor_pixel` / `anchor_bbox`)**: Runs read-only calibrated RGB-D projection (`mark_point_query` / `bbox_query`) returning world-mm quantiles (`q10`/`q50`/`q90`) and `recommended_grasp_z_mm` directly into `<supervisor_directive>`.
   - **Safe Retreat (`safe_retreat` / `reopen_and_retreat`)**: Deterministic checked vertical escape (`+50 mm`) when trapped in collision/penetration.
   - **Return-to-Origin Gate**: Blocks premature `move_toward_start` until System-2 verifies placement (`target_verified=true`); optionally executes deterministic open → lift clear (`z >= 880 mm`) → `move_toward_start` (`enable_auto_return_to_origin_override=true`).
4. **Built-in `ETA0-preview-27B-1204` H8.1 Hard Guardrails**:
   - Strictly forbids `<stage>finish</stage>` (0 supervised examples in `1204`).
   - Enforces `dz >= -40 mm` and forbids descending + `gripper=close` across both `move_to` and `motion_traj` (including segment 0 from current measured TCP).
   - Rejects slanted descent/close/pixel-approach (`pitch_from_top_down_deg >= 20°`), unrequested single-arm switches, and mid-air opens after IK collision stops.
   - Ready for continuous `gripper_openness` (`[0.0, 1.0]`) via `allow_continuous_gripper: true`.

## Ablation Configurations

| Config | Mode | Upper Calls | Key Mechanism |
| --- | --- | --- | --- |
| `robodojo_dual/configs/arm0_h81_single.json` | `single` | `0` | Pure System-1 `ETA0-1204` + H8.1 guardrails |
| `robodojo_dual/configs/arm1_plan_and_ground.json` | `plan_and_ground` | `<= 3` | Turn-0 subgoal plan + RGB-D pixel/bbox grounding |
| `robodojo_dual/configs/arm2_event_dual_hint.json` | `event_dual` | `<= 12` | Full event-driven QA + stall recovery + override hooks (in-place directive) |
| `robodojo_dual/configs/arm3_event_dual_reset.json` | `event_dual` | `<= 12` | Full event-driven + non-amnesic clean-session handoff + auto return-to-origin |

## Quick Start

### 1. Local Calibrated Dry-Run (No GPU Required)

```bash
python -m robodojo_dual.cli --dry-run
```

### 2. Connecting Directly to Live RoboDojo `EvalEnv` (Official Adapter Included)

`robodojo_dual/adapter.py` now ships the verified Isaac Sim `EvalEnv` adapter (`RoboDojoEvalEnvAdapter` for single-room / `XPolicyLab` `eval_one_episode`, and `MultiRoomRoboDojoCoordinator` + `RoomBenchmarkSlice` for N-room lockstep GPU batching):

```python
from robodojo_dual import DualSystemRunner, RoboDojoEvalEnvAdapter, load_config
from robodojo_dual.clients import LowerETA0Client, UpperVLMClient

cfg = load_config("robodojo_dual/configs/arm3_event_dual_reset.json")

lower = LowerETA0Client(
    base_url="http://<eta0-vllm-host>/v1",
    model="ETA0-preview-27B-1204",
    reasoning_effort=cfg.lower_reasoning_effort,  # mandatory "low"
)
upper = UpperVLMClient(
    base_url="https://<frontier-vlm-host>/v1",
    model="<frontier-vlm-model>",
    api_key="<api-key>",
)

# Inside XPolicyLab's eval_one_episode(TASK_ENV, model_client) or standalone script:
adapter = RoboDojoEvalEnvAdapter(TASK_ENV, env_idx=0)

result = DualSystemRunner(
    benchmark=adapter,
    receipt_observer=adapter.receipt_observer,
    lower_policy=lower,
    upper_policy=upper,
    config=cfg,
    episode_id="general_pickup--run1",
    instruction=instruction,
    output_dir="./outputs/dual_run1",
).run()
```

**Why `SubstepConfig` avoids `step_lim` blow-up while preserving placement precision:**
- Inside RoboDojo's native `EvalEnv.process_control_info()`, **every single `take_action()` call already expands into `collect_interval` (default `10`) physics frames** (first 80% linear joint interpolation + last 20% target hold) while incrementing `take_action_cnt` by 1 against `step_lim`.
- Interpolating at `2–5 mm / take_action` double-interpolates the motion and exhausts `step_lim` within ~10–15 macro actions.
- `SubstepConfig` uses `20 mm / 12°` per `take_action` (`~2.5 mm/physics-frame`) in free space, automatically tightens to `10 mm / 8°` (`~1.25 mm/physics-frame`) for short (`<= 30 mm`) or low-altitude (`z < 0.86 m`) placement/descent moves, caps sub-steps at `max_substeps_per_move=8`, **defers gripper open/close until arrival at the final target knot** (preventing mid-air drops or premature air-grasps on combined move+gripper commands), and chains IK joint seeds across consecutive sub-steps.

### 3. Running Tests

```bash
ruff check .
pytest -q tests/test_robodojo_dual.py tests/test_robodojo_adapter.py
```
