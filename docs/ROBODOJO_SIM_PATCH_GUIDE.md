# RoboDojo + Sim_Patch + ETA0-System Integration & Evaluation Guide

This guide documents the reproducible environment integration bundle used for the 42-task RoboDojo ARX-800 evaluation (`full42-1217`) on Inspire 8× L40S nodes, including pinned upstream commits, verified physics fixes, harness variants, multi-GPU launch instructions, and known simulator/execution failure modes.

---

## 1. Pinned Upstream Repositories & Commits

All pinned revisions are recorded in [`deploy/robodojo/sim_patch_bundle/UPSTREAM_PINS.json`](../deploy/robodojo/sim_patch_bundle/UPSTREAM_PINS.json):

| Component | Repository | Pinned Commit | Role |
|---|---|---|---|
| **RoboDojo** | `RoboDojo-Benchmark/RoboDojo` | `d419d611ff7c5541be986c43e63420fa70e792c8` | Official benchmark with upstream PhysX articulation joint-drive fix (`4303354de17ac4cd63d2ba618a04aaa1dc135e66`) |
| **Sim_Patch** | `YangW796/Sim_Patch` (`robodojo_patch/`) | `cb96c8820a061cd838ee9631936bb4226f12435c` | Headless IsaacSim + Warp 1.17.0 CUDA RGB-D renderer, `bind_container_colliders()`, cloth & liquid dynamic rendering (24/24 files verified identical) |
| **RoboDojo HF Assets** | `RoboDojo-Benchmark/RoboDojo` (HF) | `7289160159f99f9a65d3dc56921b053e14676326` | Verified SpringButton metadata/USDZ & layout manifests |
| **ETA0-System** | `OpenETA7/ETA0-system` | `feat/robodojo-sim-patch-bundle` | Dual-system harness (`v17` geometric-assist baseline, `v31` button press tool, opt-in `v36` joint continuity guard), 8-GPU dispatcher, and audit scripts |

---

## 2. Environment Setup

### 2.1 Check Out Pinned Upstreams

```bash
# 1. RoboDojo (pinned at d419d61 with SpringButton joint-drive fix)
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_ROOT"
git -C "$ROBODOJO_ROOT" checkout d419d611ff7c5541be986c43e63420fa70e792c8

# 2. Sim_Patch (pinned at cb96c88)
git clone https://github.com/YangW796/Sim_Patch.git "$SIM_PATCH_REPO"
git -C "$SIM_PATCH_REPO" checkout cb96c8820a061cd838ee9631936bb4226f12435c
export ROBODOJO_SIM_PATCH_DIR="$SIM_PATCH_REPO/robodojo_patch"
```

### 2.2 Runtime Environments

- **Physics / IsaacSim environment (`DOJO_PYTHON`)**: Python 3.11.14, Isaac Sim 5.1, Isaac Lab 0.54.3. Runs PhysX headless with Vulkan/RTX disabled (`--/app/renderer/enabled=false --/app/vulkan=false`).
- **Warp CUDA renderer environment (`DOJO_WARP_PYTHON`)**: Separate Python 3.12.16 venv under `$ROBODOJO_SIM_PATCH_DIR/.venv` with `warp-lang==1.17.0` rendering `cam_head`, `cam_left_wrist`, and `cam_right_wrist` RGB-D frames in a dedicated subprocess per GPU.
- **Fast warmup**: Keeps the full 200-step PhysX settle loop while skipping ~40 unnecessary intermediate renders.

---

## 3. Verified Physics Fixes

### 3.1 Spring Button Rebound (`press_by_number`) — Verified Resolved

Replaying the exact same 4 recorded joint trajectories **without calling any VLM** (`day17/PHYSICS.md`):

| Environment | Natural Rebound Ratio | Native Success (threshold ≥ 0.95) |
|---|---:|---:|
| Legacy `7c8ee5a` + old assets | `79.108%` | `0 / 4` |
| Updated `d419d61` + old assets | `100.0%` | `4 / 4` |
| Updated `d419d61` + HF `7289160` assets | `100.0%` | `4 / 4` |

The fix writes joint drive targets back into PhysX (`4303354de17ac4cd63d2ba618a04aaa1dc135e66`) without altering RoboDojo's official `0.95` release threshold. Note that upgrading the full RoboDojo tree prevents strict single-commit isolation.

### 3.2 Liquid Bottle Collider Binding (`bind_container_colliders()`) — Deployed

Automatically applied by `Sim_Patch/robodojo_patch/dojo_runtime/containers.py` for `wine_bottle` and `wuliangye` assets, removing nested rigid-body conflicts so bottle collision shapes attach to a single task-managed rigid body.

### 3.3 Joint Discontinuity Guard (`v36`, Opt-In)

On `pack_objects_into_box`, an 82.9 mm requested TCP shift previously produced a `7.206 rad` adjacent joint jump and a `499.1 mm` actual TCP displacement. Enabling `--guard_ik_continuity` (`SubstepConfig(guard_ik_continuity=True)`) rejects any macro whose adjacent IK joint delta exceeds `1.5 rad` (`ik_discontinuous_solution`) before any substep is issued:

- Across 4 re-tested failure layouts (`pack_objects_into_box_s2/s3`, `put_bottles_into_dustbin_s1`, `stack_bowls_s4`), `v36` reduced adjacent `>1.5 rad` jumps to **0** and cut max endpoint deviation from `267.9–580.6 mm` (`v34`) down to `21.0–56.6 mm`.
- Because `v36` has not yet shown a statistically significant overall win-rate gain, it defaults to `False` (matching the verified `v17` + `v31` 42-task baseline) and can be opted in via `GUARD_IK_CONTINUITY=1`.

---

## 4. Launching 8-GPU Parallel Evaluation

1. **Start lower-level vLLM TP4 Serving** (decoupled from the 8-GPU simulation node, e.g. `vllm-openai:v0.34.0-cu130`, BF16, TP4 + DFlash2 draft len 7).
2. **Start upper-level VLM bridge** (`gpt-6.3-astra` via SSH reverse tunnel to `http://127.0.0.1:18830/v1`, verifying `/health` returns HTTP 200).
3. **Run the 8-GPU work-stealing dispatcher**:

```bash
export ROBODOJO_ROOT=/path/to/RoboDojo-d419d61
export ROBODOJO_SIM_PATCH_DIR=/path/to/Sim_Patch/robodojo_patch
export DOJO_PYTHON=/path/to/robodojo-py311/bin/python
export ETA0_LOWER_URL=https://<your-vllm-endpoint>/v1
export ETA0_LOWER_MODEL=eta0-27b
export INF_API_KEY=<injected-via-secret-wrapper>

# Optional: enable v36 joint continuity guard
# export GUARD_IK_CONTINUITY=1

bash deploy/robodojo/sim_patch_bundle/run_8gpu.sh
```

Each GPU (`0..7`) receives an isolated `HOME`, `XDG_CACHE_HOME`, `WARP_CACHE_PATH`, and localized `camera-stand.usd`. Use `monitor.py --watch` and `final_audit.py` to generate dual-view MP4s and SHA-256 replay audits.

---

## 5. Model-Free Replay & Offline Continuity Audit

Use [`replay_physics_audit.py`](../deploy/robodojo/sim_patch_bundle/replay_physics_audit.py) to inspect saved episodes for joint jumps or compare Official vs `Sim_Patch` model-free replay summaries:

```bash
# Audit joint continuity (> 1.5 rad jumps) and layout SHA-256 on a recorded episode
python3 deploy/robodojo/sim_patch_bundle/replay_physics_audit.py audit-episode /path/to/ep_stack_blocks_s0

# Compare Official vs Sim_Patch model-free replay summaries
python3 deploy/robodojo/sim_patch_bundle/replay_physics_audit.py compare official_summary.json simpatch_summary.json
```

---

## 6. Known Open Simulation & Execution Failure Modes (from 42-Task Audit)

In the verified 42-task run (`3/42 = 7.14%` native wins: `general_pickup`, `stack_blocks`, `press_by_number`), remaining failures cannot all be attributed to policy capability:

1. **Unstable official layouts (`env_init_unstable`)**: `fill_egg_holder` failed `check_layout_stability()` twice on seed 0 before turn 0.
2. **Auxiliary arm instability (`sim_aux_arm_unstable`)**: `imitate_sorting_sequence` (13/1600 steps) and `play_tic_tac_toe` (190/1100 steps) terminated early; `yicloud_simpatch_worker.py` now persists `env.unstable_envs` in `SUMMARY.json`.
3. **High-frequency zero-substep IK failures**: `747 / 5,414` action attempts executed 0 substeps (`737` IK no-solution, `10` contact penetration limit; e.g. `149 / 200` on `make_toast`).
4. **Official `step_lim` exhaustion**: `22 / 42` tasks hit RoboDojo's internal `step_lim` vs `13 / 42` hitting the 200-action budget.
