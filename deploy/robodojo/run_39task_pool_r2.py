#!/usr/bin/env python3
"""Round 2 Full 39-Task RoboDojo Benchmark (Harness v2 commit 4072a28: auto_clamp_move_to + relative anchor delta + plain-tag rescue + pure event-driven arm3, max_actions=55, max_lower_calls=100).
Dynamic 6-GPU pool (GPU 0, 1, 2, 4, 5, 6), N=2 per GPU = 12 concurrent rooms; fill_egg_holder auto-routed to GPU PhysX.
"""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/tmp/robodojo_dual_multiroom_20261207")
PY = "/home/huaizezheng/robodojo-cluster-20261102/envs/native-py311/bin/python"
CAMPAIGN_DIR = ROOT / "bench39_r2_harnessv2_78ep"
CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)

GPUS = [0, 1, 2, 4, 5, 6]
TASKS = [
  "align_blocks",
  "arrange_largest_number",
  "build_tower",
  "classify_objects",
  "classify_objects_by_language",
  "cover_blocks",
  "deposit_coin",
  "fasten_screws",
  "fill_egg_holder",
  "fill_pen_holder",
  "general_pickup",
  "hang_mugs",
  "imitate_sorting_sequence",
  "insert_key",
  "insert_tubes",
  "make_kong",
  "make_toast",
  "match_and_pick_from_conveyor",
  "organize_table",
  "pack_objects_into_box",
  "pick_from_conveyor_by_image",
  "play_Xylophone",
  "play_stacking_toy",
  "play_tic_tac_toe",
  "plug_in_charger",
  "pour_balls_into_vase",
  "press_by_number",
  "push_T",
  "put_bottles_into_dustbin",
  "solve_equation",
  "sort_nesting_dolls_by_size",
  "stack_blocks",
  "stack_blocks_by_language",
  "stack_bowls",
  "store_laptop_and_headphones",
  "store_tools_in_toolbox",
  "swap_T",
  "swap_blocks",
  "sweep_blocks"
]
GPU_PHYSX_TASKS = {"fill_egg_holder"}

env_base = os.environ.copy()
for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    env_base.pop(pk, None)
env_base.update({
    "NO_PROXY": "127.0.0.1,localhost,::1",
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "XDG_CACHE_HOME": "/home/huaizezheng/robodojo-cluster-20261102/cache",
    "XDG_DATA_HOME": "/home/huaizezheng/robodojo-cluster-20261102/data",
    "CUDA_CACHE_PATH": "/home/huaizezheng/robodojo-cluster-20261102/cache/cuda",
    "TORCH_EXTENSIONS_DIR": "/home/huaizezheng/robodojo-cluster-20261102/cache/torch_extensions",
    "PYTHONPATH": "/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo:/home/huaizezheng/robodojo-cluster-20261102/src/Harness:" + str(ROOT) + ":" + str(ROOT / "eta0_system"),
    "PYTHONUNBUFFERED": "1",
    "ROBODOJO_ROOT": "/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo",
    "ROBODOJO_ASSET_ROOT": "/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo/Assets",
    "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
    "ENABLE_CAMERAS": "1",
    "PYTHONNOUSERSITE": "1",
    "OPENBLAS_NUM_THREADS": "4",
    "OMP_NUM_THREADS": "4",
    "PXR_WORK_THREAD_LIMIT": "8",
    "CUDA_HOME": "/home/huaizezheng/robodojo-cluster-20261102/envs/native-py311",
    "LD_LIBRARY_PATH": "/home/huaizezheng/robodojo-cluster-20261102/envs/native-py311/lib",
})

meta = {
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "state": "running",
    "round": "round2_harness_v2",
    "commit": "4072a28",
    "arm": "arm3_event_dual_reset",
    "reps": 2,
    "gpus": GPUS,
    "total_tasks": len(TASKS),
    "completed_tasks": 0,
    "failed_tasks": 0,
    "tasks": {t: {"status": "pending", "attempts": 0, "physx": "gpu" if t in GPU_PHYSX_TASKS else "cpu"} for t in TASKS},
}

def save_meta():
    meta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (CAMPAIGN_DIR / "bench39_r2_status.json").write_text(json.dumps(meta, indent=2))

queue = list(TASKS)
active = {}
save_meta()

def launch_on_gpu(gpu_id, task_name):
    physx = "gpu" if task_name in GPU_PHYSX_TASKS else "cpu"
    env = env_base.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    out_dir = CAMPAIGN_DIR / f"task_{task_name}"
    log_path = CAMPAIGN_DIR / f"task_{task_name}.log"
    cmd = [
        PY,
        str(ROOT / "multiroom_dual_worker_39.py"),
        "--task_name", task_name,
        "--arms", "arm3_event_dual_reset",
        "--reps", "2",
        "--physx_mode", physx,
        "--out_dir", str(out_dir),
        "--eta0_dir", str(ROOT / "eta0_system"),
        "--kit_file", str(ROOT / "isaaclab.timeshare.kit"),
        "--max_wall_seconds", "2400",
    ]
    lf = log_path.open("a")
    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    meta["tasks"][task_name]["attempts"] += 1
    meta["tasks"][task_name]["status"] = "running"
    meta["tasks"][task_name]["gpu"] = gpu_id
    meta["tasks"][task_name]["pid"] = p.pid
    meta["tasks"][task_name]["out_dir"] = str(out_dir)
    active[gpu_id] = {"task": task_name, "proc": p, "out_dir": out_dir, "lf": lf, "start_t": time.monotonic(), "summary_seen_t": None}
    save_meta()
    print(f"[R2-POOL] GPU {gpu_id} -> {task_name} ({physx}, attempt={meta['tasks'][task_name]['attempts']}, pid={p.pid})", flush=True)

for gpu_id in GPUS:
    if not queue:
        break
    t = queue.pop(0)
    launch_on_gpu(gpu_id, t)
    if queue:
        time.sleep(18)

while active or queue:
    for gpu_id in list(active.keys()):
        slot = active[gpu_id]
        p = slot["proc"]
        task_name = slot["task"]
        rc = p.poll()
        elapsed = time.monotonic() - slot["start_t"]
        sp = slot["out_dir"] / "SUMMARY.json"
        if rc is None and sp.exists():
            if slot["summary_seen_t"] is None:
                slot["summary_seen_t"] = time.monotonic()
            elif time.monotonic() - slot["summary_seen_t"] > 45:
                print(f"[R2-POOL] REAP hung close() GPU {gpu_id} {task_name}", flush=True)
                try:
                    p.kill()
                    p.wait(timeout=10)
                except Exception:
                    pass
                rc = 0
        if rc is None and elapsed > 3000:
            print(f"[R2-POOL] HARD TIMEOUT GPU {gpu_id} {task_name} after {elapsed:.0f}s", flush=True)
            try:
                p.kill()
                p.wait(timeout=10)
            except Exception:
                pass
            rc = -9
        if rc is not None:
            try:
                slot["lf"].close()
            except Exception:
                pass
            del active[gpu_id]
            ok_summary = False
            if sp.exists():
                try:
                    sd = json.loads(sp.read_text())
                    if sd.get("status") == "completed" and len(sd.get("rooms", {})) >= 2:
                        ok_summary = True
                        meta["tasks"][task_name]["summary_status"] = sd.get("status")
                        meta["tasks"][task_name]["wall_s"] = sd.get("wall_total_s")
                        rooms = sd.get("rooms", {})
                        meta["tasks"][task_name]["scores"] = [r.get("native_score", 0.0) for r in rooms.values()]
                        meta["tasks"][task_name]["wins"] = sum(1 for r in rooms.values() if r.get("native_success"))
                except Exception:
                    pass
            meta["tasks"][task_name]["rc"] = rc
            if ok_summary:
                meta["tasks"][task_name]["status"] = "done"
                meta["completed_tasks"] += 1
                print(f"[R2-POOL] DONE {task_name} (GPU {gpu_id}, wall={elapsed:.0f}s, scores={meta['tasks'][task_name].get('scores')})", flush=True)
            elif meta["tasks"][task_name]["attempts"] < 2:
                meta["tasks"][task_name]["status"] = "retry_queued"
                queue.append(task_name)
                print(f"[R2-POOL] RETRY QUEUED {task_name} (rc={rc})", flush=True)
            else:
                meta["tasks"][task_name]["status"] = "failed"
                meta["failed_tasks"] += 1
                print(f"[R2-POOL] FAILED {task_name} (rc={rc})", flush=True)
            save_meta()
            if queue:
                time.sleep(5)
                next_task = queue.pop(0)
                launch_on_gpu(gpu_id, next_task)
    time.sleep(10)

meta["state"] = "completed"
meta["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
save_meta()
print(f"[BENCH39-R2] ALL 39 TASKS FINISHED! completed={meta['completed_tasks']}, failed={meta['failed_tasks']}", flush=True)
