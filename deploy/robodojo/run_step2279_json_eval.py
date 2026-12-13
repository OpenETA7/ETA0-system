#!/usr/bin/env python3
"""Step-2279 JSON Base Model RoboDojo Evaluation Runner (Dual-System arm3 + adapterv2 + JSON protocol + 5-img log-depth)."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/tmp/robodojo_dual_multiroom_20261207")
PY = "/home/huaizezheng/robodojo-cluster-20261102/envs/native-py311/bin/python"
GPUS = [0, 1, 2, 4, 5, 6]

CANARY6_TASKS = [
    "general_pickup",
    "cover_blocks",
    "deposit_coin",
    "align_blocks",
    "stack_blocks",
    "plug_in_charger",
]

FULL39_TASKS = [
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
    "sweep_blocks",
]
GPU_PHYSX_TASKS = {"fill_egg_holder"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["canary6", "full39"], default="canary6")
    ap.add_argument("--out_root", default="/mnt/lustrefs/huaizezheng/robodojo_step2279_json_eval_20261210")
    ap.add_argument("--lower_model", default="eta0-27b-step2279")
    ap.add_argument("--upper_model", default="qwen4-max")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--include_log_depth", action="store_true")
    ap.add_argument("--lower_temperature", type=float, default=0.6)
    ap.add_argument("--lower_reasoning_effort", default="low")
    ap.add_argument("--max_wall_seconds", type=float, default=2400.0)
    args = ap.parse_args()

    tasks = CANARY6_TASKS if args.mode == "canary6" else FULL39_TASKS
    campaign_dir = Path(args.out_root) / f"{args.mode}_{len(tasks) * args.reps}ep"
    campaign_dir.mkdir(parents=True, exist_ok=True)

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
        "mode": args.mode,
        "lower_model": args.lower_model,
        "lower_protocol": "json",
        "include_log_depth": bool(args.include_log_depth),
        "upper_model": args.upper_model,
        "arm": "arm3_event_dual_reset",
        "reps": args.reps,
        "gpus": GPUS,
        "total_tasks": len(tasks),
        "completed_tasks": 0,
        "failed_tasks": 0,
        "tasks": {t: {"status": "pending", "attempts": 0, "physx": "gpu" if t in GPU_PHYSX_TASKS else "cpu"} for t in tasks},
    }

    def save_meta():
        meta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (campaign_dir / "status.json").write_text(json.dumps(meta, indent=2))

    # Skip already completed tasks on resume
    queue = []
    for t in tasks:
        summary_p = campaign_dir / f"task_{t}" / "SUMMARY.json"
        if summary_p.is_file():
            try:
                sd = json.loads(summary_p.read_text())
                if sd.get("status") == "completed":
                    meta["tasks"][t]["status"] = "completed"
                    meta["completed_tasks"] += 1
                    continue
            except Exception:
                pass
        queue.append(t)

    active = {}
    save_meta()

    def launch_on_gpu(gpu_id, task_name):
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        out_dir = campaign_dir / f"task_{task_name}"
        log_path = campaign_dir / f"task_{task_name}.log"
        physx = "gpu" if task_name in GPU_PHYSX_TASKS else "cpu"
        cmd = [
            PY,
            str(ROOT / "multiroom_dual_worker_adapterv2_json.py"),
            "--task_name", task_name,
            "--arms", "arm3_event_dual_reset",
            "--reps", str(args.reps),
            "--physx_mode", physx,
            "--lower_model", args.lower_model,
            "--lower_protocol", "json",
            "--lower_temperature", str(args.lower_temperature),
            "--lower_reasoning_effort", args.lower_reasoning_effort,
            "--upper_model", args.upper_model,
            "--out_dir", str(out_dir),
            "--eta0_dir", str(ROOT / "eta0_system"),
            "--kit_file", str(ROOT / "isaaclab.timeshare.kit"),
            "--max_wall_seconds", str(args.max_wall_seconds),
        ]
        if args.include_log_depth:
            cmd.append("--include_log_depth")
        lf = log_path.open("a")
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        meta["tasks"][task_name]["attempts"] += 1
        meta["tasks"][task_name]["status"] = "running"
        meta["tasks"][task_name]["gpu"] = gpu_id
        meta["tasks"][task_name]["pid"] = p.pid
        meta["tasks"][task_name]["out_dir"] = str(out_dir)
        active[gpu_id] = {"task": task_name, "proc": p, "out_dir": out_dir, "lf": lf, "start_t": time.monotonic(), "summary_seen_t": None}
        save_meta()
        print(f"[STEP2279-JSON] GPU {gpu_id} -> {task_name} ({physx}, attempt={meta['tasks'][task_name]['attempts']}, pid={p.pid})", flush=True)

    for gpu_id in GPUS:
        if not queue:
            break
        launch_on_gpu(gpu_id, queue.pop(0))
        if queue:
            time.sleep(15)

    while active:
        time.sleep(5)
        done_gpus = []
        for gpu_id, info in list(active.items()):
            p = info["proc"]
            rc = p.poll()
            summary_p = info["out_dir"] / "SUMMARY.json"
            if rc is None and summary_p.is_file():
                try:
                    sd = json.loads(summary_p.read_text())
                    if sd.get("status") == "completed":
                        if info["summary_seen_t"] is None:
                            info["summary_seen_t"] = time.monotonic()
                        elif time.monotonic() - info["summary_seen_t"] > 20.0:
                            p.kill()
                            rc = 0
                except Exception:
                    pass
            if rc is None and (time.monotonic() - info["start_t"] > args.max_wall_seconds + 600.0):
                p.kill()
                rc = -9
            if rc is not None:
                info["lf"].close()
                t = info["task"]
                ok = False
                if summary_p.is_file():
                    try:
                        sd = json.loads(summary_p.read_text())
                        if sd.get("status") == "completed":
                            ok = True
                    except Exception:
                        pass
                if ok:
                    meta["tasks"][t]["status"] = "completed"
                    meta["completed_tasks"] += 1
                    print(f"[STEP2279-JSON] DONE GPU {gpu_id} <- {t} (elapsed={time.monotonic()-info['start_t']:.0f}s)", flush=True)
                elif meta["tasks"][t]["attempts"] < 2:
                    meta["tasks"][t]["status"] = "retrying"
                    queue.append(t)
                    print(f"[STEP2279-JSON] RETRY GPU {gpu_id} <- {t} (rc={rc})", flush=True)
                else:
                    meta["tasks"][t]["status"] = "failed"
                    meta["failed_tasks"] += 1
                    print(f"[STEP2279-JSON] FAILED GPU {gpu_id} <- {t} (rc={rc})", flush=True)
                done_gpus.append(gpu_id)
                save_meta()
        for gpu_id in done_gpus:
            active.pop(gpu_id, None)
            if queue:
                launch_on_gpu(gpu_id, queue.pop(0))
                time.sleep(10)

    meta["state"] = "completed"
    meta["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_meta()
    print(f"[STEP2279-JSON] CAMPAIGN FINISHED completed={meta['completed_tasks']}/{meta['total_tasks']} failed={meta['failed_tasks']}", flush=True)


if __name__ == "__main__":
    main()
