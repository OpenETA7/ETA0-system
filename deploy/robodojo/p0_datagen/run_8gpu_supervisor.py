#!/usr/bin/env python3
"""8-GPU Resumable Chunked Supervisor for P0 Multi-Asset Data Factory (2,400 trajectories).

Runs each GPU worker in clean 35-attempt IsaacSim sessions so retired USD prims never
accumulate and slow down env.reset(). Automatically resumes via existing trajectory.json
until all 8 shards reach their exact target counts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path("/mnt/lustrefs/huaizezheng/robodojo_p0_dataset_v1_20261209")
PY = "/home/huaizezheng/robodojo-cluster-20261102/envs/native-py311/bin/python"
SCRIPT = ROOT / "collect_p0_diverse_v2.py"
SHARDS_DIR = ROOT / "shards"
LOGS_DIR = ROOT / "logs"
SHARDS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

SHARDS = [
    ("gpu0_fm1", 0, "fm1_fine_place", 270, 610000, 900),
    ("gpu1_fm1", 1, "fm1_fine_place", 270, 611000, 900),
    ("gpu2_fm1", 2, "fm1_fine_place", 270, 612000, 900),
    ("gpu3_fm1", 3, "fm1_fine_place", 270, 613000, 900),
    ("gpu4_fm3", 4, "fm3_regrasp",    320, 630000, 900),
    ("gpu5_fm3", 5, "fm3_regrasp",    320, 631000, 900),
    ("gpu6_fm2", 6, "fm2_ik_escape",  340, 620000, 900),
    ("gpu7_fm2", 7, "fm2_ik_escape",  340, 621000, 900),
]

ENV_BASE = os.environ.copy()
for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    ENV_BASE.pop(pk, None)
ENV_BASE.update({
    "NO_PROXY": "127.0.0.1,localhost,::1",
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "PYTHONUNBUFFERED": "1",
    "XDG_CACHE_HOME": "/home/huaizezheng/robodojo-cluster-20261102/cache",
    "XDG_DATA_HOME": "/home/huaizezheng/robodojo-cluster-20261102/data",
    "CUDA_CACHE_PATH": "/home/huaizezheng/robodojo-cluster-20261102/cache/cuda",
    "TORCH_EXTENSIONS_DIR": "/home/huaizezheng/robodojo-cluster-20261102/cache/torch_extensions",
    "PYTHONPATH": "/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo:/home/huaizezheng/robodojo-cluster-20261102/src/Harness:/tmp/robodojo_dual_multiroom_20261207:/tmp/robodojo_dual_multiroom_20261207/eta0_system",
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

def count_collected(shard_name: str) -> int:
    sd = SHARDS_DIR / shard_name
    if not sd.exists():
        return 0
    return sum(1 for _ in sd.glob("*/trajectory.json"))

def next_seed_offset(shard_name: str, seed_start: int) -> int:
    mp = SHARDS_DIR / shard_name / "manifest.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text())
            return int(m.get("next_attempt_idx", m.get("attempts", 0)))
        except Exception:
            pass
    return 0

procs: dict[str, tuple[subprocess.Popen, Any]] = {}
sessions: dict[str, int] = {s[0]: 0 for s in SHARDS}
status_path = ROOT / "supervisor_status.json"
t0 = time.monotonic()

while True:
    all_done = True
    summary = {}
    for name, gpu, skill, target_n, seed_start, max_att in SHARDS:
        col = count_collected(name)
        if col >= target_n:
            if name in procs:
                p, lf = procs.pop(name)
                if p.poll() is None:
                    p.terminate()
                lf.close()
            summary[name] = {"gpu": gpu, "skill": skill, "collected": col, "target": target_n, "state": "done", "sessions": sessions[name]}
            continue

        all_done = False
        # Check if currently running
        running = False
        if name in procs:
            p, lf = procs[name]
            if p.poll() is None:
                running = True
            else:
                lf.close()
                procs.pop(name)

        if not running:
            att_off = next_seed_offset(name, seed_start)
            if att_off >= max_att:
                summary[name] = {"gpu": gpu, "skill": skill, "collected": col, "target": target_n, "state": "exhausted", "sessions": sessions[name]}
                continue
            sessions[name] += 1
            out_dir = SHARDS_DIR / name
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = LOGS_DIR / f"{name}.log"
            lf = open(log_path, "ab")
            lf.write(f"\n=== [SUPERVISOR] Starting session #{sessions[name]} for {name} (collected={col}/{target_n}, start_attempt={att_off}) ===\n".encode())
            lf.flush()
            ev = ENV_BASE.copy()
            ev["CUDA_VISIBLE_DEVICES"] = str(gpu)
            p = subprocess.Popen(
                [
                    PY, "-u", str(SCRIPT),
                    "--skill", skill,
                    "--out_dir", str(out_dir),
                    "--target_count", str(target_n),
                    "--max_attempts", str(max_att),
                    "--seed_start", str(seed_start),
                    "--start_attempt", str(att_off),
                    "--session_attempts", "18",
                ],
                env=ev, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
            )
            procs[name] = (p, lf)
            print(f"[SUPERVISOR] Launched {name} GPU={gpu} session={sessions[name]} pid={p.pid} (col={col}/{target_n}, att_off={att_off})", flush=True)

        summary[name] = {"gpu": gpu, "skill": skill, "collected": col, "target": target_n, "state": "running", "sessions": sessions[name]}

    total_col = sum(v["collected"] for v in summary.values())
    total_tgt = sum(v["target"] for v in summary.values())
    status_path.write_text(json.dumps({
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 1),
        "total_collected": total_col,
        "total_target": total_tgt,
        "all_done": all_done,
        "shards": summary,
    }, indent=2))
    if all_done:
        print(f"[SUPERVISOR] ALL 8 SHARDS COMPLETE! total={total_col}/{total_tgt}", flush=True)
        break
    time.sleep(5.0)
