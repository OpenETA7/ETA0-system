#!/usr/bin/env python3
"""Inspire L40S work-stealing dispatcher, adapted from YiCloud bench39."""
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

def summarize_results(out_root: Path, total_items: int, started_at: str) -> dict:
    eps = []
    for p in sorted(out_root.glob("ep_*/SUMMARY.json")):
        try:
            d = json.loads(p.read_text())
            eps.append(d)
        except Exception:
            pass
    ok_eps = [e for e in eps if e.get("status") == "ok"]
    err_eps = [e for e in eps if e.get("status") != "ok"]
    non_gp = [e for e in ok_eps if e.get("task_name") != "general_pickup"]
    gp = [e for e in ok_eps if e.get("task_name") == "general_pickup"]

    def _agg(rows):
        n = len(rows)
        wins = sum(1 for r in rows if r.get("native_success"))
        partial = sum(1 for r in rows if (not r.get("native_success")) and float(r.get("native_score", 0.0) or 0.0) > 0.0)
        mean_sc = round(sum(float(r.get("native_score", 0.0) or 0.0) for r in rows) / n, 2) if n else 0.0
        lower_calls = sum(int((r.get("budget") or {}).get("lower_calls", 0) or 0) for r in rows)
        rejs = sum(int((r.get("budget") or {}).get("rejections", 0) or 0) for r in rows)
        rej_rate = round(100.0 * rejs / lower_calls, 2) if lower_calls else 0.0
        return {
            "count": n,
            "native_wins": wins,
            "win_rate_pct": round(100.0 * wins / n, 2) if n else 0.0,
            "partial_gt0": partial,
            "mean_score": mean_sc,
            "lower_calls": lower_calls,
            "rejections": rejs,
            "rejection_rate_pct": rej_rate,
        }

    compact = [
        {
            "task": e.get("task_name"),
            "seed": e.get("seed_index"),
            "status": e.get("status"),
            "success": bool(e.get("native_success", False)),
            "score": float(e.get("native_score", 0.0) or 0.0),
            "reason": e.get("reason") or e.get("error_type"),
            "macros": int((e.get("budget") or {}).get("physical_macros", 0) or 0),
            "lower_calls": int((e.get("budget") or {}).get("lower_calls", 0) or 0),
            "rejs": int((e.get("budget") or {}).get("rejections", 0) or 0),
            "upper_calls": int((e.get("budget") or {}).get("upper_calls", 0) or 0),
            "dt_s": e.get("elapsed_total_s"),
        }
        for e in eps
    ]
    return {
        "started_at": started_at,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_planned": total_items,
        "completed_total": len(eps),
        "ok_count": len(ok_eps),
        "error_count": len(err_eps),
        "all_ok": _agg(ok_eps),
        "non_general_pickup": _agg(non_gp),
        "general_pickup": _agg(gp),
        "episodes": compact,
    }


def main():
    repo_root = str(Path(__file__).resolve().parents[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--base_dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--eta0_dir", default=repo_root)
    ap.add_argument("--button_eta0_dir", default="")
    ap.add_argument("--robodojo_root", default=os.environ.get("ROBODOJO_ROOT", ""))
    ap.add_argument("--sim_patch_dir", default=os.environ.get("ROBODOJO_SIM_PATCH_DIR", ""))
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of RoboDojo tasks")
    ap.add_argument("--lower_url", default=os.environ.get("ETA0_LOWER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--lower_model", default=os.environ.get("ETA0_LOWER_MODEL", "eta0-27b"))
    ap.add_argument("--upper_url", default=os.environ.get("ETA0_UPPER_URL", "http://127.0.0.1:18830/v1"))
    ap.add_argument("--upper_model", default=os.environ.get("ETA0_UPPER_MODEL", "gpt-6.3-astra"))
    ap.add_argument("--max_actions", type=int, default=200)
    ap.add_argument("--max_lower_calls", type=int, default=300)
    ap.add_argument("--max_upper_calls", type=int, default=16)
    ap.add_argument("--max_wall_seconds", type=float, default=5400.0)
    ap.add_argument("--hard_timeout_seconds", type=float, default=5700.0)
    ap.add_argument("--task-count", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--boot_only", action="store_true")
    ap.add_argument(
        "--guard_ik_continuity",
        action="store_true",
        help="Enable v36 joint continuity guard (rejects adjacent IK jumps > 1.5 rad).",
    )
    args = ap.parse_args()
    if not args.robodojo_root or not args.sim_patch_dir:
        ap.error("--robodojo_root and --sim_patch_dir (or ROBODOJO_ROOT / ROBODOJO_SIM_PATCH_DIR) are required")
    if not args.boot_only and not (os.environ.get("INF_API_KEY") or os.environ.get("OPENAI_API_KEY") or args.lower_url.startswith("http://127.0.0.1")):
        ap.error("missing INF_API_KEY / OPENAI_API_KEY for remote lower endpoint")
    if not args.single and not args.boot_only:
        import urllib.request
        with urllib.request.urlopen(args.upper_url.removesuffix("/v1") + "/health", timeout=10) as ready:
            if ready.status != 200:
                ap.error("upper policy bridge not ready")

    out_root = Path(args.out_root)
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_dir)
    robodojo_root = Path(args.robodojo_root)
    sim_patch_dir = Path(args.sim_patch_dir)
    eta0_dir = Path(args.eta0_dir)
    button_eta0_dir = Path(args.button_eta0_dir) if args.button_eta0_dir else eta0_dir
    warp_py = os.environ.get("DOJO_WARP_PYTHON") or str(sim_patch_dir / ".venv/bin/python")
    dojo_py = os.environ["DOJO_PYTHON"]
    worker_py = str(base_dir / "yicloud_simpatch_worker.py")
    stand_src = str(robodojo_root / "Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd")

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    all_tasks = [
        "fold_clothes", "pour_by_language", "pour_liquid_into_cup", "press_by_number",
        "stack_bowls", "pack_objects_into_box", "put_bottles_into_dustbin", "general_pickup",
        "align_blocks", "arrange_largest_number", "build_tower", "classify_objects",
        "classify_objects_by_language", "cover_blocks", "deposit_coin", "fasten_screws",
        "fill_egg_holder", "fill_pen_holder", "hang_mugs", "imitate_sorting_sequence",
        "insert_key", "insert_tubes", "make_kong", "make_toast",
        "match_and_pick_from_conveyor", "organize_table", "pick_from_conveyor_by_image",
        "play_Xylophone", "play_stacking_toy", "play_tic_tac_toe", "plug_in_charger",
        "pour_balls_into_vase", "push_T", "solve_equation", "sort_nesting_dolls_by_size",
        "stack_blocks", "stack_blocks_by_language", "store_laptop_and_headphones",
        "store_tools_in_toolbox", "swap_T", "swap_blocks", "sweep_blocks",
    ]
    selected_tasks = (
        [t.strip() for t in args.tasks.split(",") if t.strip()]
        if args.tasks.strip()
        else all_tasks[: args.task_count]
    )
    plan = [(t, s) for t in selected_tasks for s in seeds]
    if args.limit > 0:
        plan = plan[: args.limit]
    if os.getenv("RECORD_ROLLOUT"):
        (out_root / "PLAN.json").write_text(
            json.dumps(dict(pairs=plan, args=vars(args), extended=None, condition=out_root.name), indent=2)
        )
    queue = []
    for task, seed in plan:
        ep_dir = out_root / f"ep_{task}_s{seed}"
        sp = ep_dir / "SUMMARY.json"
        if sp.is_file():
            try:
                if json.loads(sp.read_text()).get("status") == "ok":
                    continue
            except Exception:
                pass
        queue.append((task, seed))

    print(
        f"[DISPATCH] total_plan={len(plan)} remaining={len(queue)} gpus={gpus} seeds={seeds}",
        flush=True,
    )

    # Pre-localize camera_stand.usd once per GPU slot to avoid redundant work
    slot_dirs = {}
    for g in gpus:
        sd = out_root / f"_slot_gpu{g}"
        (sd / "home").mkdir(parents=True, exist_ok=True)
        (sd / "config").mkdir(parents=True, exist_ok=True)
        (sd / "cache/warp").mkdir(parents=True, exist_ok=True)
        stand_dst = sd / "camera-stand.usd"
        if not stand_dst.is_file():
            subprocess.run(
                [warp_py, "-I", str(sim_patch_dir / "localize_stand.py"), stand_src, str(stand_dst)],
                check=True,
            )
        slot_dirs[g] = sd

    active = {}

    def write_progress():
        prog = summarize_results(out_root, len(plan), started_at)
        prog["active"] = {
            g: {
                "pid": info["proc"].pid,
                "task": info["task"],
                "seed": info["seed"],
                "elapsed_s": round(time.monotonic() - info["t0"], 1),
            }
            for g, info in active.items()
        }
        prog["remaining_in_queue"] = len(queue)
        tmp = out_root / "PROGRESS.json.tmp"
        tmp.write_text(json.dumps(prog, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(out_root / "PROGRESS.json")
        return prog

    def launch(gpu: str, task: str, seed: int):
        ep_dir = out_root / f"ep_{task}_s{seed}"
        ep_dir.mkdir(parents=True, exist_ok=False)
        log_path = logs_dir / f"worker_{task}_s{seed}.log"
        sd = slot_dirs[gpu]
        env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            env.pop(k, None)
        env.update({
            "CUDA_VISIBLE_DEVICES": gpu,
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "ACCEPT_EULA": "YES",
            "CUROBO_KERNEL_BACKEND": "cuda_core",
            "WARP_CACHE_PATH": str(sd / "cache/warp"),
            "DOJO_WARP_PYTHON": warp_py,
            "DOJO_WARP_LD": os.environ.get("LD_LIBRARY_PATH", ""),
            "DOJO_LOCAL_STAND": str(sd / "camera-stand.usd"),
            "DOJO_RENDERER": "custom_warp",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PXR_WORK_THREAD_LIMIT": "3",
            "MKL_NUM_THREADS": "1",
            "HOME": str(sd / "home"),
            "XDG_CONFIG_HOME": str(sd / "config"),
            "XDG_CACHE_HOME": str(sd / "cache"),
            "VK_DRIVER_FILES": "/dev/null",
            "VK_ICD_FILENAMES": "/dev/null",
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": "127.0.0.1,localhost,::1",
        })
        cmd = [
            dojo_py, "-u", worker_py,
            "--task_name", task,
            "--seed_index", str(seed),
            "--out_dir", str(ep_dir),
            "--eta0_dir", str(button_eta0_dir if task == "press_by_number" else eta0_dir),
            "--robodojo_root", str(robodojo_root),
            "--sim_patch_dir", str(sim_patch_dir),
            "--lower_url", args.lower_url,
            "--lower_model", args.lower_model,
            "--upper_url", args.upper_url,
            "--upper_model", args.upper_model,
            "--arm", "arm0_h81_single" if args.single else "arm3_event_dual_reset",
            "--lower_protocol", "json",
            "--include_log_depth",
            "--lower_temperature", "0.6",
            "--lower_reasoning_effort", "low",
            "--max_actions", str(args.max_actions),
            "--max_lower_calls", str(args.max_lower_calls),
            "--max_upper_calls", str(args.max_upper_calls),
            "--max_wall_seconds", str(args.max_wall_seconds),
        ]
        if args.boot_only:
            cmd.append("--boot_only")
        if args.guard_ik_continuity:
            cmd.append("--guard_ik_continuity")
        lf = log_path.open("w")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        active[gpu] = {
            "task": task,
            "seed": seed,
            "proc": proc,
            "lf": lf,
            "ep_dir": ep_dir,
            "t0": time.monotonic(),
        }
        print(f"[DISPATCH] START gpu={gpu} task={task} s{seed} pid={proc.pid} queue_left={len(queue)}", flush=True)

    def bridge_ready():
        if not os.getenv("RECORD_ROLLOUT"):
            return True
        if (out_root / "PAUSE").exists():
            return False
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    args.upper_url.removesuffix("/v1")+"/health",timeout=4) as r:
                return args.upper_model in r.read().decode()
        except OSError:
            return False

    # Stagger launches so Isaac Kit / Warp CPU boot doesn't spike simultaneously
    for g in gpus:
        if not queue:
            break
        t, s = queue.pop(0)
        launch(g, t, s)
        if queue:
            time.sleep(1)
    write_progress()

    last_hb = time.monotonic()
    try:
        while active or queue:
            time.sleep(5)
            finished_gpus = []
            now = time.monotonic()
            for g, info in list(active.items()):
                rc = info["proc"].poll()
                dt = now - info["t0"]
                if rc is None and dt > args.hard_timeout_seconds:
                    print(f"[DISPATCH] TIMEOUT gpu={g} task={info['task']} s{info['seed']} dt={dt:.1f}s -> SIGKILL", flush=True)
                    try:
                        os.killpg(info["proc"].pid, signal.SIGKILL)
                    except Exception:
                        info["proc"].kill()
                    info["proc"].wait(timeout=10)
                    rc = -9
                    sp = info["ep_dir"] / "SUMMARY.json"
                    if not sp.is_file():
                        sp.write_text(json.dumps({
                            "task_name": info["task"],
                            "seed_index": info["seed"],
                            "status": "timeout",
                            "native_success": False,
                            "native_score": 0.0,
                            "reason": "hard_timeout",
                            "elapsed_total_s": round(dt, 2),
                            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        }, indent=2) + "\n")
                if rc is not None:
                    info["lf"].close()
                    sp = info["ep_dir"] / "SUMMARY.json"
                    res_str = "NO_SUMMARY"
                    if sp.is_file():
                        try:
                            sd = json.loads(sp.read_text())
                            res_str = f"status={sd.get('status')} win={sd.get('native_success')} score={sd.get('native_score')} reason={sd.get('reason') or sd.get('error_type')}"
                        except Exception:
                            res_str = "BAD_SUMMARY"
                    print(f"[DISPATCH] END   gpu={g} task={info['task']} s{info['seed']} rc={rc} dt={dt:.1f}s {res_str}", flush=True)
                    finished_gpus.append(g)

            if finished_gpus:
                for g in finished_gpus:
                    del active[g]
                prog = write_progress()
                ngp = prog["non_general_pickup"]
                print(
                    f"[PROGRESS] done={prog['completed_total']}/{prog['total_planned']} "
                    f"non_gp={ngp['native_wins']}/{ngp['count']} wins "
                    f"(partial={ngp['partial_gt0']}, mean={ngp['mean_score']}, rej={ngp['rejection_rate_pct']}%) "
                    f"gp={prog['general_pickup']['native_wins']}/{prog['general_pickup']['count']}",
                    flush=True,
                )
            elif now - last_hb > 25:
                write_progress()
                last_hb = now
            if queue and len(active) < len(gpus) and bridge_ready():
                for g in gpus:
                    if g not in active and queue:
                        t,s = queue.pop(0)
                        launch(g,t,s)
                write_progress()
    finally:
        for g, info in active.items():
            try:
                os.killpg(info["proc"].pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                info["lf"].close()
            except Exception:
                pass
        write_progress()

    prog = write_progress()
    print("[DISPATCH] ALL DONE:", json.dumps({
        "completed_total": prog["completed_total"],
        "all_ok": prog["all_ok"],
        "non_general_pickup": prog["non_general_pickup"],
        "general_pickup": prog["general_pickup"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
