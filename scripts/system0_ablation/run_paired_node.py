"""Run strictly paired System 0 ablations (off vs cpu [vs curobo]) on a multi-GPU node."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _probe_curobo() -> bool:
    try:
        from eta0.system0 import is_curobo_available

        return bool(is_curobo_available())
    except Exception:
        return False


def _discover_clients(sessions_dir: Path) -> list[Path]:
    clients = sorted(sessions_dir.glob("gpu*/client.json"))
    if not clients:
        single = sessions_dir / "client.json"
        if single.is_file():
            clients = [single]
    if not clients:
        raise FileNotFoundError(f"no ready vLLM client.json found under {sessions_dir}")
    return clients


def _run_one(
    repo_root: Path,
    case: dict[str, Any],
    arm: str,
    seed: int,
    client_json: Path,
    config_path: Path,
    output_root: Path,
    *,
    table_z_mm: float,
    min_clearance_mm: float,
    allow_target_contact_mm: float,
    timeout_s: int,
) -> dict[str, Any]:
    run_name = f"{case['case_id']}__{arm}"
    ep_out = output_root / "episodes" / run_name
    log_path = output_root / "logs" / f"{run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ep_out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "eta0.run",
        "--mode",
        "research-v2",
        "--research-config",
        str(config_path),
        "--instruction-mode",
        "original",
        "--suite",
        case["suite"],
        "--task",
        str(case["task_id"]),
        "--initial-index",
        str(case["initial_index"]),
        "--seed",
        str(seed),
        "--executor-client",
        str(client_json),
        "--system0-mode",
        arm,
        "--system0-table-z-mm",
        str(table_z_mm),
        "--system0-min-clearance-mm",
        str(min_clearance_mm),
        "--system0-allow-target-contact-mm",
        str(allow_target_contact_mm),
        "--output",
        str(ep_out),
    ]
    t0 = time.monotonic()
    print(f"[START] {run_name} -> {client_json.parent.name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    wall_s = round(time.monotonic() - t0, 2)

    row: dict[str, Any] = {
        "run_name": run_name,
        "case_id": case["case_id"],
        "group": case["group"],
        "suite": case["suite"],
        "task_id": case["task_id"],
        "initial_index": case["initial_index"],
        "arm": arm,
        "seed": seed,
        "rc": rc,
        "wall_s": wall_s,
        "gpu_replica": client_json.parent.name,
    }
    res_file = ep_out / "rollout" / "RESULT.json"
    if rc == 0 and res_file.is_file():
        data = json.loads(res_file.read_text(encoding="utf-8"))
        ra = data.get("release_audit") or {}
        retract = ra.get("retract_diagnostic") or {}
        strict_pass = bool(ra.get("strict_release_pass", False))
        retract_pass = bool(
            strict_pass or (retract.get("executed") and retract.get("strict_release_pass"))
        )
        row.update(
            {
                "success": bool(data.get("success", False)),
                "reason": data.get("reason"),
                "strict_release_pass": strict_pass,
                "strict_plus_retract_pass": retract_pass,
                "release_failure_reasons": ra.get("failure_reasons") or [],
                "actions": data.get("actions", 0),
                "calls": data.get("calls", 0),
                "lower_chat_calls": data.get("lower_chat_calls", 0),
                "episode_wall_s": round(float(data.get("episode_wall_s", wall_s)), 2),
                "system0": data.get("system0"),
                "physical_collision_telemetry": data.get("physical_collision_telemetry"),
                "lower_usage": data.get("lower_usage"),
            }
        )
    else:
        row.update(
            {
                "success": False,
                "reason": f"worker_rc_{rc}",
                "strict_release_pass": False,
                "strict_plus_retract_pass": False,
            }
        )
    s0_info = row.get("system0") or {}
    print(
        f"[DONE ] {run_name} rc={rc} native={row['success']} "
        f"strict={row['strict_release_pass']} retract={row['strict_plus_retract_pass']} "
        f"s0_rej={s0_info.get('rejected_count', 0)} s0_rep={s0_info.get('repaired_count', 0)} "
        f"s0_pass={s0_info.get('depth_advisory_passthrough_count', 0)} wall={wall_s}s",
        flush=True,
    )
    return row


def _aggregate(rows: list[dict[str, Any]], arms: list[str]) -> tuple[dict[str, Any], str]:
    by_arm: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in arms}
    for r in rows:
        if r["arm"] in by_arm:
            by_arm[r["arm"]][r["case_id"]] = r

    groups = sorted({r["group"] for r in rows})
    summary: dict[str, Any] = {"arms": arms, "total_rows": len(rows), "per_arm": {}, "paired": {}}

    for arm in arms:
        arm_rows = list(by_arm[arm].values())
        n = len(arm_rows)
        s0_rej = sum((r.get("system0") or {}).get("rejected_count", 0) for r in arm_rows)
        s0_rep = sum((r.get("system0") or {}).get("repaired_count", 0) for r in arm_rows)
        s0_pass = sum(
            (r.get("system0") or {}).get("depth_advisory_passthrough_count", 0) for r in arm_rows
        )
        s0_chk = sum((r.get("system0") or {}).get("total_checks", 0) for r in arm_rows)
        rej_by_code: dict[str, int] = {}
        for r in arm_rows:
            for k, v in ((r.get("system0") or {}).get("rejection_counts") or {}).items():
                rej_by_code[k] = rej_by_code.get(k, 0) + int(v)
        coll_keys = (
            "total_sim_ticks",
            "table_contact_ticks",
            "arm_link_contact_ticks",
            "gripper_fixture_contact_ticks",
            "tracking_lag_interrupts",
        )
        coll_totals = {
            k: sum((r.get("physical_collision_telemetry") or {}).get(k, 0) for r in arm_rows)
            for k in coll_keys
        }
        latencies = [
            float((r.get("system0") or {}).get("mean_latency_ms", 0.0))
            for r in arm_rows
            if (r.get("system0") or {}).get("total_checks", 0) > 0
        ]
        summary["per_arm"][arm] = {
            "n": n,
            "completed_rc0": sum(1 for r in arm_rows if r["rc"] == 0),
            "native_success": sum(1 for r in arm_rows if r["success"]),
            "strict_release_pass": sum(1 for r in arm_rows if r["strict_release_pass"]),
            "strict_plus_retract_pass": sum(1 for r in arm_rows if r["strict_plus_retract_pass"]),
            "system0_total_checks": s0_chk,
            "system0_rejected": s0_rej,
            "system0_repaired": s0_rep,
            "system0_depth_passthrough": s0_pass,
            "system0_rejection_rate": round(s0_rej / s0_chk, 4) if s0_chk else 0.0,
            "system0_rejection_counts": rej_by_code,
            "system0_mean_latency_ms": (
                round(sum(latencies) / len(latencies), 3) if latencies else 0.0
            ),
            "physical_collisions": coll_totals,
            "mean_actions": round(sum(r.get("actions", 0) for r in arm_rows) / max(n, 1), 2),
            "mean_calls": round(
                sum(r.get("lower_chat_calls", 0) for r in arm_rows) / max(n, 1), 2
            ),
            "mean_wall_s": round(
                sum(r.get("episode_wall_s", 0.0) for r in arm_rows) / max(n, 1), 1
            ),
        }

    # Paired comparison vs "off" baseline.
    if "off" in by_arm:
        for arm in arms:
            if arm == "off":
                continue
            common_ids = sorted(set(by_arm["off"]) & set(by_arm[arm]))
            for metric in ("success", "strict_release_pass", "strict_plus_retract_pass"):
                wins = sum(
                    1
                    for cid in common_ids
                    if by_arm[arm][cid][metric] and not by_arm["off"][cid][metric]
                )
                losses = sum(
                    1
                    for cid in common_ids
                    if not by_arm[arm][cid][metric] and by_arm["off"][cid][metric]
                )
                ties = len(common_ids) - wins - losses
                summary["paired"].setdefault(arm, {})[metric] = {
                    "n": len(common_ids),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                }

    # Build Markdown report.
    header_cols = (
        "| Arm | n | Native SR | Strict 1.5s | +Retract | S0 0-Tick Rej | "
        "Table Ticks | Arm-Link Ticks | Lag Int | Mean Act | Mean Wall (s) |"
    )
    lines = [
        "# System 0 Paired Ablation Report (`arch/eta0-system-v3`)",
        "",
        "## Overall Results",
        "",
        header_cols,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        s = summary["per_arm"][arm]
        c = s["physical_collisions"]
        rej_pct = s["system0_rejection_rate"] * 100.0
        lines.append(
            f"| `{arm}` | {s['n']} | {s['native_success']}/{s['n']} | "
            f"{s['strict_release_pass']}/{s['n']} | {s['strict_plus_retract_pass']}/{s['n']} | "
            f"{s['system0_rejected']}/{s['system0_total_checks']} ({rej_pct:.1f}%) | "
            f"{c['table_contact_ticks']} | {c['arm_link_contact_ticks']} | "
            f"{c['tracking_lag_interrupts']} | {s['mean_actions']} | {s['mean_wall_s']} |"
        )

    lines.extend(["", "## Per-Group Breakdown", ""])
    for grp in groups:
        lines.append(f"### Group: `{grp}`")
        lines.append(
            "| Arm | n | Native | Strict 1.5s | +Retract | S0 Rej | Table Ticks | Arm-Link Ticks |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in arms:
            g_rows = [r for r in by_arm[arm].values() if r["group"] == grp]
            gn = len(g_rows)
            nat = sum(1 for r in g_rows if r["success"])
            st = sum(1 for r in g_rows if r["strict_release_pass"])
            rt = sum(1 for r in g_rows if r["strict_plus_retract_pass"])
            rej = sum((r.get("system0") or {}).get("rejected_count", 0) for r in g_rows)
            tbl = sum(
                (r.get("physical_collision_telemetry") or {}).get("table_contact_ticks", 0)
                for r in g_rows
            )
            al = sum(
                (r.get("physical_collision_telemetry") or {}).get("arm_link_contact_ticks", 0)
                for r in g_rows
            )
            lines.append(
                f"| `{arm}` | {gn} | {nat}/{gn} | {st}/{gn} | {rt}/{gn} | "
                f"{rej} | {tbl} | {al} |"
            )
        lines.append("")

    if summary["paired"]:
        lines.extend(["## Paired Deltas vs `off`", ""])
        for arm, metrics in summary["paired"].items():
            lines.append(f"- **`{arm}` vs `off`**: " + ", ".join(
                f"{m}: +{v['wins']} / ={v['ties']} / -{v['losses']}"
                for m, v in metrics.items()
            ))
        lines.append("")

    return summary, "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite-json", type=Path, required=True)
    p.add_argument("--sessions-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--research-config",
        type=Path,
        default=Path("research/configs/system0_eval_k6_xml.json"),
    )
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--table-z-mm", type=float, default=-20.0)
    p.add_argument("--min-clearance-mm", type=float, default=8.0)
    p.add_argument("--allow-target-contact-mm", type=float, default=90.0)
    p.add_argument("--episode-timeout-s", type=int, default=1020)
    args = p.parse_args()

    repo_root = Path.cwd().resolve()
    suite = json.loads(args.suite_json.read_text(encoding="utf-8"))
    cases = suite["cases"]
    seed = int(suite.get("seed", 1234))
    clients = _discover_clients(args.sessions_dir)
    has_curobo = _probe_curobo()
    arms = ["off", "cpu", "curobo"] if has_curobo else ["off", "cpu"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "suite_name": suite["suite_name"],
        "arms": arms,
        "curobo_available": has_curobo,
        "gpu_replicas": len(clients),
        "workers_per_gpu": args.workers_per_gpu,
        "cases": len(cases),
        "total_episodes": len(cases) * len(arms),
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"SYSTEM0_ABLATION_META {json.dumps(meta)}", flush=True)

    # Interleave (case, arm) tasks across GPU replicas so each replica stays balanced.
    jobs = [(case, arm) for case in cases for arm in arms]
    max_workers = max(1, len(clients) * max(1, args.workers_per_gpu))
    lock = threading.Lock()
    results_path = args.output_dir / "results.jsonl"
    rows: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _run_one,
                repo_root,
                case,
                arm,
                seed,
                clients[idx % len(clients)],
                args.research_config.resolve(),
                args.output_dir,
                table_z_mm=args.table_z_mm,
                min_clearance_mm=args.min_clearance_mm,
                allow_target_contact_mm=args.allow_target_contact_mm,
                timeout_s=args.episode_timeout_s,
            )
            for idx, (case, arm) in enumerate(jobs)
        ]
        for fut in concurrent.futures.as_completed(futures):
            row = fut.result()
            with lock:
                rows.append(row)
                with results_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary, md = _aggregate(rows, arms)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(md, encoding="utf-8")
    print("SYSTEM0_ABLATION_COMPLETE", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
