"""Submit, stage, and monitor the colocated 8-GPU YICloud System 0 paired ablation job."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

YICLOUD_WHL = str(Path.home() / ".codex/skills/yicloud/assets/yicloud_cli-0.5.0-py3-none-any.whl")
SSH_KEY = str(Path.home() / ".ssh/id_ed25519_eta0_yicloud")
PROJECT = "fdj-infra"
ZONE_ID = "cn-shanghai-a"
QUOTA_GROUP = "fdj_post_train_taskpool"
IMAGE = "registry.gate.yicloud.com.cn/fdj-infra/eta0-train:v01"
MOUNTS = [
    "gpfs://gpfs5/yfzhang:/root",
    "gpfs://gpfs2/avalanche-share2:/mnt/share",
    "gpfs://gpfs2/avalanche-shared-model2:/mnt/model",
]


def yicloud(args: list[str]) -> dict:
    cmd = [
        "uv",
        "tool",
        "run",
        "--python",
        "3.12",
        "--from",
        YICLOUD_WHL,
        "yicloud",
        "--json",
        *args,
    ]
    out = subprocess.check_output(cmd, text=True, timeout=90)
    return json.loads(out)


def ssh_run(replica: str, remote_cmd: str, *, stdin_bytes: bytes | None = None) -> str:
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
        "-i",
        SSH_KEY,
        "-p",
        "2202",
        f"{replica}.zhangyifei+root.{PROJECT}.pod@ssh.gate.yicloud.com.cn",
        remote_cmd,
    ]
    res = subprocess.run(cmd, input=stdin_bytes, capture_output=True, check=True, timeout=180)
    return res.stdout.decode("utf-8", errors="replace")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=f"eta0-v3-sys0-ablation-{time.strftime('%m%d-%H%M')}")
    p.add_argument("--gpu", type=int, default=8)
    p.add_argument("--cpu", type=int, default=128)
    p.add_argument("--memory", default="1024Gi")
    p.add_argument("--priority", default="9")
    p.add_argument("--max-wall-s", type=int, default=7200)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--state-dir", type=Path, required=True)
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    args.state_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = f"/mnt/share/yfzhang/evaluations/eta0-arch-v3/{args.name}"

    boot_cmd = (
        f"set -eu; umask 077; export PATH=/usr/local/nvidia/bin:$PATH; "
        f"d={remote_dir}; mkdir -p \"$d\"; cd \"$d\"; "
        f"echo SYS0_BOOT; nvidia-smi --query-gpu=name,memory.total --format=csv; "
        f"for i in $(seq 1 180); do "
        f"if test -f start.ready; then "
        f"exec timeout -k 30 {args.max_wall_s} bash start.ready \"$d\"; fi; "
        f"sleep 5; done; echo STAGING_TIMEOUT; exit 1"
    )
    create_args = [
        "job",
        "create",
        "--project",
        PROJECT,
        "--zone-id",
        ZONE_ID,
        "--name",
        args.name,
        "--image",
        IMAGE,
        "--command",
        boot_cmd,
        "--quota-group",
        QUOTA_GROUP,
        "--positive-tag",
        "feature/gpfs=yes",
        "--enable-sshd",
        "--priority",
        str(args.priority),
        "--gpu",
        str(args.gpu),
        "--cpu",
        str(args.cpu),
        "--memory",
        args.memory,
    ]
    for m in MOUNTS:
        create_args.extend(["--mount", m])

    if args.dry_run:
        preview = yicloud(create_args)
        (args.state_dir / "job-preview.json").write_text(json.dumps(preview, indent=2) + "\n")
        print(json.dumps(preview, indent=2))
        return

    # 1. Build clean archive of HEAD from arch/eta0-system-v3.
    tar_path = args.state_dir / "source.tgz"
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(tar_path), "HEAD"],
        cwd=str(repo_root),
        check=True,
    )
    print(f"Packed repo HEAD -> {tar_path} ({tar_path.stat().st_size} bytes)", flush=True)

    # 2. Submit YICloud job.
    created = yicloud(create_args + ["--submit"])
    (args.state_dir / "job.json").write_text(json.dumps(created, indent=2) + "\n")
    job_id = created["JobId"]
    print(f"SUBMITTED JobId={job_id} Name={args.name} RemoteDir={remote_dir}", flush=True)

    # 3. Wait for Running + discover replica name.
    replica = ""
    for _ in range(180):
        info = yicloud(["job", "get", job_id, "--project", PROJECT, "--zone-id", ZONE_ID])
        phase = info.get("Phase")
        if phase in ("Failed", "Stopped", "Succeeded"):
            msg = info.get("Message")
            raise RuntimeError(f"Job {job_id} entered terminal phase {phase}: {msg}")
        if phase == "Running":
            reps = yicloud(
                ["job", "replicas", job_id, "--project", PROJECT, "--zone-id", ZONE_ID]
            )
            items = reps.get("Items") or reps.get("Replicas") or []
            if items:
                first = items[0]
                replica = first.get("ReplicaName") or first.get("Name") or ""
                if replica:
                    break
        time.sleep(5)
    if not replica:
        raise TimeoutError(f"Timed out waiting for Running replica on {job_id}")
    (args.state_dir / "replica.txt").write_text(replica + "\n")
    print(f"RUNNING Replica={replica}", flush=True)

    # 4. Stage source.tgz and node_entry.sh via SSH (retry briefly until sshd is ready).
    entry_bytes = (repo_root / "scripts/system0_ablation/node_entry.sh").read_bytes()
    payload = subprocess.check_output(
        [
            "tar",
            "-cf",
            "-",
            "-C",
            str(args.state_dir),
            "source.tgz",
            "-C",
            str(repo_root / "scripts/system0_ablation"),
            "node_entry.sh",
        ],
        env={"COPYFILE_DISABLE": "1", "PATH": "/usr/bin:/bin"},
    )
    for attempt in range(24):
        try:
            out = ssh_run(
                replica,
                f"set -eu; mkdir -p {remote_dir}; cd {remote_dir}; tar -xf -; "
                f"chmod +x node_entry.sh; mv node_entry.sh start.ready; ls -la",
                stdin_bytes=payload,
            )
            print("STAGED_OK:\n" + out, flush=True)
            break
        except Exception as exc:
            if attempt == 23:
                raise
            print(f"Waiting for sshd on {replica} ({attempt + 1}/24): {exc}", flush=True)
            time.sleep(5)

    meta = {
        "job_id": job_id,
        "name": args.name,
        "replica": replica,
        "remote_dir": remote_dir,
        "gpu": args.gpu,
        "cpu": args.cpu,
        "memory": args.memory,
        "entry_bytes": len(entry_bytes),
    }
    (args.state_dir / "launch_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("LAUNCH_COMPLETE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
