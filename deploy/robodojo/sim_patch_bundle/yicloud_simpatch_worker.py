#!/usr/bin/env python3
"""Headless H200 RoboDojo dual-system worker using YangW796/Sim_Patch + ETA0-system Adapter v2.

Runs inside RoboDojo native Python 3.11 venv with Sim_Patch Warp CUDA rendering
(no Vulkan / no RTX renderer required), connecting to local vLLM (lower) and
GPFS/HTTP bridged Codex GPT-6.3-Astra (upper).
"""
from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import types
import urllib.error
import urllib.request
from typing import Any

import numpy as np


class _NoOpWsModelClient:
    def __init__(self, *args, **kwargs):
        pass
    def call(self, *args, **kwargs):
        return None
    def close(self):
        pass


class RetryingChatClient:
    """OpenAI-compatible callable returning raw chat-completion JSON dict."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "local",
        temperature: float = 0.6,
        max_tokens: int = 10240,
        timeout_s: float = 260.0,
        reasoning_effort: str | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.reasoning_effort = reasoning_effort
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        clean_messages = [
            {k: v for k, v in m.items() if k != "reasoning_content"}
            if m.get("role") == "assistant"
            else m
            for m in messages
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": clean_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(4):
            req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with self.opener.open(req, timeout=self.timeout_s) as resp:
                    reply = json.loads(resp.read().decode("utf-8"))
                    images = sum(1 for m in messages if isinstance(m.get("content"),list)
                                 for entry in m["content"] if entry.get("type") == "image_url")
                    print("IMAGES", images, flush=True)
                    print("POLICY_OK", self.model, "http", resp.status, "usage", reply.get("usage"), flush=True)
                    return reply
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {e.code} from {self.url}: {body}")
                if e.code in (408, 429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(8.0, 1.5 * (attempt + 1)))
                    continue
                raise last_err
            except Exception as e:
                last_err = e
                if attempt < 3:
                    time.sleep(min(8.0, 1.5 * (attempt + 1)))
                    continue
                raise
        assert last_err is not None
        raise last_err


def _make_simpatch_sensor_record(camera_manager):
    """Build OpenCV/ROS CameraCalibration record from Sim_Patch GL extrinsics + K."""

    def sensor_record(camera, *, rgb_shape, depth_shape, environment_origin):
        env_id = getattr(camera, "_simpatch_env_id", 0)
        cam_k = getattr(camera, "_simpatch_cam_k", 0)
        k = np.asarray(camera_manager.get_camera_intrinsics(cam_k, env_id), dtype=float)
        t_gl = np.asarray(camera_manager.get_camera_extrinsics(cam_k, env_id), dtype=float)
        origin = np.asarray(
            environment_origin.detach().cpu().numpy()
            if hasattr(environment_origin, "detach")
            else environment_origin,
            dtype=float,
        )
        # Sim_Patch / USD camera frame is OpenGL (+X right, +Y up, -Z forward).
        # ETA0 CameraCalibration expects OpenCV/ROS (+X right, +Y down, +Z forward).
        t_cw = t_gl.copy()
        t_cw[:3, 1] *= -1.0
        t_cw[:3, 2] *= -1.0
        t_cw[:3, 3] -= origin

        height, width = int(rgb_shape[0]), int(rgb_shape[1])
        return {
            "intrinsics": {
                "fx": float(k[0, 0]),
                "fy": float(k[1, 1]),
                "cx": float(k[0, 2]) - 0.5,
                "cy": float(k[1, 2]) - 0.5,
                "width": width,
                "height": height,
            },
            "extrinsics": {
                "camera_to_world": t_cw.tolist(),
            },
        }

    return sensor_record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_name", required=True)
    ap.add_argument("--seed_index", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eta0_dir", required=True)
    ap.add_argument("--robodojo_root", default=os.environ.get("ROBODOJO_ROOT", ""))
    ap.add_argument("--sim_patch_dir", default=os.environ.get("ROBODOJO_SIM_PATCH_DIR", ""))
    ap.add_argument("--lower_url", default=os.environ.get("ETA0_LOWER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--lower_model", default=os.environ.get("ETA0_LOWER_MODEL", "eta0-27b"))
    ap.add_argument("--upper_url", default=os.environ.get("ETA0_UPPER_URL", "http://127.0.0.1:18830/v1"))
    ap.add_argument("--upper_model", default=os.environ.get("ETA0_UPPER_MODEL", "gpt-6.3-astra"))
    ap.add_argument("--arm", default="arm3_event_dual_reset")
    ap.add_argument("--lower_protocol", choices=["xml", "json"], default="json")
    ap.add_argument("--include_log_depth", action="store_true")
    ap.add_argument("--lower_temperature", type=float, default=0.6)
    ap.add_argument("--lower_reasoning_effort", default="low")
    ap.add_argument("--max_actions", type=int, default=60)
    ap.add_argument("--max_lower_calls", type=int, default=90)
    ap.add_argument("--max_upper_calls", type=int, default=10)
    ap.add_argument("--max_wall_seconds", type=float, default=900.0)
    ap.add_argument("--boot_only", action="store_true")
    ap.add_argument(
        "--guard_ik_continuity",
        action="store_true",
        help="Reject adjacent IK joint jumps > 1.5 rad (v36 experimental continuity guard).",
    )
    args = ap.parse_args()
    if not args.robodojo_root or not args.sim_patch_dir:
        ap.error("--robodojo_root and --sim_patch_dir (or ROBODOJO_ROOT / ROBODOJO_SIM_PATCH_DIR) are required")
    inference_api_key = os.environ.pop("INF_API_KEY", "") or os.environ.pop("OPENAI_API_KEY", "") or "local"
    if not args.boot_only and inference_api_key == "local" and not args.lower_url.startswith(("http://127.0.0.1", "http://localhost")):
        ap.error("missing INF_API_KEY or OPENAI_API_KEY for remote lower endpoint")

    for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(pk, None)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
    os.environ["ROBODOJO_ROOT"] = args.robodojo_root

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, args.eta0_dir)
    sys.path.insert(0, args.sim_patch_dir)

    summary: dict[str, Any] = {
        "task_name": args.task_name,
        "seed_index": args.seed_index,
        "arm": args.arm,
        "lower_model": args.lower_model,
        "upper_model": args.upper_model,
        "renderer": os.environ.get("DOJO_RENDERER", "custom_warp"),
        "status": "starting",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    t0_all = time.perf_counter()
    simulation_app = None
    env = None

    try:
        os.chdir(args.robodojo_root)
        sys.path.insert(0, args.robodojo_root)

        # 1. Launch headless SimulationApp via Sim_Patch flags (no Vulkan / no RTX renderer)
        from isaacsim import SimulationApp

        flags = [
            "--/exts/omni.kit.registry.nucleus/registryEnabled=false",
            "--/exts/omni.kit.renderer.core/autostartRenderer=false",
            "--/exts/omni.kit.renderer.core/present/enabled=false",
            "--/app/renderer/enabled=false",
            "--/app/vulkan=false",
            "--/app/window/enabled=false",
            "--/isaaclab/cameras_enabled=false",
            "--/physics/updateToUsd=true",
            "--/app/enableStdoutOutput=true",
        ]
        experience = Path(args.robodojo_root) / "third_party/IsaacLab/apps/isaaclab.python.headless.kit"
        simulation_app = SimulationApp(
            dict(headless=True, multi_gpu=False, extra_args=flags),
            experience=str(experience),
        )

        # 2. Clear any Kit-shadowed top-level task/env/utils BEFORE installing Sim_Patch stubs!
        for key in list(sys.modules):
            if key.split(".")[0] in {"task", "env", "utils"}:
                sys.modules.pop(key)

        import patch as sim_patch
        sim_patch.bind_headless_imports()

        for mod_name in ("client_server", "client_server.ws", "client_server.ws.model_client"):
            if mod_name not in sys.modules:
                sys.modules[mod_name] = types.ModuleType(mod_name)
        sys.modules["client_server.ws.model_client"].WsModelClient = _NoOpWsModelClient

        from omegaconf import OmegaConf
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
        from env.environment.base_env import BaseEnv
        from env.scene_manager.objects import geometry
        from env.seed_manager.seed_manager import SeedManager
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization
        from dojo_runtime.catalog import layouts
        import src.eval_client.eval_env as eval_env_mod

        eval_env_mod.WsModelClient = _NoOpWsModelClient
        BaseEnv.render = lambda self: None

        if os.environ.get("DOJO_LOCAL_STAND"):
            orig_ref = geometry.add_reference_to_stage
            def _local_ref(usd_path, prim_path):
                if str(usd_path).endswith("/camera_stand/00000/object.usd"):
                    usd_path = os.environ["DOJO_LOCAL_STAND"]
                return orig_ref(usd_path=usd_path, prim_path=prim_path)
            geometry.add_reference_to_stage = _local_ref

        if any(name == args.task_name and kind == "fluid" for name, kind, _ in layouts(Path(args.robodojo_root), particles=True)):
            from dojo_runtime.containers import bind_container_colliders
            bind_container_colliders()

        task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
        eval_cfg.update({
            "task_name": args.task_name,
            "num_envs": 1,
            "config_name": "arx_x5",
            "device_id": 0,
            "eval_batch": False,
            "policy_name": "dual_simpatch",
            "additional_info": "yicloud_simpatch",
            "seed": 0,
            "physx_monitor_enabled": False,
        })
        deploy_cfg = {
            "policy_name": "dual_simpatch",
            "port": 19999,
            "host": "127.0.0.1",
            "protocol": "ws",
            "policy_server_url": "ws://127.0.0.1:19999",
            "evaluation_id": f"yicloud_{args.task_name}_s{args.seed_index}",
            "trial_id": f"{args.task_name}-s{args.seed_index}",
            "action_case_id": f"{args.task_name}_case",
            "repeat_index": None,
        }
        raw_cfg = {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
        }
        task_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), args.task_name)
        raw_cfg["task_env"] = load_yaml(task_path)
        raw_cfg["eval_cfg"] = eval_cfg
        raw_cfg["deploy_cfg"] = deploy_cfg
        conf = OmegaConf.create(raw_cfg)
        conf.sim.scene.num_envs = 1
        conf.sim.device = "cpu"
        conf.sim.use_fabric = False
        conf.sim.seed = [0]
        conf.camera.default_frequency = int(eval_cfg.get("observation", {}).get("collect_freq", 0) or 0)
        for cam_name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if cam_name in conf.camera.annotator:
                conf.camera.annotator[cam_name].setdefault(
                    "distance_to_image_plane_capture", dict(type="distance_to_image_plane", device="cpu")
                )
        conf, eval_num = process_config(process_randomization(conf), task_name=args.task_name)
        conf.eval_cfg.eval_num = eval_num

        # 3. Create EvalEnv + reset to verified stable layout seed
        env = eval_env_mod.create_eval_env(conf, simulation_app)
        env._stream_vision = lambda *a, **kw: None
        if hasattr(env, "obs_manager") and env.obs_manager is not None:
            env.obs_manager.collect_depth = True

        # Override EvalEnv.setup_scene to skip 40x dummy Warp renders during 200-step warmup
        def _fast_simpatch_setup_scene():
            env.scene_manager.apply_saved_poses(env_idx_list=[0])
            env._align_layout_success()
            ok_stab, unstable_envs = env.scene_manager.layout_manager.check_layout_stability(env)
            unstable_envs = [idx for idx in set(unstable_envs) if idx < env.num_envs]
            env.unstable_nums += len(unstable_envs)
            env.episode_nums -= len(unstable_envs)
            if not ok_stab or env.episode_nums <= 0:
                raise RuntimeError("Layout unstable during setup_scene")
            for _ in range(200):
                env.sim_step()
        env.setup_scene = _fast_simpatch_setup_scene

        seeds = env.seed_manager
        if not 0 <= args.seed_index < len(seeds.seed_list):
            raise ValueError(f"seed_index {args.seed_index} outside [0, {len(seeds.seed_list)})")
        chosen_layout = None
        record = bool(os.environ.get("RECORD_ROLLOUT"))
        for offset in range(1 if record else min(3, len(seeds.seed_list))):
            layout = seeds.seed_list[(args.seed_index + offset) % len(seeds.seed_list)]
            try:
                env.reset(seed=[layout])
                if env.success[0] and 0 not in env.unstable_envs:
                    chosen_layout = layout
                    break
            except Exception as reset_exc:
                print(f"[yicloud-simpatch] layout {layout} unstable: {reset_exc}", flush=True)
        if chosen_layout is None:
            raise RuntimeError("No stable layout found")

        summary["layout"] = chosen_layout
        if record:
            import hashlib, shutil
            src = Path(seeds.seed_info[chosen_layout]["scene_layout"])
            shutil.copyfile(src,out_dir/"layout.json")
            summary["layout_name"] = src.name
            summary["layout_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
            (out_dir/"START.json").write_text(json.dumps(summary,indent=2))
            original_take = env.take_action_batch
            def to_array(x):
                if hasattr(x, "detach"):
                    x=x.detach().cpu().numpy()
                return np.asarray(x).tolist()
            def recorded_take(actions, env_idx_list):
                payload=json.dumps(dict(t=time.time(),env_idx_list=env_idx_list,actions=actions),default=to_array)
                result=original_take(actions,env_idx_list=env_idx_list)
                with (out_dir/"substeps.jsonl").open("a") as sub:
                    print(payload,file=sub)
                return result
            env.take_action_batch = recorded_take

        # Populate official RoboDojo reward & progress-score criteria (mandatory!)
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        rm = env.reward_manager
        total_checks = len(rm.check_list[0]) + len(rm.final_check_list[0]) + len(rm.trigger_check_list[0])
        if total_checks <= 0:
            raise RuntimeError(f"RewardManager has 0 checks after run_reward() for {args.task_name}")
        print(f"[yicloud-simpatch] reward armed: checks={total_checks} step_lim={env.step_lim}", flush=True)
        if hasattr(env, "capture_manager") and env.capture_manager is not None:
            env.capture_manager.reset()

        # Tag camera stubs with (env_id, cam_k) for Sim_Patch sensor_record
        cm = env.camera_manager
        for env_i, cam_list in enumerate(cm.cameras):
            for cam_k, cam_obj in enumerate(cam_list):
                cam_obj._simpatch_env_id = env_i
                cam_obj._simpatch_cam_k = cam_k

        # Expose `distance_to_image_plane` (H, W, 1) as `depth` (H, W) for RoboDojoEvalEnvAdapter
        orig_get_obs_batch = env.get_obs_batch
        def _patched_get_obs_batch(env_idx_list=None, last_frame=False):
            batch = orig_get_obs_batch(env_idx_list=env_idx_list, last_frame=last_frame)
            for obs in batch:
                vision = obs.get("vision", {})
                for cam_name, frame in vision.items():
                    if isinstance(frame, dict) and frame.get("depth") is None and frame.get("distance_to_image_plane") is not None:
                        d = frame["distance_to_image_plane"]
                        arr = d.detach().cpu().numpy() if hasattr(d, "detach") else np.asarray(d)
                        frame["depth"] = np.squeeze(arr).astype(np.float32)
            return batch
        env.get_obs_batch = _patched_get_obs_batch

        # 4. Run official ETA0-system RoboDojoEvalEnvAdapter + run_dual_episode
        from robodojo_dual.adapter import RoboDojoEvalEnvAdapter, SubstepConfig
        from robodojo_dual.config import load_config
        from robodojo_dual.controller import run_dual_episode

        cfg_path = Path(args.eta0_dir) / "robodojo_dual" / "configs" / f"{args.arm}.json"
        cfg = load_config(cfg_path)
        overrides: dict[str, Any] = {
            "max_wall_seconds": float(args.max_wall_seconds),
            "lower_protocol": args.lower_protocol,
            "include_log_depth": bool(args.include_log_depth),
        }
        if args.max_actions > 0:
            overrides["max_actions"] = args.max_actions
        if args.max_lower_calls > 0:
            overrides["max_lower_calls"] = args.max_lower_calls
        if args.max_upper_calls > 0:
            overrides["max_upper_calls"] = args.max_upper_calls
        cfg = dc_replace(cfg, **overrides)

        adapter = RoboDojoEvalEnvAdapter(
            env,
            env_idx=0,
            substep_config=SubstepConfig(guard_ik_continuity=args.guard_ik_continuity),
            sensor_record_fn=_make_simpatch_sensor_record(cm),
        )
        # Prime initial observation so instruction is available
        first = adapter.observe()
        summary["rgbd"] = {}
        for name, view in first.query_views.items():
            rgb = np.asarray(view.image)
            valid_depth = np.isfinite(view.depth) & (view.depth > 0)
            summary["rgbd"][name] = dict(shape=list(rgb.shape), std=round(float(rgb.std()), 3),
                                         valid_depth_pixels=int(valid_depth.sum()))
            if rgb.std() < 1 or valid_depth.sum() < 32:
                raise RuntimeError(f"Empty RGB-D observation: {name}")
        if args.max_lower_calls == 1:
            summary["probe"] = "one_lower_call"
        instruction = str(adapter.coord.obs_cache[0].get("instruction") or f"Complete the RoboDojo task: {args.task_name}.")
        summary["boot_s"] = round(time.perf_counter() - t0_all, 2)

        summary["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        summary["instruction"] = instruction
        if args.boot_only:
            summary.update(status="ok", probe="boot_only", layout=chosen_layout)
            print("BOOT_OK", instruction, flush=True)
            return
        lower_client = RetryingChatClient(
            base_url=args.lower_url,
            model=args.lower_model,
            api_key=inference_api_key,
            temperature=args.lower_temperature,
            max_tokens=10240,
            timeout_s=260.0,
            reasoning_effort=(None if args.lower_reasoning_effort in ("", "none", "None") else args.lower_reasoning_effort),
        )
        upper_client = RetryingChatClient(
            base_url=args.upper_url,
            model=args.upper_model,
            api_key="local",
            temperature=0.2,
            max_tokens=2048,
            timeout_s=260.0,
            reasoning_effort=None,
        )

        ep_id = f"{args.task_name}--{args.arm}--s{args.seed_index}"
        ep_dir = out_dir / ep_id
        ep_dir.mkdir(parents=True, exist_ok=True)

        boot_s = summary["boot_s"]
        print(f"[yicloud-simpatch] starting {ep_id} boot={boot_s}s layout={chosen_layout} inst={instruction!r}", flush=True)
        if record:
            def traced(client,role):
                def call(messages):
                    started=time.time()
                    try:
                        answer=client(messages)
                    except Exception as exc:
                        with (out_dir/"transport-errors.jsonl").open("a") as f:
                            print(json.dumps(dict(role=role,t=started,error=type(exc).__name__)),file=f)
                        raise
                    choice=answer["choices"][0]
                    with (out_dir/"policy.jsonl").open("a") as f:
                        print(json.dumps(dict(role=role,t=started,latency=time.time()-started,
                            model=client.model,content=choice["message"].get("content"),
                            finish=choice.get("finish_reason"),usage=answer.get("usage")),ensure_ascii=False),file=f)
                    return answer
                return call
            lower_client=traced(lower_client,"lower")
            upper_client=traced(upper_client,"upper")
        res = run_dual_episode(
            benchmark=adapter,
            lower_policy=lower_client,
            upper_policy=upper_client if cfg.mode != "single" else None,
            config=cfg,
            episode_id=ep_id,
            instruction=instruction,
            output_dir=ep_dir,
            receipt_observer=adapter.receipt_observer,
        )
        res_dict = res.to_dict()
        raw_unstable = getattr(env, "unstable_envs", None)
        unstable_envs = (
            [int(x) for x in raw_unstable]
            if isinstance(raw_unstable, (list, tuple, set))
            else ([] if raw_unstable is None else [raw_unstable])
        )
        res_dict.update({
            "task_name": args.task_name,
            "seed_index": args.seed_index,
            "layout": chosen_layout,
            "instruction": instruction,
            "native_success": bool(adapter.success()),
            "native_terminal": bool(adapter.native_terminal),
            "native_score": float(adapter.native_score),
            "frames_executed": int(adapter.coord.frames_executed[0]),
            "unstable_envs": unstable_envs,
            "guard_ik_continuity": bool(args.guard_ik_continuity),
            "elapsed_total_s": round(time.perf_counter() - t0_all, 2),
            "status": "ok",
        })
        summary.update(res_dict)
        s_ok, s_sc, s_rs, s_dt = summary["native_success"], summary["native_score"], summary.get("reason"), summary["elapsed_total_s"]
        print(f"[yicloud-simpatch] DONE {ep_id} success={s_ok} score={s_sc} reason={s_rs} dt={s_dt}s", flush=True)
    except Exception as exc:
        summary["status"] = "error"
        summary["error_type"] = type(exc).__name__
        summary["error_msg"] = str(exc)
        if "Layout unstable during setup_scene" in str(exc):
            summary["anomaly_class"] = "env_init_unstable"
        summary["traceback"] = traceback.format_exc()
        tb_txt = summary["traceback"]
        print(f"[yicloud-simpatch] ERROR {args.task_name}: {exc}\n{tb_txt}", flush=True)
    finally:
        summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (out_dir / "SUMMARY.tmp").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (out_dir / "SUMMARY.tmp").replace(out_dir / "SUMMARY.json")
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if summary.get("status") == "ok" else 1)


if __name__ == "__main__":
    main()
