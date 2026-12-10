"""Phase-1 inference: kicker (HumanoidSoccer LSTM) vs keeper (Humanoid-Goalkeeper HIMPPO).

Launch Isaac Sim first, then drive the combined env with both frozen policies.

Example:
  python scripts/play_kick_vs_gk.py \
    --task Isaac-KickVsGoalkeeper-Direct-v0 \
    --kicker_ckpt ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt \
    --keeper_ckpt ~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt \
    --motion_path ~/HumanoidSoccer/motions/soccer-stylized \
    --num_envs 4

Add ``--headless`` to run without the Isaac Sim window (e.g. on a headless server).
"""

"""Launch Isaac Sim simulator first."""

import argparse
import glob
import math
import os
import sys

# IMPORTANT: import gymnasium (which pulls numpy's C++ exts) and torch BEFORE any
# isaaclab/isaacsim import. numpy's bit_generator C++ exts link the conda env's
# libstdc++.so.6 (which provides CXXABI_1.3.15). Importing gymnasium/numpy first
# locks conda's libstdc++ into the process; otherwise the system's older
# libstdc++ (max CXXABI_1.3.13) gets picked up and omni.kit.test later fails
# (conda's libicui18n.so.78 requires CXXABI_1.3.15) -- the GUI Kit then crashes.
import contextlib

import gymnasium as gym  # noqa: F401
import torch  # noqa: F401

# Import isaaclab_tasks (lazy -- does NOT eagerly load isaaclab.sim/scene C++ deps)
# before isaaclab.app, mirroring the working goalkeeper play_himppo.py order.
import isaaclab_tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

# Import isaaclab.sim/scene BEFORE isaaclab.app (keeps the conda libstdc++ that
# gymnasium/numpy just locked in as the process libstdc++).
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import setup_preset_cli  # noqa: F401  (mirror working goalkeeper order)


@configclass
class _ScanCfg:
    """Minimal soccer-free cfg so launch_simulation can scan sim/scene and boot
    the Isaac Sim Kit *before* any ``soccer`` (HumanoidSoccer) import.

    Importing ``soccer.tasks.tracking.mdp.commands_multi_motion_soccer`` (which
    ``cosoccer``'s env_cfg depends on) before the Kit starts corrupts the USD
    Tf registry and crashes ``omni.kit.test``. Deferring all soccer/cosoccer
    imports to *after* the Kit is running avoids this. ``launch_simulation``
    only scans for ``PhysicsCfg``/``CameraCfg`` to pick the physics backend and
    renderer, so this stub (default PhysX sim + camera-less scene) suffices.
    """

    sim: SimulationCfg = SimulationCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4, env_spacing=20.0, replicate_physics=True
    )

parser = argparse.ArgumentParser(description="Kick-vs-goalkeeper inference demo.")
parser.add_argument("--task", type=str, default="Isaac-KickVsGoalkeeper-Direct-v0")
parser.add_argument(
    "--kicker_ckpt",
    type=str,
    default=os.path.expanduser(
        "~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt"
    ),
)
parser.add_argument(
    "--keeper_ckpt",
    type=str,
    default=os.path.expanduser("~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt"),
)
parser.add_argument(
    "--motion_path",
    type=str,
    default=os.path.expanduser("~/HumanoidSoccer/motions/soccer-stylized"),
    help="Glob pattern (dir or .npz list) for kicker reference motions.",
)
parser.add_argument("--agent_yaml", type=str, default=None, help="Override kicker params/agent.yaml.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--realtime", action="store_true", default=False)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--keeper_lock_s",
    type=float,
    default=2.0,
    help="Freeze the keeper root and joints (zero displacement) for this many seconds, then run the keeper checkpoint. 0 disables.",
)
# Newer IsaacLab launch API. visualizer=["kit"] opens the Isaac Sim GUI window
# by default; passing --headless still runs without a window.
add_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

# Import goalkeeper.tasks before the Kit starts (mirrors the working goalkeeper
# play script order). goalkeeper.tasks does NOT depend on soccer, so it is safe
# to import before the Kit. Empirically this pre-Kit import is part of what lets
# the GUI Kit start cleanly (it pulls in conda libstdc++ via goalkeeper's deps).
import goalkeeper.tasks  # noqa: F401


def _set_viewport_camera(eye, lookat):
    """Position the active Kit viewport camera at ``eye`` looking at ``lookat``.

    Best-effort: tries several Isaac Sim viewport APIs across versions and
    silently no-ops if none are available (e.g. in headless mode).
    """
    try:
        import omni.kit.commands
    except Exception:
        return
    eye_t = tuple(float(v) for v in eye)
    look_t = tuple(float(v) for v in lookat)
    # Try the newer viewport camera API first.
    try:
        from omni.kit.viewport.window.core.core import ViewportWindow
        vp = ViewportWindow.get_active_viewport_window()
        if vp is not None:
            cam = vp.viewport_api if hasattr(vp, "viewport_api") else None
            if cam is not None and hasattr(cam, "set_camera_position"):
                cam.set_camera_position(eye_t[0], eye_t[1], eye_t[2], use_world_coords=True)
            if cam is not None and hasattr(cam, "set_camera_target"):
                cam.set_camera_target(look_t[0], look_t[1], look_t[2], use_world_coords=True)
            return
    except Exception:
        pass
    # Fallback: legacy GetViewportWindowCommand + set_camera_position/target.
    try:
        res = omni.kit.commands.execute("GetViewportWindowCommand")
        vp = res[1] if isinstance(res, tuple) and len(res) > 1 else res
        if vp is not None:
            if hasattr(vp, "set_camera_position"):
                vp.set_camera_position(eye_t[0], eye_t[1], eye_t[2], use_world_coords=True)
            if hasattr(vp, "set_camera_target"):
                vp.set_camera_target(look_t[0], look_t[1], look_t[2], use_world_coords=True)
    except Exception:
        pass


def _resolve_motion_files(motion_path: str) -> list[str]:
    if os.path.isdir(motion_path):
        files = sorted(glob.glob(os.path.join(motion_path, "**", "*.npz"), recursive=True))
    else:
        files = sorted(glob.glob(motion_path))
    if not files:
        raise FileNotFoundError(f"No .npz motion files found under: {motion_path}")
    return files


def main():
    scan_cfg = _ScanCfg()
    scan_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        scan_cfg.sim.device = args_cli.device

    # launch_simulation scans scan_cfg, decides Kit is needed (visualizer=["kit"]),
    # and boots the Isaac Sim app. The app is closed when the context exits.
    with launch_simulation(scan_cfg, args_cli):
        # Kit is now running -- safe to import soccer/cosoccer (the USD Tf
        # registry is already initialized, so MotionCommandCfg no longer crashes).
        import cosoccer.tasks  # noqa: F401  (registers Isaac-KickVsGoalkeeper-Direct-v0)
        from cosoccer.policies.dual_policy import DualPolicy, default_agent_yaml_for_kicker
        from cosoccer.tasks.direct.kick_vs_gk.kick_vs_gk_env_cfg import (
            KEEPER_OFFSET_Y,
            KickVsGoalkeeperEnvCfg,
        )

        env_cfg = KickVsGoalkeeperEnvCfg()
        env_cfg.keeper_lock_s = args_cli.keeper_lock_s
        env_cfg.scene.num_envs = args_cli.num_envs
        # The env's action_space must match the kicker action dim (29) so the
        # policy builds with 29 outputs. The placeholder action passed to
        # env.step is ignored by _pre_physics_step.
        env_cfg.action_space = 29
        env_cfg.motion_cfg.motion_files = _resolve_motion_files(args_cli.motion_path)
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = env.unwrapped  # access KickVsGoalkeeperEnv directly

        env.reset(seed=args_cli.seed)

        # Frame env 0's kicker (near origin, facing -Y) and keeper (at y=-5).
        # env_origins are not at the world origin for num_envs>1, so anchor the
        # camera to env 0.
        env0_origin = env.scene.env_origins[0].cpu().tolist()
        mid_y = env0_origin[1] + 0.5 * KEEPER_OFFSET_Y  # midpoint along the kick axis
        lookat = (env0_origin[0], mid_y, 0.8)
        eye = (env0_origin[0] + 7.0, mid_y, 3.5)  # look from +X onto the -Y play
        _set_viewport_camera(eye=eye, lookat=lookat)
        print(f"[INFO] env 0 origin = {env0_origin}")
        print(f"[INFO] viewport camera eye={eye} lookat={lookat}")
        kq = env.kicker.data.root_quat_w[0]  # xyzw
        kx, ky, kz, kw = (kq[i].item() for i in range(4))
        kicker_yaw_deg = math.degrees(math.atan2(2.0 * (kw * kz + kx * ky), 1.0 - 2.0 * (ky * ky + kz * kz)))
        rq = env.robot.data.root_quat_w[0]
        rx, ry, rz, rw = (rq[i].item() for i in range(4))
        keeper_yaw_deg = math.degrees(math.atan2(2.0 * (rw * rz + rx * ry), 1.0 - 2.0 * (ry * ry + rz * rz)))
        print(f"[INFO] env 0 kicker_xy=({env.kicker.data.root_pos_w[0,0].item():.3f}, "
              f"{env.kicker.data.root_pos_w[0,1].item():.3f}) yaw={kicker_yaw_deg:.0f}deg "
              f"keeper_xy=({env.robot.data.root_pos_w[0,0].item():.3f}, "
              f"{env.robot.data.root_pos_w[0,1].item():.3f}) yaw={keeper_yaw_deg:.0f}deg "
              f"ball_xy=({env.ball.data.root_pos_w[0,0].item():.3f}, "
              f"{env.ball.data.root_pos_w[0,1].item():.3f})")

        agent_yaml = args_cli.agent_yaml or default_agent_yaml_for_kicker(args_cli.kicker_ckpt)
        dual = DualPolicy(env, args_cli.kicker_ckpt, args_cli.keeper_ckpt, agent_yaml, str(env.device))
        # Clear any LSTM hidden state for all envs before the first inference.
        dual.reset(torch.arange(env.num_envs, device=env.device))

        print("[INFO] Kick-vs-goalkeeper inference ready.")
        print(f"[INFO]   kicker joints ({len(env.kicker_dof_names)}): {env.kicker_dof_names}")
        print(f"[INFO]   keeper joints ({len(env.keeper_dof_names)}): {env.keeper_dof_names}")

        step_dt = env.step_dt
        placeholder_actions = torch.zeros(env.num_envs, 29, device=env.device)
        sim = env.sim
        while True:
            # Exit when the GUI window is closed (no-op in headless: loop runs until Ctrl-C).
            if sim.visualizers and not any(v.is_running() and not v.is_closed for v in sim.visualizers):
                break
            with torch.inference_mode():
                obs, rew, terminated, timed_out, info = env.step(placeholder_actions)
            done = terminated | timed_out
            if done.any():
                env_ids = done.nonzero(as_tuple=False).flatten()
                dual.reset(env_ids)
            if args_cli.realtime:
                import time

                time.sleep(step_dt)

        env.close()


if __name__ == "__main__":
    main()
