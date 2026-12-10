"""Record ball trajectories kicked by the kicker, for retraining the goalkeeper.

Run the combined kick-vs-goalkeeper env with both frozen policies, detect each
kick contact, and record the ball's pose/velocity every env step (expressed in
the goalkeeper training frame: keeper at origin facing +X, ball approaching
from +X). Stop a recording when the ball passes the goal line, slows below a
threshold, or the episode ends. Save the collected trajectories to a .pt file
that ``GoalkeeperEnv`` can replay via ``cfg.ball_trajectory_file``.

The recorded frame-0 (kick-contact) pose+velocity is what the keeper training
env uses as the ball's initial state under pure-initial-conditions replay;
the rest of the trajectory is kept for filtering / future kinematic replay.

Coordinate mapping (cosoccer env-local -> keeper-local):
  keeper sits at (KEEPER_OFFSET_X, KEEPER_OFFSET_Y) with yaw +90 deg, so
    keeper_local_x =  ball_env_local_y - KEEPER_OFFSET_Y
    keeper_local_y = -(ball_env_local_x - KEEPER_OFFSET_X)
    keeper_local_z =  ball_env_local_z
  (velocity uses the same rotation and is translation-free).
  Both offsets are the keeper root. Dropping KEEPER_OFFSET_X puts the ball
  on the keeper's center line; in the scene the kick line is 1 m to the side.

Example:
  python scripts/record_kicked_balls.py \
    --task Isaac-KickVsGoalkeeper-Direct-v0 \
    --kicker_ckpt ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt \
    --keeper_ckpt ~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt \
    --motion_path ~/HumanoidSoccer/motions/soccer-stylized \
    --num_envs 64 --num_trajectories 200 \
    --out logs/kicked_balls.pt --headless
"""

"""Launch Isaac Sim simulator first."""

import argparse
import contextlib
import glob
import math
import os
import sys

# Lock conda libstdc++ before any isaaclab/isaacsim import (see play_kick_vs_gk.py).
import gymnasium as gym  # noqa: F401
import torch  # noqa: F401

import isaaclab_tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import setup_preset_cli  # noqa: F401

import goalkeeper.tasks  # noqa: F401


@configclass
class _ScanCfg:
    sim: SimulationCfg = SimulationCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4, env_spacing=20.0, replicate_physics=True
    )


parser = argparse.ArgumentParser(description="Record kicked-ball trajectories.")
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
)
parser.add_argument("--agent_yaml", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_trajectories", type=int, default=200,
                    help="Total trajectories to collect before exiting.")
parser.add_argument("--min_traj_len", type=int, default=5,
                    help="Discard trajectories shorter than this many steps.")
parser.add_argument("--stop_speed", type=float, default=0.5,
                    help="Ball speed (m/s) below which a recording is stopped.")
parser.add_argument("--out", type=str, default="logs/kicked_balls.pt")
parser.add_argument("--seed", type=int, default=42)
add_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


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

    with launch_simulation(scan_cfg, args_cli):
        import cosoccer.tasks  # noqa: F401
        from cosoccer.policies.dual_policy import DualPolicy, default_agent_yaml_for_kicker
        from cosoccer.tasks.direct.kick_vs_gk.kick_vs_gk_env_cfg import (
            KEEPER_OFFSET_X,
            KEEPER_OFFSET_Y,
            KickVsGoalkeeperEnvCfg,
        )

        env_cfg = KickVsGoalkeeperEnvCfg()
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.action_space = 29
        env_cfg.motion_cfg.motion_files = _resolve_motion_files(args_cli.motion_path)
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device

        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        env.reset(seed=args_cli.seed)

        agent_yaml = args_cli.agent_yaml or default_agent_yaml_for_kicker(args_cli.kicker_ckpt)
        dual = DualPolicy(env, args_cli.kicker_ckpt, args_cli.keeper_ckpt, agent_yaml, str(env.device))
        dual.reset(torch.arange(env.num_envs, device=env.device))

        n = env.num_envs
        device = env.device
        step_dt = env.step_dt
        goal_line_y = env.cfg.goal_line_y  # cosoccer env-local: ball y < this is past keeper

        # Per-env recording state.
        recording = torch.zeros(n, dtype=torch.bool, device=device)
        buf_pos: list[list[torch.Tensor]] = [[] for _ in range(n)]
        buf_vel: list[list[torch.Tensor]] = [[] for _ in range(n)]
        trajectories: list[dict] = []
        target = args_cli.num_trajectories

        print(f"[INFO] Recording up to {target} trajectories from {n} envs "
              f"(stop_speed={args_cli.stop_speed} m/s, min_len={args_cli.min_traj_len}).")

        placeholder = torch.zeros(n, 29, device=device)
        sim = env.sim
        with torch.inference_mode():
            while len(trajectories) < target:
                if sim.visualizers and not any(
                    v.is_running() and not v.is_closed for v in sim.visualizers
                ):
                    break

                obs, rew, terminated, timed_out, info = env.step(placeholder)
                done = terminated | timed_out

                # Current ball state in cosoccer env-local frame.
                ball_pos_w = env.ball.data.root_pos_w.torch
                ball_vel_w = env.ball.data.root_lin_vel_w.torch
                origins = env.scene.env_origins
                bx = ball_pos_w[:, 0] - origins[:, 0]
                by = ball_pos_w[:, 1] - origins[:, 1]
                bz = ball_pos_w[:, 2] - origins[:, 2]
                vx = ball_vel_w[:, 0]
                vy = ball_vel_w[:, 1]
                vz = ball_vel_w[:, 2]
                # Map to keeper-local (keeper root at (KEEPER_OFFSET_X,
                # KEEPER_OFFSET_Y), yaw +90). The ball is in front of the
                # keeper (+X) and the kick line keeps the 1 m lateral offset.
                kx = by - KEEPER_OFFSET_Y
                ky = -(bx - KEEPER_OFFSET_X)
                kz = bz
                kvx = vy
                kvy = -vx
                kvz = vz
                pos_local = torch.stack([kx, ky, kz], dim=-1)
                vel_local = torch.stack([kvx, kvy, kvz], dim=-1)
                ball_speed = torch.norm(ball_vel_w, dim=-1)

                # Start recording on a fresh kick contact (ball_kicked False->True).
                new_kick = env.ball_kicked & (~recording)
                recording = recording | new_kick

                # Append a frame for every env that is currently recording.
                rec_ids = recording.nonzero(as_tuple=False).flatten()
                for i in rec_ids.tolist():
                    buf_pos[i].append(pos_local[i].clone())
                    buf_vel[i].append(vel_local[i].clone())

                # Stop conditions: episode done, ball past goal line, or ball slowed.
                past_goal = by < goal_line_y
                stopped = ball_speed < args_cli.stop_speed
                stop_mask = done | (recording & (past_goal | stopped))

                stop_ids = stop_mask.nonzero(as_tuple=False).flatten()
                for i in stop_ids.tolist():
                    if not recording[i]:
                        continue
                    traj_pos = torch.stack(buf_pos[i], dim=0)
                    traj_vel = torch.stack(buf_vel[i], dim=0)
                    if traj_pos.shape[0] >= args_cli.min_traj_len:
                        trajectories.append({
                            "pos": traj_pos.cpu(),
                            "vel": traj_vel.cpu(),
                            "dt": float(step_dt),
                        })
                        if (len(trajectories) % 20) == 0 or len(trajectories) == target:
                            print(f"[INFO] collected {len(trajectories)}/{target} trajectories")
                    recording[i] = False
                    buf_pos[i] = []
                    buf_vel[i] = []

                # Reset frozen opponent recurrent state for finished envs.
                if done.any():
                    done_ids = done.nonzero(as_tuple=False).flatten()
                    dual.reset(done_ids)
                    # Episode reset clears ball_kicked; recording already stopped above.

        env.close()

        if not trajectories:
            print("[WARN] No trajectories collected. Check that kicks are happening.")
            return

        out_path = os.path.abspath(args_cli.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        # Persist the ball + ground physics used during recording so the
        # replay/training env can match them (cosoccer ball is 0.4 kg / r=0.11 m
        # on a restitution=0.8 ground; the goalkeeper env default is 0.1 kg /
        # r=0.10 m on a restitution=0.0 ground). Replaying the same initial
        # velocity on a lighter ball / deader ground would decelerate much
        # faster, so the keeper would train against balls that stop short of
        # the real kick.
        recorded_ball_mass = float(env_cfg.ball_cfg.spawn.mass_props.mass)
        torch.save({
            "trajectories": trajectories,
            "dt": float(step_dt),
            "num_trajectories": len(trajectories),
            "frame": "keeper_local",  # keeper body at origin facing +X, ball from +X
            "keeper_offset_x": float(KEEPER_OFFSET_X),
            "keeper_offset_y": float(KEEPER_OFFSET_Y),
            "lateral_origin": "keeper_body",
            "note": (
                "Keeper-local, keeper body at the origin facing +X. "
                "kx = by - KEEPER_OFFSET_Y, ky = -(bx - KEEPER_OFFSET_X). "
                "Frame 0 is kick contact."
            ),
            "ball_mass": recorded_ball_mass,
            "ball_radius": 0.11,  # cosoccer soccer.usda sphere radius
            "ball_usd_path": env_cfg.ball_cfg.spawn.usd_path,
            "ground_restitution": float(env_cfg.ground_cfg.physics_material.restitution),
            "ground_static_friction": float(env_cfg.ground_cfg.physics_material.static_friction),
            "ground_dynamic_friction": float(env_cfg.ground_cfg.physics_material.dynamic_friction),
        }, out_path)
        print(f"[INFO] Saved {len(trajectories)} trajectories -> {out_path}")
        # Quick stats.
        lens = torch.tensor([t["pos"].shape[0] for t in trajectories])
        starts = torch.stack([t["pos"][0] for t in trajectories])
        print(f"[INFO] traj length: min={lens.min().item()} max={lens.max().item()} "
              f"mean={lens.float().mean().item():.1f}")
        print(f"[INFO] start pos (keeper-local) x: "
              f"min={starts[:,0].min().item():.2f} max={starts[:,0].max().item():.2f} "
              f"y: min={starts[:,1].min().item():.2f} max={starts[:,1].max().item():.2f} "
              f"z: min={starts[:,2].min().item():.2f} max={starts[:,2].max().item():.2f}")
        v0 = torch.stack([t["vel"][0] for t in trajectories])
        print(f"[INFO] start vel (keeper-local) vx: "
              f"min={v0[:,0].min().item():.2f} max={v0[:,0].max().item():.2f} "
              f"speed={torch.norm(v0,dim=-1).mean().item():.2f} m/s mean")


if __name__ == "__main__":
    main()
