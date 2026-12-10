"""Play two trained snapshots (kicker vs keeper) from alternating self-play.

Same logic as ``play_kick_vs_gk.py``; both sides are rsl_rl/HIMPPO checkpoints so
the standard DualPolicy loader handles them. Use this after ``train_kick_vs_gk.py``.

Example:
  python scripts/play_kick_vs_gk_trained.py \
    --kicker_ckpt logs/kick_vs_gk/kicker_round3/model_500.pt \
    --keeper_ckpt logs/kick_vs_gk/keeper_round4/model_500.pt \
    --motion_path ~/HumanoidSoccer/motions/soccer-stylized --num_envs 4
"""

"""Launch Isaac Sim simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play trained kick-vs-goalkeeper snapshots.")
parser.add_argument("--task", type=str, default="Isaac-KickVsGoalkeeper-Direct-v0")
parser.add_argument("--kicker_ckpt", type=str, required=True)
parser.add_argument("--keeper_ckpt", type=str, required=True)
parser.add_argument("--motion_path", type=str, required=True)
parser.add_argument("--agent_yaml", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--realtime", action="store_true", default=False)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--keeper_lock_s",
    type=float,
    default=2.0,
    help="Freeze the keeper root and joints (zero displacement) for this many seconds, then run the keeper checkpoint. 0 disables.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import glob
import gymnasium as gym
import os
import torch

import cosoccer.tasks  # noqa: F401
from cosoccer.policies.dual_policy import DualPolicy, default_agent_yaml_for_kicker
from cosoccer.tasks.direct.kick_vs_gk.kick_vs_gk_env_cfg import KickVsGoalkeeperEnvCfg


def _resolve_motion_files(motion_path: str) -> list[str]:
    if os.path.isdir(motion_path):
        files = sorted(glob.glob(os.path.join(motion_path, "**", "*.npz"), recursive=True))
    else:
        files = sorted(glob.glob(motion_path))
    if not files:
        raise FileNotFoundError(f"No .npz motion files found under: {motion_path}")
    return files


def main():
    env_cfg = KickVsGoalkeeperEnvCfg()
    env_cfg.keeper_lock_s = args_cli.keeper_lock_s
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

    print("[INFO] Playing trained snapshots.")
    print(f"[INFO]   kicker: {args_cli.kicker_ckpt}")
    print(f"[INFO]   keeper: {args_cli.keeper_ckpt}")

    step_dt = env.step_dt
    placeholder_actions = torch.zeros(env.num_envs, 29, device=env.device)
    while simulation_app.is_running():
        with torch.inference_mode():
            obs, rew, terminated, timed_out, info = env.step(placeholder_actions)
        done = terminated | timed_out
        if done.any():
            dual.reset(done.nonzero(as_tuple=False).flatten())
        if args_cli.realtime:
            import time
            time.sleep(step_dt)
    env.close()


if __name__ == "__main__":
    main()
