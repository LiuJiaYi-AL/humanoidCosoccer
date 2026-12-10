"""Phase-2 alternating self-play training for kick-vs-goalkeeper.

Each round freezes one side (snapshot) and trains the other with standard PPO,
warm-started from that side's last checkpoint. Rounds alternate:

  Round 1: train kicker, freeze keeper = --keeper_ckpt
  Round 2: train keeper, freeze kicker = round-1 kicker snapshot
  Round 3: train kicker, freeze keeper = round-2 keeper snapshot
  ...

Snapshots are written to ``logs/kick_vs_gk/<side>_round<R>/``. The latest
snapshot of each side is fed as the opponent to the next round of the other side.

Example:
  python scripts/train_kick_vs_gk.py \
    --kicker_ckpt ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt \
    --keeper_ckpt ~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt \
    --motion_path ~/HumanoidSoccer/motions/soccer-stylized \
    --num_envs 1024 --rounds 4 --iters_per_round 500
"""

"""Launch Isaac Sim simulator first."""

import argparse
import glob
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Alternating self-play training.")
parser.add_argument("--kicker_ckpt", type=str, required=True)
parser.add_argument("--keeper_ckpt", type=str, required=True)
parser.add_argument("--motion_path", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--iters_per_round", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--log_root", type=str, default="logs/kick_vs_gk")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import cosoccer.tasks  # noqa: F401
from cosoccer.policies.dual_policy import (
    load_keeper_inference,
    load_kicker_inference,
    default_agent_yaml_for_kicker,
)
from cosoccer.tasks.direct.kick_vs_gk.kick_vs_gk_env_cfg import (
    KickVsGoalkeeperEnvCfg,
    configure_training_side,
)


def _resolve_motion_files(motion_path: str) -> list[str]:
    if os.path.isdir(motion_path):
        files = sorted(glob.glob(os.path.join(motion_path, "**", "*.npz"), recursive=True))
    else:
        files = sorted(glob.glob(motion_path))
    if not files:
        raise FileNotFoundError(f"No .npz motion files found under: {motion_path}")
    return files


def _load_opponent(side, ckpt, agent_yaml, device):
    if side == "kicker":
        return load_kicker_inference(ckpt, agent_yaml, device)
    return load_keeper_inference(ckpt, device)


def _build_runner(side, env, device):
    """Construct the learning-side runner (warm-started)."""
    if side == "kicker":
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from cosoccer.tasks.direct.kick_vs_gk.agents.rsl_rl_kicker_cfg import (
            KickerTrainPPORunnerCfg,
        )
        wrapped = RslRlVecEnvWrapper(env)
        runner = OnPolicyRunner(wrapped, KickerTrainPPORunnerCfg().to_dict(), log_dir=None, device=device)
        return runner, wrapped
    else:  # keeper: HIMPPO architecture, AMP disabled
        from goalkeeper.tasks.direct.goalkeeper.agents.him_vec_env_wrapper import HimVecEnvWrapper
        from goalkeeper.rl.runners import HIMOnPolicyRunner
        from cosoccer.tasks.direct.kick_vs_gk.agents.rsl_rl_keeper_cfg import (
            KeeperTrainPPORunnerCfg,
        )
        wrapped = HimVecEnvWrapper(env)
        train_cfg = KeeperTrainPPORunnerCfg().to_dict()
        train_cfg["amp"]["amp_coef"] = 0.0  # disable AMP style loss
        runner = HIMOnPolicyRunner(wrapped, train_cfg, log_dir=None, device=device)
        return runner, wrapped


def main():
    device = str(args_cli.device) if args_cli.device else "cuda:0"
    motion_files = _resolve_motion_files(args_cli.motion_path)
    kicker_agent_yaml = default_agent_yaml_for_kicker(args_cli.kicker_ckpt)

    # Track the latest snapshot per side (seeded with the CLI checkpoints).
    latest = {"kicker": args_cli.kicker_ckpt, "keeper": args_cli.keeper_ckpt}

    for round_idx in range(1, args_cli.rounds + 1):
        side = "kicker" if round_idx % 2 == 1 else "keeper"
        frozen_side = "keeper" if side == "kicker" else "kicker"
        frozen_ckpt = latest[frozen_side]
        print(f"\n[Round {round_idx}] training side={side}, frozen {frozen_side}={frozen_ckpt}")

        env_cfg = KickVsGoalkeeperEnvCfg()
        env_cfg.scene.num_envs = args_cli.num_envs
        configure_training_side(env_cfg, side)
        env_cfg.motion_cfg.motion_files = motion_files
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device

        task_id = (
            "Isaac-KickVsGoalkeeper-TrainKicker-Direct-v0"
            if side == "kicker"
            else "Isaac-KickVsGoalkeeper-TrainKeeper-Direct-v0"
        )
        env_gym = gym.make(task_id, cfg=env_cfg)
        env = env_gym.unwrapped
        env.reset(seed=args_cli.seed + round_idx)

        # Inject frozen opponent.
        opp = _load_opponent(frozen_side, frozen_ckpt, kicker_agent_yaml, device)
        env.cfg.opponent_policy = {frozen_side: opp}

        runner, wrapped = _build_runner(side, env_gym, device)
        # Warm-start the learning side from its latest checkpoint.
        runner.load(latest[side], load_optimizer=False)

        log_dir = os.path.join(args_cli.log_root, f"{side}_round{round_idx}")
        os.makedirs(log_dir, exist_ok=True)
        runner.logger_type = "tensorboard"
        if runner.writer is None:
            from torch.utils.tensorboard import SummaryWriter
            runner.writer = SummaryWriter(log_dir=log_dir, flush_secs=10)

        runner.learn(iters_per_round=args_cli.iters_per_round)
        snapshot_path = os.path.join(log_dir, f"model_{args_cli.iters_per_round}.pt")
        runner.save(snapshot_path, info={"round": round_idx, "side": side})
        latest[side] = snapshot_path
        print(f"[Round {round_idx}] saved {side} snapshot -> {snapshot_path}")

        runner.writer.close() if runner.writer else None
        env_gym.close()

    print("\n[INFO] Alternating self-play training complete.")
    simulation_app.close()


if __name__ == "__main__":
    main()
