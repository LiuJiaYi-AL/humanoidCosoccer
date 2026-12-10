"""Phase-2 task rewards for alternating self-play training.

The env calls ``compute_training_reward(env, side)`` each step. Dense
rewards keep the learning side moving; terminal rewards fire on
goal_scored / save_success (detected in ``_detect_terminal_events``).
"""

from __future__ import annotations

import torch


def _kicker_motion_tracking_reward(env) -> torch.Tensor:
    """Small penalty for deviating from the reference joint trajectory.

    Keeps the warm-started motion style from collapsing during training.
    """
    joint_pos = env.kicker.data.joint_pos.torch
    ref_joint_pos = env.motion_cmd.joint_pos
    return torch.norm(joint_pos - ref_joint_pos, dim=-1)


def _keeper_dense_reward(env) -> torch.Tensor:
    """Light dense signal toward the ball end-target (mirrors goalkeeper eereach)."""
    return -env.dist * 0.1


def compute_training_reward(env, side: str) -> torch.Tensor:
    cfg = env.cfg
    n = env.num_envs
    device = env.device
    reward = torch.zeros(n, device=device)

    if side == "kicker":
        # Dense: small motion-tracking penalty (positive = stay on motion).
        reward += -cfg.rew_motion_tracking * _kicker_motion_tracking_reward(env)
        # Terminal: goal scored (+), ball saved by keeper (-).
        reward[env._goal_scored] += cfg.rew_goal_scored
        reward[env._save_success] += cfg.rew_ball_saved_penalty
    else:  # keeper
        # Dense: approach the ball end-target.
        reward += cfg.rew_keeper_base + _keeper_dense_reward(env)
        # Terminal: save success (+), goal conceded (-).
        reward[env._save_success] += cfg.rew_save_success
        reward[env._goal_scored] += cfg.rew_goal_conceded

    return reward
