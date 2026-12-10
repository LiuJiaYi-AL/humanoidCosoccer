"""Helper to instantiate soccer's MotionCommand inside a DirectRLEnv.

MotionCommand is a :class:`isaaclab.managers.CommandTerm` and expects an env
that exposes:

* ``num_envs``, ``device``
* ``scene`` with ``__getitem__`` (returns the kicker Articulation for the
  configured ``asset_name`` and the ball RigidObject for ``"soccer_ball"``),
  ``env_origins``, and a ``sensors`` dict
* ``cfg.decimation`` and ``cfg.sim.dt``

A :class:`isaaclab.envs.DirectRLEnv` already provides all of these. The only
attribute MotionCommand reads that DirectRLEnv lacks is
``termination_manager.terminated`` — but that is only used by
``_adaptive_sampling``, which we avoid by forcing ``sampling_strategy="uniform"``.

This module therefore just constructs the MotionCommand and wires it to the
combined env. It also exposes a tiny shim so the MotionCommand's
``_resample_command`` (which writes kicker joint/root state and ball state to
sim) is driven explicitly from the env's reset/step hooks rather than from a
CommandManager.

Call ``.reset(env_ids)`` on episode reset and ``.compute(dt)`` *after* physics
(same order as ``ManagerBasedRLEnv``: action → sim → command.compute → obs).
Do not ``compute()`` in ``_pre_physics_step``: that advances the clip before
the policy acts and is one frame ahead of soccer training.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnv

    from ..tasks.direct.kick_vs_gk.kick_vs_gk_env_cfg import KickVsGoalkeeperEnvCfg


def build_motion_command(
    env: "DirectRLEnv",
    motion_cfg,
    *,
    pre_strike_time_s: tuple[float, float] | None = None,
):
    """Construct and return a soccer MotionCommand bound to ``env``.

    The returned object is *not* owned by a CommandManager; the env must call
    ``.reset(env_ids)`` on episode reset and ``.compute(dt)`` each step.

    When ``pre_strike_time_s`` is set, overrides uniform frame-0 starts: each
    reset samples a start ``T`` seconds before the per-motion strike frame.
    ``None`` keeps soccer's default (start at frame 0).
    """
    from soccer.tasks.tracking.mdp.commands_multi_motion_soccer import MotionCommand

    if not motion_cfg.motion_files:
        raise ValueError(
            "motion_cfg.motion_files is empty; pass --motion_path with .npz files."
        )
    # Force uniform sampling so MotionCommand never touches env.termination_manager.
    motion_cfg.sampling_strategy = "uniform"
    motion_cfg.debug_vis = False
    # The MotionCommand stores itself on env via _state_prefix flags; that is fine
    # because DirectRLEnv allows arbitrary attribute assignment.
    cmd = MotionCommand(motion_cfg, env)
    _convert_motion_quats_wxyz_to_xyzw(cmd)
    if pre_strike_time_s is not None:
        _patch_uniform_sampling_near_strike(cmd, env, pre_strike_time_s)
    return cmd


def _convert_motion_quats_wxyz_to_xyzw(cmd) -> None:
    """Soccer .npz body_quat_w is wxyz (old Isaac Lab); current Lab tensors are xyzw.

    Without this, MotionCommand writes the kicker root as a roll about +X and the
    robot still appears to face +X instead of the clip heading (-Y).
    """
    from isaaclab.utils.math import convert_quat

    cmd.motion._body_quat_w = convert_quat(cmd.motion._body_quat_w, to="xyzw")
    cmd.body_quat_relative_w.zero_()
    cmd.body_quat_relative_w[:, :, 3] = 1.0  # xyzw identity
    # Ball write uses wxyz identity (quat[..., 0] = 1); a sphere is rotation-invariant.


def motion_step_dt(env_cfg: "KickVsGoalkeeperEnvCfg") -> float:
    """Control-step dt = sim.dt * decimation (matches soccer env)."""
    return float(env_cfg.sim.dt) * float(env_cfg.decimation)


def _compute_strike_frames(cmd) -> torch.Tensor:
    """Per-motion strike frame index (same heuristic as kick-contact ball placement).

    Returns shape ``(num_files,)``. Falls back to ``length - 1`` when the kick leg
    is unknown or the swing heuristic finds nothing.
    """
    motion = cmd.motion
    num_files = motion.num_files
    strike = motion.file_lengths.clone() - 1
    for m_idx in range(num_files):
        motion_len = int(motion.file_lengths[m_idx].item())
        label = (
            cmd.motion_kick_leg_names[m_idx]
            if m_idx < len(cmd.motion_kick_leg_names)
            else "unknown"
        )
        if label not in ("left", "right"):
            continue
        foot_name = f"{label}_ankle_roll_link"
        if foot_name not in cmd.cfg.body_names:
            continue
        foot_idx = cmd.cfg.body_names.index(foot_name)
        foot_pos = motion.body_pos_w[m_idx, :motion_len, foot_idx]
        foot_vel = motion.body_lin_vel_w[m_idx, :motion_len, foot_idx]
        foot_z = foot_pos[:, 2]
        foot_speed_xy = torch.norm(foot_vel[:, :2], dim=-1)
        if foot_speed_xy.numel() == 0 or float(foot_speed_xy.max()) <= 1e-6:
            continue
        fast_thresh = 0.5 * float(foot_speed_xy.max())
        fast_mask = foot_speed_xy > fast_thresh
        if not torch.any(fast_mask):
            continue
        z_in_fast = torch.where(fast_mask, foot_z, torch.full_like(foot_z, float("inf")))
        strike[m_idx] = int(z_in_fast.argmin())
    return strike


def _patch_uniform_sampling_near_strike(
    cmd,
    env: "DirectRLEnv",
    pre_strike_time_s: tuple[float, float],
) -> None:
    """Replace ``_uniform_sampling`` so resets start ``T`` before the strike frame."""
    t_lo, t_hi = float(pre_strike_time_s[0]), float(pre_strike_time_s[1])
    if t_hi < t_lo:
        t_lo, t_hi = t_hi, t_lo
    control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
    steps_lo = max(0, int(round(t_lo / control_dt)))
    steps_hi = max(steps_lo, int(round(t_hi / control_dt)))

    strike_frames = _compute_strike_frames(cmd)
    cmd.strike_frames = strike_frames
    cmd.pre_strike_steps_range = (steps_lo, steps_hi)

    def _uniform_sampling(env_ids: Sequence[int] | torch.Tensor) -> None:
        if isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=cmd.device, dtype=torch.long).view(-1)
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long, device=cmd.device)
        n = ids.numel()
        if n == 0:
            return
        motion_indices = torch.randint(0, cmd.motion.num_files, (n,), device=cmd.device)
        cmd.motion_idx[ids] = motion_indices
        cmd.motion_length[ids] = cmd.motion.file_lengths[motion_indices]

        if steps_hi == steps_lo:
            pre_steps = torch.full((n,), steps_lo, device=cmd.device, dtype=torch.long)
        else:
            pre_steps = torch.randint(steps_lo, steps_hi + 1, (n,), device=cmd.device)

        start = strike_frames[motion_indices] - pre_steps
        start = torch.clamp(start, min=0)
        start = torch.minimum(start, cmd.motion_length[ids] - 1)
        cmd.time_steps[ids] = start

    cmd._uniform_sampling = _uniform_sampling
