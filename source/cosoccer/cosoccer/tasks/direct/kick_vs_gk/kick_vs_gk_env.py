"""KickVsGoalkeeperEnv: one kicker (HumanoidSoccer) + one keeper (Humanoid-Goalkeeper) + shared ball.

Phase 1 is inference-only: two frozen policies are injected via
``env.kicker_policy`` / ``env.keeper_policy`` and called inside
``_pre_physics_step``. The env's own action_space is a placeholder.

Geometry (env-local): kicker + ball stay in the HumanoidSoccer motion frame
(clips face -Y, ball at the kicking foot, destination at (0, -5) matching
standalone soccer training). Keeper uses the Humanoid-Goalkeeper standing
pose, rigidly mapped onto that kick axis: at (0, -5) with yaw +90 deg so it
faces +Y. A ball travelling -Y then approaches from keeper-local +X, matching
keeper training. Keeper obs is in the keeper torso frame, so it stays
invariant to this world placement.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files import spawn_ground_plane
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_inv, sample_uniform

from goalkeeper.assets import (
    G1_DEFAULT_JOINT_POS,
    G1_FOOT_SOLE_OFFSET_Z,
    G1_INIT_JOINT_POS,
    G1_INIT_ROOT_Z,
    G1_JOINT_NAMES,
    damping_for_joint,
    stiffness_for_joint,
)
from soccer.tasks.tracking.mdp.kick_detection import KickContactTracker

from .kick_vs_gk_env_cfg import (
    DESTINATION_CENTER_X,
    DESTINATION_CENTER_Y,
    KEEPER_HISTORY,
    KEEPER_OFFSET_X,
    KEEPER_OFFSET_Y,
    KEEPER_ONE_STEP_OBS,
    KEEPER_PRIVILEGED_OBS,
    KEEPER_YAW,
    KICKER_NUM_JOINTS,
    KICKER_OBS_DIM,
    SOCCER_FIELD_USD,
)
from .kick_vs_gk_env_cfg import KickVsGoalkeeperEnvCfg

KEEPER_ROOT_Z = G1_INIT_ROOT_Z


class KickVsGoalkeeperEnv(DirectRLEnv):
    cfg: KickVsGoalkeeperEnvCfg

    def __init__(self, cfg: KickVsGoalkeeperEnvCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.dt = self.step_dt
        self.num_dofs = KICKER_NUM_JOINTS
        self.num_obs = int(self.cfg.observation_space)
        self.num_actions = int(self.cfg.action_space)
        self.num_one_step_obs = KEEPER_ONE_STEP_OBS
        self.actor_obs_length = KEEPER_ONE_STEP_OBS * KEEPER_HISTORY
        self.num_privileged_obs = KEEPER_PRIVILEGED_OBS
        self.actor_history_length = KEEPER_HISTORY
        self.num_ballobs = 3
        self.kicker_policy = None
        self.keeper_policy = None
        # Phase-2 HIMPPO-runner compatibility (AMP disabled → stubs).
        self.num_amp_obs = 0
        self.motions = None
        self._termination_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._termination_privileged_obs = torch.zeros(self.num_envs, 0, device=self.device)
        self._resolve_keeper_indices()
        self._resolve_kicker_indices()
        self._init_buffers()
        self._build_motion_command()
        self._build_kick_tracker()
        # True after a physics step so _get_observations advances the clip.
        # env.reset() never sets this, so the first obs stays command frame 0.
        self._motion_compute_pending = False

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.kicker = Articulation(self.cfg.kicker_cfg)
        self.ball = RigidObject(self.cfg.ball_cfg)
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self._kicker_contact_sensor = ContactSensor(self.cfg.kicker_contact_sensor)
        self._ball_contact_sensor = ContactSensor(self.cfg.ball_contact_sensor)
        spawn_ground_plane(prim_path="/World/ground", cfg=self.cfg.ground_cfg)
        # Optional visual-only soccer field (grass + goals). No physics: the
        # ground plane above still drives ball/robot dynamics. Spawned globally
        # (not under env_0) so multi-env scenes don't stack overlapping fields.
        if SOCCER_FIELD_USD:
            field_cfg = sim_utils.UsdFileCfg(usd_path=SOCCER_FIELD_USD)
            field_cfg.func("/World/Field", field_cfg)
        # Explicitly clone env_0 to env_1..env_{N-1}. The upstream GoalkeeperEnv
        # (this env's scene base) does this explicit `cloner.replicate` even with
        # `replicate_physics=True`; dropping it (relying only on the scene's
        # auto-clone) left cloned envs without the kicker's referenced visual
        # USDs, so only one robot rendered per env. Restore the explicit clone so
        # both articulations (and their visual references) replicate to every env.
        src, dest = "/World/envs/env_0", "/World/envs/env_{}"
        pos = cloner.grid_transforms(
            self.scene.num_envs, self.scene.cfg.env_spacing, device=self.device
        )[0]
        plan = cloner.ClonePlan.from_env_0(src, dest, self.scene.num_envs, self.device, pos)
        cloner.replicate(plan, stage=self.scene.stage)
        self.scene.articulations["robot"] = self.robot
        self.scene.articulations["kicker"] = self.kicker
        self.scene.rigid_objects["soccer_ball"] = self.ball
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        self.scene.sensors["kicker_contact_sensor"] = self._kicker_contact_sensor
        self.scene.sensors["ball_contact_sensor"] = self._ball_contact_sensor
        # Isolate envs on CPU and GPU. Tight spacing + keeper at y=-5 stacked a
        # neighbor keeper on this env's kicker; physics contact then wrecks the
        # sidestep/kick even if you only watch env 0.
        self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _resolve_keeper_indices(self):
        self.keeper_dof_names = list(self.robot.joint_names)
        self.keeper_body_names = list(self.robot.body_names)
        order = []
        for name in G1_JOINT_NAMES:
            if name not in self.keeper_dof_names:
                raise RuntimeError(f"Keeper missing joint '{name}'")
            order.append(self.keeper_dof_names.index(name))
        self.keeper_joint_order = torch.tensor(order, device=self.device, dtype=torch.long)
        self.keeper_inv_joint_order = torch.argsort(self.keeper_joint_order)
        self.keeper_torso_index = self.keeper_body_names.index(self.cfg.torso_link)
        self.keeper_upper_body_index = self.keeper_body_names.index(self.cfg.upper_body_link)
        self.keeper_knee_indices = torch.tensor(
            [self.keeper_body_names.index(n) for n in self.cfg.knee_names], device=self.device, dtype=torch.long
        )
        hand_names = sorted([n for n in self.keeper_body_names if self.cfg.hand_name in n])
        if len(hand_names) < 2:
            hand_names = sorted([n for n in self.keeper_body_names if "wrist_yaw_link" in n or "rubber_hand" in n])
        self.keeper_hand_indices = torch.tensor(
            [self.keeper_body_names.index(n) for n in hand_names[:2]], device=self.device, dtype=torch.long
        )
        feet_names = sorted([n for n in self.keeper_body_names if self.cfg.contact_foot_name in n])
        self.keeper_contact_feet_indices = torch.tensor(
            [self.keeper_body_names.index(n) for n in feet_names], device=self.device, dtype=torch.long
        )
        self._feet_sensor_ids, _ = self._contact_sensor.find_sensors(
            [self.keeper_body_names[i] for i in self.keeper_contact_feet_indices.tolist()]
        )

    def _resolve_kicker_indices(self):
        self.kicker_dof_names = list(self.kicker.joint_names)
        self.kicker_body_names = list(self.kicker.body_names)
        self.kicker_pelvis_index = self.kicker_body_names.index("pelvis")
        self.kicker_torso_index = self.kicker_body_names.index("torso_link")

    def _init_buffers(self):
        n, d = self.num_envs, self.device
        self.gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=d).repeat(n, 1)
        self.keeper_actions = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        self.keeper_last_actions = torch.zeros_like(self.keeper_actions)
        self.keeper_torques = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        self.keeper_joint_pos_target = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        p_gains = torch.zeros(KICKER_NUM_JOINTS, device=d)
        d_gains = torch.zeros(KICKER_NUM_JOINTS, device=d)
        for i, name in enumerate(self.keeper_dof_names):
            p_gains[i] = stiffness_for_joint(name)
            d_gains[i] = damping_for_joint(name)
        self.keeper_p_gains, self.keeper_d_gains = p_gains, d_gains
        self.keeper_default_dof_pos = self.robot.data.default_joint_pos.torch.clone()
        self.keeper_default_dof_pos_gym = self.keeper_default_dof_pos[:, self.keeper_joint_order]
        # Symmetric standing pose (spawn / action=0). Used for inference reset so
        # both feet can sit on the ground. G1_INIT_JOINT_POS is an asymmetric
        # domain-rand squat: planting only the lower foot still leaves the other
        # foot in the air, which is why a plant-only fix looks unchanged.
        stand_default = torch.zeros(KICKER_NUM_JOINTS, device=d)
        for name, val in G1_DEFAULT_JOINT_POS.items():
            stand_default[self.keeper_dof_names.index(name)] = val
        self.keeper_default_standpos = stand_default.unsqueeze(0)
        stand_init = torch.zeros(KICKER_NUM_JOINTS, device=d)
        for i, lab_idx in enumerate(self.keeper_joint_order.tolist()):
            stand_init[lab_idx] = G1_INIT_JOINT_POS[i]
        self.keeper_standpos = stand_init.unsqueeze(0)
        self.keeper_init_dof_pos = self.keeper_default_dof_pos.clone()
        self.keeper_torque_limits = self.robot.data.joint_effort_limits.torch[0].clone()
        self.keeper_dof_vel_limits = self.robot.data.soft_joint_vel_limits.torch[0].clone()
        self.keeper_dof_pos_limits = self.robot.data.soft_joint_pos_limits.torch[0].clone()
        self.end_regions = torch.zeros(n, dtype=torch.long, device=d)
        self.end_target = torch.zeros(n, 3, device=d)
        self.dist = 5.0 * torch.ones(n, device=d)
        self.ball_vel = torch.zeros(n, device=d)
        self.stop_flag = torch.zeros(n, device=d)
        self.success_flag = torch.zeros(n, device=d)
        self.ball_last = torch.zeros(n, 3, device=d)
        self.catchstep = 50 * torch.ones(n, dtype=torch.int, device=d)
        self.startstep = 50
        self.vanish_step = torch.randint(0, 30, (n,), device=d)
        self.keeper_obs_history = torch.zeros(n, self.actor_obs_length, device=d)
        self.obs_buf = torch.zeros(n, self.actor_obs_length, device=d)
        self.privileged_obs_buf = torch.zeros(n, self.num_privileged_obs, device=d)
        self.base_quat = torch.zeros(n, 4, device=d)
        self.base_lin_vel = torch.zeros(n, 3, device=d)
        self.base_ang_vel = torch.zeros(n, 3, device=d)
        self.projected_gravity = torch.zeros(n, 3, device=d)
        self.torso_pos = torch.zeros(n, 3, device=d)
        self.kicker_actions = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        self.kicker_last_actions = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        self.kicker_default_dof_pos = self.kicker.data.default_joint_pos.torch.clone()
        scale_vec = torch.zeros(KICKER_NUM_JOINTS, device=d)
        for i, name in enumerate(self.kicker_dof_names):
            for pattern, val in self.cfg.kicker_action_scale.items():
                if re.match(pattern, name):
                    scale_vec[i] = val
                    break
        self.kicker_action_scale_vec = scale_vec
        self.ball_kicked = torch.zeros(n, dtype=torch.bool, device=d)
        # Steps since reset / clip resample. Compared with ``_keeper_lock_steps``.
        lock_s = float(self.cfg.keeper_lock_s)
        self._keeper_lock_steps = int(round(lock_s / float(self.step_dt))) if lock_s > 0.0 else 0
        self._keeper_active_steps = torch.zeros(n, dtype=torch.long, device=d)
        # Pose rewritten every physics substep while locked. Filled in ``_reset_keeper``.
        self._keeper_freeze_pose = torch.zeros(n, 7, device=d)
        self._keeper_freeze_pose[:, 3] = 1.0
        self._keeper_freeze_dof = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        self._keeper_zero_root_vel = torch.zeros(n, 6, device=d)
        self._keeper_zero_dof_vel = torch.zeros(n, KICKER_NUM_JOINTS, device=d)
        self._keeper_hold = None
        if self._keeper_lock_steps > 0:
            print(
                f"[INFO] KickVsGoalkeeperEnv: keeper root and joints frozen for {lock_s:.2f}s "
                f"({self._keeper_lock_steps} steps), then checkpoint policy"
            )
        # One-shot lateral align per kick (see ``_maybe_align_keeper``).
        self._keeper_aligned = torch.zeros(n, dtype=torch.bool, device=d)
        self._keeper_just_aligned = torch.zeros(n, dtype=torch.bool, device=d)
        # Phase-2 terminal event flags (set in _detect_terminal_events).
        # One-shot: True only on the first step the event is detected each episode
        # (episodes no longer early-terminate on goal/save/fall).
        self._goal_scored = torch.zeros(n, dtype=torch.bool, device=d)
        self._save_success = torch.zeros(n, dtype=torch.bool, device=d)
        self._goal_awarded = torch.zeros(n, dtype=torch.bool, device=d)
        self._save_awarded = torch.zeros(n, dtype=torch.bool, device=d)

    def _build_motion_command(self):
        from cosoccer.utils.motion_stub import build_motion_command
        self.motion_cmd = build_motion_command(
            self,
            self.cfg.motion_cfg,
            pre_strike_time_s=self.cfg.pre_strike_time_s,
        )
        # Match standalone soccer training: kick target at (0, -5). Keeper
        # stands on that same plane, 5 m from the kicker.
        self.motion_cmd.destination_center[0] = DESTINATION_CENTER_X
        self.motion_cmd.destination_center[1] = DESTINATION_CENTER_Y
        self._sync_episode_length_to_motions()

    def _sync_episode_length_to_motions(self):
        """Cap the episode at the longest kicker clip (one clip per episode)."""
        lengths = self.motion_cmd.motion.file_lengths
        max_frames = int(lengths.max().item()) if lengths.numel() else 1
        max_frames = max(max_frames, 1)
        # DirectRLEnv.max_episode_length is read-only; derive it from cfg.episode_length_s.
        # +1 step so timeout does not fire before the last clip frame is consumed.
        self.cfg.episode_length_s = float(max_frames + 1) * float(self.step_dt)
        print(
            f"[INFO] KickVsGoalkeeperEnv: episode_length_s={self.cfg.episode_length_s:.3f}s "
            f"({self.max_episode_length} steps, longest clip {max_frames} frames @ {self.step_dt}s)"
        )

    def _build_kick_tracker(self):
        self.kick_tracker = KickContactTracker(self, "_motion")

    def get_amp_observations(self):
        # AMP disabled in phase 2; return empty (num_envs, 0).
        return torch.zeros(self.num_envs, 0, device=self.device)

    def _lab_to_gym_dof(self, x):
        return x[..., self.keeper_joint_order]

    def _gym_to_lab_dof(self, x):
        return x[..., self.keeper_inv_joint_order]

    def _keeper_lock_mask(self):
        """Envs still inside the kinematic freeze. ``None`` if the lock is disabled."""
        if self._keeper_lock_steps <= 0:
            return None
        return self._keeper_active_steps < self._keeper_lock_steps

    def _pre_physics_step(self, actions):
        # Do not advance the motion clip here. Soccer's CommandManager.compute()
        # runs after physics; the policy must act on (state_k, command_k) from
        # the last post-physics compute / reset, then this step applies that
        # action. Incrementing first would feed (state_k, command_{k+1}).
        locked = self._keeper_lock_mask()
        hold = locked is not None and bool(locked.any().item())
        self._keeper_hold = locked if hold else None
        if hold:
            catchstep = self.catchstep.clone()
        self._refresh_keeper_state()
        if hold:
            # catchstep >= startstep zeros the actor ball position. Keep it
            # there so the visibility window starts when the body is released.
            self.catchstep[locked] = catchstep[locked]
        side = self.cfg.training_side
        if side is None:
            # Phase 1: both sides driven by injected inference policies.
            kicker_act = self._policy_action(self.kicker_policy, self._build_kicker_obs())
            keeper_act = self._policy_action(self.keeper_policy, self._build_keeper_obs())
        elif side == "kicker":
            kicker_act = actions
            keeper_obs = self._build_keeper_obs()
            keeper_act = self._policy_action(self._frozen_policy("keeper"), keeper_obs)
        else:  # "keeper"
            keeper_act = actions
            kicker_obs = self._build_kicker_obs()
            kicker_act = self._policy_action(self._frozen_policy("kicker"), kicker_obs)
        if hold:
            keeper_act = keeper_act.clone()
            keeper_act[locked] = 0.0
        self._apply_kicker_action(kicker_act)
        self._apply_keeper_action(keeper_act)
        if self._keeper_lock_steps > 0:
            self._keeper_active_steps += 1

    def _apply_action(self):
        # Soccer re-applies joint targets every physics substep. Holding them
        # only in _pre_physics_step can drop implicit-PD commands across the
        # 4x decimation loop.
        self.kicker.set_joint_position_target(
            self.kicker_default_dof_pos + self.kicker_actions * self.kicker_action_scale_vec
        )
        hold = self._keeper_hold
        if hold is not None:
            ids = hold.nonzero(as_tuple=False).flatten()
            # Snap root and joints back to the planted stand and clear every
            # velocity so this substep adds no displacement.
            self.robot.write_root_pose_to_sim_index(
                root_pose=self._keeper_freeze_pose[ids], env_ids=ids
            )
            self.robot.write_root_velocity_to_sim_index(
                root_velocity=self._keeper_zero_root_vel[ids], env_ids=ids
            )
            self.robot.write_joint_position_to_sim_index(
                position=self._keeper_freeze_dof[ids], env_ids=ids
            )
            self.robot.write_joint_velocity_to_sim_index(
                velocity=self._keeper_zero_dof_vel[ids], env_ids=ids
            )
            torques = self.keeper_torques.clone()
            torques[hold] = 0.0
            self.robot.set_joint_effort_target_index(target=torques)
        else:
            self.robot.set_joint_effort_target_index(target=self.keeper_torques)

    def _frozen_policy(self, side):
        opp = self.cfg.opponent_policy or {}
        return opp.get(side)

    @staticmethod
    def _policy_action(policy, obs):
        if policy is None:
            return torch.zeros(obs.shape[0], KICKER_NUM_JOINTS, device=obs.device)
        with torch.inference_mode():
            act = policy(obs)
        if act.dim() == 1:
            act = act.unsqueeze(0)
        if act.shape[-1] != KICKER_NUM_JOINTS:
            act = act[..., :KICKER_NUM_JOINTS]
        return act

    def _detect_kick_contact(self):
        """Read ball/foot contacts from the physics step that just ran."""
        self.kick_tracker.begin_step(self.motion_cmd)
        event = self.kick_tracker.detect(
            self.motion_cmd,
            ball_sensor_name="ball_contact_sensor",
            horizontal_force_threshold=self.cfg.kick_horizontal_force_threshold,
        )
        if torch.any(event.new_contact):
            self.ball_kicked[event.new_contact] = True

    def _maybe_align_keeper(self) -> None:
        """Slide the keeper onto this kick's predicted crossing of the goal plane.

        Horizontal flight is taken as uniform: from the current ball position and
        velocity, the env-local x where the ball reaches ``y = KEEPER_OFFSET_Y``.
        Applied once per kick, while the ball is still well in front, so the
        frozen keeper policy has the rest of the flight to save. Height is left
        to the policy; only the lateral standing position is corrected.
        """
        if not self.cfg.align_keeper_to_trajectory or self.cfg.training_side is not None:
            return
        pending = self.ball_kicked & (~self._keeper_aligned)
        if not torch.any(pending):
            return

        origins = self.scene.env_origins
        ball_pos = self.ball.data.root_pos_w.torch - origins
        ball_vel = self.ball.data.root_lin_vel_w.torch
        vy = ball_vel[:, 1]
        # Negative dy: ball is still on the +Y side of the keeper.
        dy = KEEPER_OFFSET_Y - ball_pos[:, 1]
        valid = pending & (vy < -0.5) & (dy < -1.5)
        if not torch.any(valid):
            return
        t = dy[valid] / vy[valid]
        ok = (t > 0.05) & (t < 3.0)
        if not torch.any(ok):
            return
        ids = valid.nonzero(as_tuple=False).flatten()[ok]
        t = t[ok]
        cross_x = ball_pos[ids, 0] + ball_vel[ids, 0] * t
        # Observed crossings sit in about [-0.3, 3.0]; keep a missed extrapolation
        # from walking the keeper into a neighbor (env spacing is 20 m).
        cross_x = torch.clamp(cross_x, -2.0, 4.0)

        root_pos = self.robot.data.root_pos_w.torch[ids].clone()
        root_quat = self.robot.data.root_quat_w.torch[ids].clone()
        root_pos[:, 0] = origins[ids, 0] + cross_x
        root_pos[:, 1] = origins[ids, 1] + KEEPER_OFFSET_Y
        root_pose = torch.cat([root_pos, root_quat], dim=-1)
        root_pose = self._plant_root_from_feet(ids, root_pose)
        root_vel = torch.zeros(ids.numel(), 6, device=self.device)
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)
        self._keeper_aligned[ids] = True
        self._keeper_just_aligned[ids] = True
        if (ids == 0).any():
            x0 = cross_x[ids == 0][0].item()
            print(f"[INFO] env 0 keeper shifted onto trajectory crossing x={x0:.2f} m")

    def _advance_motion_command(self):
        """Advance the kicker clip after physics (ManagerBasedRLEnv order)."""
        self.motion_cmd.compute(self.dt)
        self._handle_motion_clip_resample()

    def _handle_motion_clip_resample(self):
        """Clear per-clip kick/goal flags when MotionCommand rolls to a new npz.

        Matches soccer training: LSTM and keeper state persist across clip
        boundaries within the same episode; only kicker pose + ball are resampled.
        A non-zero keeper lock restarts the stand-pose hold and the checkpoint's
        reaction clock, so the next clip begins the same way as an episode reset.
        """
        flags = getattr(self, "_motion_motion_resampled", None)
        if flags is None or not torch.any(flags):
            return
        ids = flags.nonzero(as_tuple=False).flatten()
        self.ball_kicked[ids] = False
        self._keeper_active_steps[ids] = 0
        if self._keeper_lock_steps > 0:
            self._reset_keeper(ids)
            self.catchstep[ids] = self.startstep
            self.keeper_obs_history[ids] = 0.0
            self.ball_last[ids] = 0.0
            self.end_target[ids] = 0.0
            self.dist[ids] = 5.0
            self.keeper_actions[ids] = 0.0
            self.keeper_last_actions[ids] = 0.0
        self._keeper_aligned[ids] = False
        self._keeper_just_aligned[ids] = False
        self._goal_scored[ids] = False
        self._save_success[ids] = False
        self._goal_awarded[ids] = False
        self._save_awarded[ids] = False

    def _apply_kicker_action(self, kicker_act):
        self.kicker_last_actions[:] = self.kicker_actions
        self.kicker_actions[:] = kicker_act
        target = self.kicker_default_dof_pos + kicker_act * self.kicker_action_scale_vec
        self.kicker.set_joint_position_target(target)

    def _apply_keeper_action(self, keeper_act):
        self.keeper_last_actions[:] = self.keeper_actions
        self.keeper_actions[:] = keeper_act
        self._compute_keeper_torques(self._gym_to_lab_dof(keeper_act))
        self.robot.set_joint_effort_target_index(target=self.keeper_torques)

    def _compute_keeper_torques(self, actions):
        actions_scaled = actions * self.cfg.action_scale_keeper
        self.keeper_joint_pos_target = self.keeper_default_dof_pos + actions_scaled
        dof_pos = self.robot.data.joint_pos.torch
        dof_vel = self.robot.data.joint_vel.torch
        torques = (
            self.keeper_p_gains * (self.keeper_joint_pos_target - dof_pos)
            - self.keeper_d_gains * dof_vel
        )
        self.keeper_torques = torch.clip(torques, -self.keeper_torque_limits, self.keeper_torque_limits)

    def _refresh_keeper_state(self):
        body_quat = self.robot.data.body_quat_w.torch
        body_lin_vel = self.robot.data.body_lin_vel_w.torch
        body_ang_vel = self.robot.data.body_ang_vel_w.torch
        body_pos = self.robot.data.body_pos_w.torch
        ub_quat = body_quat[:, self.keeper_upper_body_index]
        self.base_quat[:] = self.robot.data.root_quat_w.torch
        self.base_lin_vel[:] = quat_apply_inverse(ub_quat, body_lin_vel[:, self.keeper_upper_body_index])
        self.base_ang_vel[:] = quat_apply_inverse(ub_quat, body_ang_vel[:, self.keeper_upper_body_index])
        self.projected_gravity[:] = quat_apply_inverse(ub_quat, self.gravity_vec)
        self.torso_pos[:] = body_pos[:, self.keeper_torso_index]
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        ball_local = quat_apply_inverse(self.base_quat, ball_pos - self.torso_pos)
        ball_local_vel = quat_apply_inverse(self.base_quat, ball_lin_vel)
        approach = (ball_local[:, 0] > 0.1) & (ball_local[:, 0] < 3.0) & (ball_local_vel[:, 0] < 0.0)
        approach_ids = approach.nonzero(as_tuple=False).flatten()
        if approach_ids.numel() > 0:
            self.end_target[approach_ids] = ball_pos[approach_ids].clone()
        hand_pos = body_pos[:, self.keeper_hand_indices]
        self.dist[:] = torch.norm(self.end_target - hand_pos[:, 0], dim=1)
        self.catchstep -= 1

    def _build_keeper_obs(self):
        # Matches GoalkeeperEnv._get_observations: full current_obs is 110-D;
        # the ACTOR obs is the first 96 dims, with a `flying` mask applied to
        # the leading num_ballobs(3) ball-position dims. History = 96 x 10.
        dof_pos = self._lab_to_gym_dof(self.robot.data.joint_pos.torch)
        dof_vel = self._lab_to_gym_dof(self.robot.data.joint_vel.torch)
        ball_pos = self.ball.data.root_pos_w.torch
        ball_lin_vel = self.ball.data.root_lin_vel_w.torch
        body_pos = self.robot.data.body_pos_w.torch
        hand_pos = body_pos[:, self.keeper_hand_indices]
        initial_vanish = (self.catchstep < self.startstep).view(-1, 1)
        end_target_local = quat_apply_inverse(self.base_quat, ball_pos - self.torso_pos) * initial_vanish
        flying = (
            (end_target_local[:, 0] > 0.05)
            & (end_target_local[:, 0] < 3.4)
            & (end_target_local[:, 1] > -2.0)
            & (end_target_local[:, 1] < 2.0)
            & (end_target_local[:, 2] < 1.8)
            & (self.catchstep > 0)
            & ((end_target_local[:, 0] < self.ball_last[:, 0]) | (self.ball_last[:, 0] == 0.0))
        ).view(-1, 1)
        self.ball_last = end_target_local.clone()
        # Full 113-D current obs (critic). Matches goalkeeper.pt critic dim
        # (KEEPER_PRIVILEGED_OBS); see kick_vs_gk_env_cfg for the breakdown.
        current_obs = torch.cat(
            [
                end_target_local,
                self.base_ang_vel * self.cfg.ang_vel_obs_scale,
                self.projected_gravity,
                (dof_pos - self.keeper_default_dof_pos_gym) * self.cfg.dof_pos_obs_scale,
                dof_vel * self.cfg.dof_vel_obs_scale,
                self.keeper_actions,
                self.base_lin_vel * self.cfg.lin_vel_obs_scale,
                self.end_regions.unsqueeze(-1).float() / 3.0,
                quat_apply_inverse(self.base_quat, self.end_target - self.torso_pos),
                quat_apply_inverse(self.base_quat, ball_lin_vel) * self.cfg.ball_vel_obs_scale,
                quat_apply_inverse(self.base_quat, hand_pos[:, 1] - self.torso_pos),
                quat_apply_inverse(self.base_quat, hand_pos[:, 0] - self.torso_pos),
                self.dist.view(-1, 1),
            ],
            dim=-1,
        )
        current_actor_obs = current_obs[:, : self.num_one_step_obs].clone()
        if self.cfg.add_noise:
            current_actor_obs = current_actor_obs + (2 * torch.rand_like(current_actor_obs) - 1) * 0.0
        current_actor_obs[:, : self.num_ballobs] *= flying
        self.keeper_obs_history = torch.cat(
            [self.keeper_obs_history[:, self.num_one_step_obs:], current_actor_obs], dim=-1
        )
        # The pre-shift history still says the ball is wide of the keeper.
        # Repeat the post-shift observation so the policy reacts to the new line.
        if torch.any(self._keeper_just_aligned):
            ids = self._keeper_just_aligned.nonzero(as_tuple=False).flatten()
            self.keeper_obs_history[ids] = current_actor_obs[ids].repeat(1, self.actor_history_length)
            self._keeper_just_aligned[ids] = False
        clip = self.cfg.clip_observations
        policy_obs = torch.clip(self.keeper_obs_history, -clip, clip)
        critic_obs = torch.clip(current_obs, -clip, clip)
        self.obs_buf[:] = policy_obs
        self.privileged_obs_buf[:] = critic_obs
        return policy_obs

    def _build_kicker_obs(self):
        # Order MUST match soccer PolicyCfg + _apply_soccer_obs:
        # [command(58), projected_gravity(3), motion_ref_ang_vel(3), base_ang_vel(3),
        #  joint_pos_rel(29), joint_vel(29), actions(29), target_point_pos(3),
        #  target_destination_pos_local(3)]
        cmd = self.motion_cmd.command  # (n,58) joint_pos+joint_vel from motion (raw)
        root_quat = self.kicker.data.root_quat_w.torch
        root_ang_vel = self.kicker.data.root_ang_vel_w.torch
        projected_gravity = quat_apply_inverse(root_quat, self.gravity_vec)
        # motion_ref_ang_vel: motion anchor ang vel in WORLD frame (raw, no base transform).
        motion_ref_ang_vel = self.motion_cmd.anchor_ang_vel_w
        base_ang_vel = quat_apply_inverse(root_quat, root_ang_vel)
        joint_pos_rel = self.kicker.data.joint_pos.torch - self.kicker_default_dof_pos
        joint_vel = self.kicker.data.joint_vel.torch
        # ``actions`` term must be the most-recently applied kicker action (= the
        # action applied in the previous step), matching soccer's
        # ``mdp.last_action`` which returns ``action_manager.action`` (the action
        # just processed/applied). At the time this obs is built (inside
        # ``_pre_physics_step``, BEFORE ``_apply_kicker_action`` runs this step),
        # ``self.kicker_actions`` still holds the previous step's action. Using
        # ``kicker_last_actions`` here would lag by an extra step (action_{t-2})
        # and degrade the recurrent policy.
        actions = self.kicker_actions
        # target_point_pos / target_destination_pos_local use the KICKER PELVIS frame.
        pelvis_idx = self.kicker_pelvis_index
        pelvis_pos_w = self.kicker.data.body_pos_w.torch[:, pelvis_idx]
        pelvis_quat_w = self.kicker.data.body_quat_w.torch[:, pelvis_idx]
        env_origins = self.scene.env_origins
        target_world = self.motion_cmd.target_point_pos + env_origins
        target_point_base = quat_apply(quat_inv(pelvis_quat_w), target_world - pelvis_pos_w)
        dest_world = self.motion_cmd.target_destination_pos + env_origins
        dest_local = quat_apply(quat_inv(pelvis_quat_w), dest_world - pelvis_pos_w)
        obs = torch.cat(
            [
                cmd,
                projected_gravity,
                motion_ref_ang_vel,
                base_ang_vel,
                joint_pos_rel,
                joint_vel,
                actions,
                target_point_base,
                dest_local,
            ],
            dim=-1,
        )
        return obs

    def _get_observations(self):
        # DirectRLEnv.step: physics → dones/reset → here. Advance the clip now
        # so the returned obs (and the next _pre_physics_step) see command_{k+1}
        # with state_{k+1}, matching soccer. env.reset() skips dones, so the
        # flag stays False and the first obs stays (state_0, command_0).
        if self._motion_compute_pending:
            self._advance_motion_command()
            self._motion_compute_pending = False
        side = self.cfg.training_side
        if side == "keeper":
            return {"policy": self._build_keeper_obs()}
        return {"policy": self._build_kicker_obs()}

    def get_observations(self):
        # Tensor-returning variant for the HIMOnPolicyRunner (keeper) path.
        # `_get_observations` (called by reset/step) already populates the
        # learning-side obs buffer; return it directly to avoid recomputation.
        side = self.cfg.training_side
        if side == "keeper":
            return self.obs_buf
        return self._build_kicker_obs()

    def get_privileged_observations(self):
        side = self.cfg.training_side
        if side == "keeper":
            return self.privileged_obs_buf
        return torch.zeros(self.num_envs, 0, device=self.device)

    def _get_rewards(self):
        side = self.cfg.training_side
        if side is None:
            return torch.zeros(self.num_envs, device=self.device)
        # Compute terminal events first (done in _get_dones, called before this).
        from .rewards_train import compute_training_reward
        return compute_training_reward(self, side)

    def _get_dones(self):
        # Goal/save still mark the step for rewards, but do not end the episode.
        # Falls do not terminate. Shorter clips resample mid-episode (kicker/ball
        # only; LSTM kept). Episode ends when the longest clip duration elapses.
        # Contacts are from the physics that just ran; motion.compute waits until
        # after reset (see _get_observations).
        self._detect_kick_contact()
        self._maybe_align_keeper()
        self._motion_compute_pending = True
        self._detect_terminal_events()
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        timed_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, timed_out

    def _detect_terminal_events(self):
        # Env-local ball; goal is behind the keeper along -Y (y < goal_line_y).
        origins = self.scene.env_origins
        ball_pos = self.ball.data.root_pos_w.torch
        ball_vel = self.ball.data.root_lin_vel_w.torch
        ball_speed = torch.norm(ball_vel, dim=-1)
        ball_local = ball_pos - origins
        past_goal = (
            (ball_local[:, 1] < self.cfg.goal_line_y)
            & (ball_local[:, 0].abs() < 0.5 * self.cfg.goal_width)
            & (ball_pos[:, 2] < self.cfg.goal_height)
        )
        # Save: kicked ball slowed within 1 m of the keeper and did not cross the line.
        near_keeper = (ball_local[:, 1] - KEEPER_OFFSET_Y).abs() < 1.0
        ball_slow = ball_speed < 1.0
        goal_now = past_goal & self.ball_kicked
        save_now = self.ball_kicked & near_keeper & ball_slow & (~past_goal)
        # Edge-trigger so fixed-length episodes do not re-award every step.
        self._goal_scored = goal_now & (~self._goal_awarded)
        self._save_success = save_now & (~self._save_awarded)
        self._goal_awarded |= goal_now
        self._save_awarded |= save_now

    def _reset_idx(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).view(-1)
        if len(env_ids) == 0:
            return
        # Scene spawn defaults, episode buffers, render-context reset.
        super()._reset_idx(env_ids)
        # Keeper reset (dofs + root).
        self._reset_keeper(env_ids)
        # Motion command reset: resamples motion, writes kicker joint/root
        # state and places the ball near the kicker foot.
        self.motion_cmd.reset(env_ids)
        self.ball_kicked[env_ids] = False
        self._keeper_active_steps[env_ids] = 0
        self._keeper_aligned[env_ids] = False
        self._keeper_just_aligned[env_ids] = False
        self._goal_scored[env_ids] = False
        self._save_success[env_ids] = False
        self._goal_awarded[env_ids] = False
        self._save_awarded[env_ids] = False
        self.keeper_actions[env_ids] = 0.0
        self.keeper_last_actions[env_ids] = 0.0
        self.keeper_torques[env_ids] = 0.0
        self.kicker_actions[env_ids] = 0.0
        self.kicker_last_actions[env_ids] = 0.0
        self.keeper_obs_history[env_ids] = 0.0
        self.ball_last[env_ids] = 0.0
        self.end_target[env_ids] = 0.0
        self.dist[env_ids] = 5.0
        self.catchstep[env_ids] = self.startstep
        self.vanish_step[env_ids] = torch.randint(0, 30, (len(env_ids),), device=self.device)
        self.episode_length_buf[env_ids] = 0
        # Reset frozen opponent's recurrent hidden state (if any).
        opp = self.cfg.opponent_policy or {}
        for side_name, pol in opp.items():
            if hasattr(pol, "reset"):
                pol.reset(env_ids)

    def _reset_keeper(self, env_ids):
        n = len(env_ids)
        if self.cfg.randomize_initial_joint_pos:
            dof_pos = self.keeper_standpos.expand(n, -1).clone()
        else:
            # Symmetric stand matching PD default (action=0). Both feet at similar z.
            dof_pos = self.keeper_default_standpos.expand(n, -1).clone()
        dof_vel = torch.zeros(n, KICKER_NUM_JOINTS, device=self.device)
        self.robot.write_joint_position_to_sim_index(position=dof_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=dof_vel, env_ids=env_ids)
        root_pos = self.scene.env_origins[env_ids].clone()
        root_pos[:, 0] += KEEPER_OFFSET_X
        root_pos[:, 1] += KEEPER_OFFSET_Y
        root_pos[:, 2] = KEEPER_ROOT_Z
        root_quat = torch.zeros(n, 4, device=self.device)
        root_quat[:, 2] = math.sin(0.5 * KEEPER_YAW)
        root_quat[:, 3] = math.cos(0.5 * KEEPER_YAW)  # xyzw: +90 deg yaw -> faces +Y
        root_pose = torch.cat([root_pos, root_quat], dim=-1)
        # Plant after FK refresh so the sole z is from the pose we just wrote,
        # not a stale spawn buffer (that made the previous plant a no-op).
        root_pose = self._plant_root_from_feet(env_ids, root_pose)
        root_vel = torch.zeros(n, 6, device=self.device)
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self._keeper_freeze_pose[env_ids] = root_pose
        self._keeper_freeze_dof[env_ids] = dof_pos

    def _plant_root_from_feet(self, env_ids: torch.Tensor, root_pose: torch.Tensor) -> torch.Tensor:
        """Shift root z so the lower foot sole sits on the env ground."""
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        # PhysX link transforms are not guaranteed fresh until kinematics run.
        self.scene.write_data_to_sim()
        self.sim.forward()
        foot_pos = self.robot.data.body_pos_w.torch[env_ids][:, self.keeper_contact_feet_indices]
        foot_quat = self.robot.data.body_quat_w.torch[env_ids][:, self.keeper_contact_feet_indices]
        # Sole point ≈ ankle frame origin + local (0, 0, -sole_offset).
        sole_offset = torch.tensor(
            [0.0, 0.0, -G1_FOOT_SOLE_OFFSET_Z], device=self.device, dtype=foot_pos.dtype
        ).view(1, 1, 3)
        sole_pos = foot_pos + quat_apply(
            foot_quat.reshape(-1, 4), sole_offset.expand_as(foot_pos).reshape(-1, 3)
        ).view(foot_pos.shape)
        lowest_sole_z = sole_pos[:, :, 2].amin(dim=1)
        ground_z = self.scene.env_origins[env_ids, 2]
        root_pose = root_pose.clone()
        root_pose[:, 2] = root_pose[:, 2] - (lowest_sole_z - ground_z)
        return root_pose
