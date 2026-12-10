"""Configuration for Isaac-KickVsGoalkeeper-Direct-v0.

Combines the HumanoidSoccer kicker (main.urdf, implicit PD, motion-anchored)
and the Humanoid-Goalkeeper keeper (g1_29.urdf, explicit PD torques) into one
DirectRLEnv sharing a single ball (r=0.11 m, m=0.1 kg).
"""

from __future__ import annotations

import math
from dataclasses import field
from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg
from isaaclab.utils.configclass import configclass

# Keeper-side assets + helpers (from the installed `goalkeeper` package).
from goalkeeper.assets import (
    G1_FOOT_SOLE_OFFSET_Z,
    G1_INIT_JOINT_POS,
    G1_INIT_ROOT_Z,
    G1_JOINT_NAMES,
    damping_for_joint,
    stiffness_for_joint,
)
from goalkeeper.assets.g1_cfg import G1_GOALKEEPER_CFG

# Kicker-side assets (from the installed `soccer` package).
from soccer.assets import ASSET_DIR as SOCCER_ASSET_DIR
from soccer.robots.g1 import G1_ACTION_SCALE, G1_CYLINDER_CFG
from soccer.tasks.tracking.mdp.commands_multi_motion_soccer import MotionCommandCfg

SOCCER_BALL_RADIUS = 0.11
SOCCER_BALL_MASS = 0.4  # matches soccer.usda (HumanoidSoccer training mass)
# Soccer ball visual asset. Default points to the upstream HumanoidSoccer
# plain blue sphere. Override with SOCCER_BALL_USD env var (absolute path)
# to swap in a nicer-looking ball, e.g. assets/soccer_ball.usdz in this repo.
import os as _os
SOCCER_BALL_USD = _os.environ.get(
    "SOCCER_BALL_USD",
    f"{SOCCER_ASSET_DIR}/soccer/soccer.usda",
)

# Optional VISUAL-ONLY soccer field (grass + goals). Empty string => disabled.
# The field adds no physics; the GroundPlaneCfg ground still drives ball/robot
# dynamics. Spawned globally at /World/Field (not per-env) so multi-env scenes
# don't get overlapping 20 m fields. Tune scale/offset in
# scripts/build_soccer_field_asset.py then rerun it.
SOCCER_FIELD_USD = _os.environ.get("SOCCER_FIELD_USD", "")

# HumanoidSoccer motions are recorded facing -Y; MotionCommand aims at
# destination_center. Keep soccer's standalone default (0, -5) so kicker
# targeting matches training. Place the keeper on that same plane so the
# kicker-keeper start distance is 5 m.
# Humanoid-Goalkeeper trains with the keeper facing +X and the ball approaching
# from local +X. Yaw +90 deg maps keeper-local +X onto world +Y (the kick axis).
DESTINATION_CENTER_X = 0.0
DESTINATION_CENTER_Y = -5.0
# Sidestep offset: from logs/kicked_balls.pt (54 trajectories), linearly
# interpolating each ball path to the keeper plane y = KEEPER_OFFSET_Y gives
# the env-local X where the ball crosses that plane:
#   min=-0.25  max=2.90  mean=1.08  median=0.78  std=0.71
# (9 trajectories stop short of y=-8 at ball-speed < 0.5 m/s, with X 1.12-1.58.)
# The spread is large, so no single static offset catches every ball; the
# keeper must still dive. The median (0.78) is the L1-optimal static placement
# -- the typical ball passes right through the keeper, and the rest split
# evenly to either side, minimizing the typical dive distance. Mean (1.08)
# is pulled up by a few far-right outliers (max 2.90), so it over-shifts.
KEEPER_OFFSET_X = 1.0
KEEPER_OFFSET_Y = -11.5
KEEPER_YAW = math.pi / 2  # +90 deg about z -> faces +Y
KICKER_ROOT_Z = 0.76  # matches G1_CYLINDER_CFG init_state pos z


def keeper_yaw_xyzw() -> tuple[float, float, float, float]:
    """Identity-xyzw rotated by ``KEEPER_YAW`` about z."""
    half = 0.5 * KEEPER_YAW
    return (0.0, 0.0, math.sin(half), math.cos(half))

# Body names the MotionCommand tracks (matches G1FlatEnvCfg.commands.motion.body_names).
KICKER_MOTION_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]
KICKER_MOTION_ANCHOR_BODY = "torso_link"

# Kicker obs layout (order MUST match soccer PolicyCfg + _apply_soccer_obs):
#   [command(58), projected_gravity(3), motion_ref_ang_vel(3), base_ang_vel(3),
#    joint_pos(29), joint_vel(29), actions(29), target_point_pos(3),
#    target_destination_pos_local(3)]
KICKER_NUM_JOINTS = 29
KICKER_COMMAND_DIM = 2 * KICKER_NUM_JOINTS  # joint_pos + joint_vel from motion
KICKER_OBS_DIM = (
    KICKER_COMMAND_DIM + 3 + 3 + 3 + KICKER_NUM_JOINTS + KICKER_NUM_JOINTS
    + KICKER_NUM_JOINTS + 3 + 3
)  # 160

# Keeper obs layout (matches GoalkeeperEnvCfg): 96 one-step x 10 history = 960.
KEEPER_NUM_JOINTS = 29
KEEPER_ONE_STEP_OBS = 6 + 3 + 29 * 2 + 29  # 96
KEEPER_HISTORY = 10
KEEPER_OBS_DIM = KEEPER_ONE_STEP_OBS * KEEPER_HISTORY  # 960
KEEPER_PRIVILEGED_OBS = 113  # matches goalkeeper.pt critic.0.weight (512,113); see _build_keeper_obs concat (3+3+3+29+29+29+3+1+3+3+3+3+1).
KEEPER_OBS_DIM = KEEPER_ONE_STEP_OBS * KEEPER_HISTORY  # 960


def _make_kicker_cfg() -> ArticulationCfg:
    """Kicker G1 from soccer's main.urdf, at the env origin.

    Matches ``G1_CYLINDER_CFG`` spawn (root z=0.76, identity quat). Episode
    reset then writes the kicker root/joints from the motion clip via
    ``MotionCommand._resample_command`` (clips face -Y, not +X).

    ``main.urdf`` references its visual STL meshes via ``package://unitree_description/...``
    URIs. The upstream ``G1_CYLINDER_CFG`` does not register a ROS package path for
    ``unitree_description`` (and there is no ``package.xml``), so the URDF->USD
    converter fails to resolve the STLs and falls back to the collision-shape
    cylinders, which it tags ``purpose="guide"`` (invisible in the viewport). The
    result is a kicker with no visible geometry -- i.e. only the keeper renders,
    which is exactly the "one robot per env" symptom. Register the package path
    so the STL visuals load and the kicker renders.
    """
    cfg = G1_CYLINDER_CFG.replace(prim_path="/World/envs/env_.*/Kicker")
    cfg.init_state.pos = (0.0, 0.0, KICKER_ROOT_Z)
    cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # xyzw identity -- facing +x
    # Resolve package://unitree_description/... mesh URIs to the soccer asset dir.
    cfg.spawn.ros_package_paths = [
        {"name": "unitree_description", "path": f"{SOCCER_ASSET_DIR}/unitree_description"}
    ]
    return cfg


def _make_keeper_cfg() -> ArticulationCfg:
    """Keeper G1 from g1_29.urdf, at soccer's kick destination, facing +Y.

    Native GoalkeeperEnv pose is (0, 0, G1_INIT_ROOT_Z) facing +X. Here that
    pose is rigidly mapped onto the soccer kick axis: translate to (0, -5)
    and yaw +90 deg so the ball still approaches from keeper-local +X.
    """
    cfg = G1_GOALKEEPER_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    cfg.init_state.pos = (KEEPER_OFFSET_X, KEEPER_OFFSET_Y, G1_INIT_ROOT_Z)
    cfg.init_state.rot = keeper_yaw_xyzw()
    return cfg


def _make_ball_cfg() -> RigidObjectCfg:
    """Shared soccer ball (r=0.11 m, m=0.4 kg) using soccer's USD asset.

    Spawn matches HumanoidSoccer ``_apply_soccer_scene`` (env origin, on the
    ground). ``MotionCommand`` then places it at the kicking-foot contact.
    Mass matches the USD default used in standalone soccer training.

    Set SOCCER_BALL_SCALE env var to uniformly scale a custom ball asset so
    its rendered radius matches SOCCER_BALL_RADIUS (e.g. if the downloaded
    model has radius 1m, set SOCCER_BALL_SCALE=0.11).
    """
    import os as _os
    _scale = float(_os.environ.get("SOCCER_BALL_SCALE", "1.0"))
    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/SoccerBall",
        spawn=sim_utils.UsdFileCfg(
            usd_path=SOCCER_BALL_USD,
            scale=(_scale, _scale, _scale),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=SOCCER_BALL_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, SOCCER_BALL_RADIUS),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )


def _make_motion_cmd_cfg(motion_files: list[str]) -> MotionCommandCfg:
    """MotionCommandCfg pointing at the kicker articulation.

    Mirrors the upstream HumanoidSoccer config exactly:
    ``G1FlatEnvCfg.CommandsCfg.motion`` (pose/velocity/joint-position noise) plus
    ``G1FlatProximityEnvCfg`` additions (curve_offset_range, ball_forward_offset).
    The kicker root/joints and the ball are placed by ``MotionCommand._resample_command``
    using these ranges, so reproducing them here keeps the kicker/ball placement
    identical to the original project.
    """
    cfg = MotionCommandCfg(
        asset_name="kicker",
        motion_files=motion_files,
        anchor_body_name=KICKER_MOTION_ANCHOR_BODY,
        body_names=list(KICKER_MOTION_BODY_NAMES),
        sampling_strategy="uniform",
        debug_vis=False,
    )
    # --- G1FlatEnvCfg.CommandsCfg.motion (TrackingEnvCfg.CommandsCfg) ---
    cfg.pose_range = {
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.05),
        "z": (-0.01, 0.01),
        "roll": (-0.1, 0.1),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.2, 0.2),
    }
    cfg.velocity_range = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.2, 0.2),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-0.78, 0.78),
    }
    cfg.joint_position_range = (-0.1, 0.1)
    # --- G1FlatProximityEnvCfg kick geometry ---
    cfg.curve_offset_range = {
        "radius": (-0.25, 0.25),
        "arc_angle": math.pi / 9,
        "height": SOCCER_BALL_RADIUS,
    }
    cfg.ball_forward_offset = 0.15  # matches G1FlatProximityEnvCfg / soccer training
    # Large resampling time so mid-episode resample is driven only by motion end.
    cfg.resampling_time_range = (1.0e9, 1.0e9)
    return cfg


@configclass
class KickVsGoalkeeperEnvCfg(DirectRLEnvCfg):
    """Combined kick-vs-goalkeeper DirectRLEnv config."""

    # --- timing (both sides run at 50 Hz) ---
    decimation = 4
    # Overwritten in KickVsGoalkeeperEnv._sync_episode_length_to_motions() from the
    # longest loaded kicker .npz (one episode ≈ one clip).
    episode_length_s = 10.0
    # Temporary: None = start from motion frame 0 (matches soccer training / LSTM).
    # Set e.g. (0.5, 1.5) to resume strike-relative sampling for training efficiency.
    pre_strike_time_s: tuple[float, float] | None = None

    # --- spaces (Phase 1: placeholder single-agent; dual policy managed internally) ---
    # action_space/observation_space are set in __post_init__ to the kicker side
    # because the env is single-agent-style; the keeper action is produced by the
    # injected keeper policy inside _pre_physics_step.
    action_space = 1  # placeholder; real actions come from the two policies
    observation_space = KICKER_OBS_DIM
    num_privileged_obs = 0

    # --- simulation ---
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 200.0, render_interval=decimation)

    # --- scene ---
    # Keepers sit 5 m behind kickers. Spacing of 5 m on a 2x2 grid would place
    # one env's keeper on another env's kicker (the sidestep/kick then looks wrong).
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4, env_spacing=20.0, replicate_physics=True
    )

    # --- assets ---
    robot_cfg: ArticulationCfg = field(default_factory=_make_keeper_cfg)
    kicker_cfg: ArticulationCfg = field(default_factory=_make_kicker_cfg)
    ball_cfg: RigidObjectCfg = field(default_factory=_make_ball_cfg)
    ground_cfg: GroundPlaneCfg = GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.8,  # matches HumanoidSoccer terrain
        )
    )

    # --- contact sensors ---
    # Keeper feet (reuses goalkeeper_env termination/reward logic).
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*ankle_roll_link",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )
    # Kicker feet + ball, used by KickContactTracker.
    kicker_contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Kicker/.*ankle_roll_link",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )
    ball_contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/SoccerBall",
        history_length=3,
        update_period=0.005,
        track_air_time=False,
        force_threshold=0.0,
    )

    # --- motion command (kicker reference motion) ---
    # motion_files is filled by the play script from --motion_path.
    motion_cfg: MotionCommandCfg = field(
        default_factory=lambda: _make_motion_cmd_cfg([])
    )

    # --- keeper-side control / obs (mirrors GoalkeeperEnvCfg) ---
    action_scale_keeper = 0.25
    clip_actions = 100.0
    clip_observations = 100.0

    upper_body_link = "pelvis"
    torso_link = "torso_link"
    contact_foot_name = "ankle_roll_link"
    hand_name = "rubber_hand"
    knee_names = ("left_knee_link", "right_knee_link")
    waist_joints = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

    # keeper obs scales
    lin_vel_obs_scale = 2.0
    ang_vel_obs_scale = 0.25
    dof_pos_obs_scale = 1.0
    dof_vel_obs_scale = 0.05
    ball_vel_obs_scale = 0.2
    ball_pos_obs_scale = 0.3

    # keeper noise
    add_noise = False  # inference: no noise
    noise_level = 1.0
    noise_ball = 0.08
    noise_dof_pos = 0.01
    noise_dof_vel = 1.5
    noise_ang_vel = 0.2
    noise_gravity = 0.05

    # keeper domain rand (off for inference)
    randomize_kp = False
    randomize_kd = False
    randomize_joint_injection = False
    randomize_actuation_offset = False
    randomize_initial_joint_pos = False
    push_robots = False
    delay = False
    play = True
    # Seconds after each reset / new clip during which the keeper is kinematic:
    # every physics substep rewrites the planted root pose and stand joint
    # positions and zeros root/joint velocity and effort, so net displacement
    # is zero. catchstep stays at startstep, so the ball stays hidden. After
    # the window the checkpoint policy runs. 0 disables the lock.
    keeper_lock_s: float = 0.0
    # On each kick, slide the keeper along env-local x onto the ball's predicted
    # crossing of the keeper plane (y = KEEPER_OFFSET_Y). Yaw, depth, and joints
    # stay as they are; the frozen keeper policy then sees the ball coming at it.
    # Ignored while ``training_side`` is set, so a learning keeper still has to
    # move itself.
    align_keeper_to_trajectory: bool = False

    # --- kicker-side control ---
    # G1_ACTION_SCALE is a per-joint dict keyed by regex; resolved at runtime.
    kicker_action_scale = G1_ACTION_SCALE

    # --- kick detection ---
    kick_horizontal_force_threshold = 10.0

    # --- goal line (env-local; behind the keeper along -Y) ---
    goal_line_y = KEEPER_OFFSET_Y  # ball y < this (env-local) is past the keeper
    goal_width = 1.8
    goal_height = 1.5

    # --- phase 2: alternating self-play training ---
    # training_side: which side the runner is learning. None = phase-1 inference
    # (both sides driven by env.kicker_policy / env.keeper_policy).
    training_side: str | None = None  # "kicker" | "keeper" | None
    # opponent_policy: injected frozen-side inference policies, keyed by side name.
    # Set by the training script before env.reset().
    opponent_policy: dict | None = None  # {"kicker": callable, "keeper": callable}

    # --- phase 2 reward weights (learning side) ---
    rew_goal_scored = 10.0
    rew_save_success = 10.0
    rew_ball_saved = 2.0
    rew_goal_conceded = -10.0
    rew_ball_saved_penalty = -2.0  # kicker: ball stopped by keeper
    rew_motion_tracking = 0.5  # small weight to keep kicker motion from collapsing
    rew_keeper_base = 0.0  # placeholder for keeper dense reward weight

    def __post_init__(self):
        # DirectRLEnvCfg has no __post_init__ of its own to call here.
        # Ensure num_envs is reasonable for inference.
        if self.scene.num_envs is None:
            self.scene.num_envs = 4
        # Play / inference: drop training pose noise so the kicker is not spawned
        # with roll/pitch that lifts one foot off the ground.
        if self.play:
            self.motion_cfg.pose_range = {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
            self.motion_cfg.velocity_range = {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
            self.motion_cfg.joint_position_range = (0.0, 0.0)


def configure_training_side(cfg: "KickVsGoalkeeperEnvCfg", side: str | None):
    """Set ``training_side`` and the matching action/observation spaces.

    Call this on the env_cfg *before* ``gym.make`` so DirectRLEnv builds
    the right spaces for the learning side.
    """
    cfg.training_side = side
    if side == "kicker":
        cfg.action_space = KICKER_NUM_JOINTS
        cfg.observation_space = KICKER_OBS_DIM
    elif side == "keeper":
        cfg.action_space = KICKER_NUM_JOINTS
        cfg.observation_space = KEEPER_OBS_DIM
    else:  # None = phase-1 inference
        cfg.action_space = KICKER_NUM_JOINTS
        cfg.observation_space = KICKER_OBS_DIM
