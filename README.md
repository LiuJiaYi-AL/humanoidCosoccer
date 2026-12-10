# Humanoid Co-Soccer

Combine the kicker from [HumanoidSoccer](../HumanoidSoccer) and the goalkeeper from [Humanoid-Goalkeeper](../Humanoid-Goalkeeper) into one Isaac Lab scene. Phase 1 is inference-only (load both checkpoints and run a kick-vs-goalkeeper demo); phase 2 adds alternating self-play training.

## Setup

Route A: run everything in the `lab_gk` conda env (Isaac Sim 6.0 / IsaacLab newer / rsl_rl 5.x / Python 3.12). This is the only env where both robots load correctly (the keeper USD was converted with Isaac Sim 6.0; the kicker URDF is converted at runtime).

```bash
conda activate lab_gk

# Install the two upstream packages + this one (editable).
# soccer needs --no-deps (wandb is optional and not on the offline index) and
# --no-build-isolation (use the env's setuptools).
pip install -e ~/HumanoidSoccer/source/whole_body_tracking --no-deps --no-build-isolation
pip install -e ~/Humanoid-Goalkeeper/source/goalkeeper
pip install -e ~/humanoidCoSoccer
```

Notes on the Route-A port (already applied in this repo):
- `HumanoidSoccer` was patched for newer IsaacLab: 7 files use
  `from isaaclab.utils.configclass import configclass` (instead of the lazy-loaded
  module form), and `soccer/tasks/__init__.py` wraps the eager `import_packages`
  walk in try/except so a single incompatible sub-config doesn't abort `import soccer`.
- The kicker LSTM checkpoint was trained with rsl_rl 2.3.3's `ActorCriticRecurrent`,
  which no longer exists in rsl_rl 5.x. `cosoccer/thirdparty/rsl_rl_v233.py` vendors
  the 2.3.3 classes (only depending on torch) so the checkpoint loads on the 5.x
  stack. Inference bypasses `OnPolicyRunner` entirely.

## Phase 1: inference demo

```bash
python scripts/play_kick_vs_gk.py \
  --task Isaac-KickVsGoalkeeper-Direct-v0 \
  --kicker_ckpt ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt \
  --keeper_ckpt ~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt \
  --motion_path ~/HumanoidSoccer/motions/soccer-stylized \
  --num_envs 4
```

## Architecture

- Kicker: Unitree G1 from `main.urdf` (HumanoidSoccer `G1_CYLINDER_CFG`), implicit PD, LSTM PPO policy, obs ~160-D including motion command.
- Keeper: Unitree G1 from `g1_29.urdf` (Humanoid-Goalkeeper `G1_GOALKEEPER_CFG`), explicit PD torques, HIMPPO `ActorCritic`, obs 960-D (96 x 10 history).
- Ball: single shared rigid ball, r=0.11 m, m=0.1 kg.
- Each policy keeps its own URDF joint order; no remapping.

See [the plan](.cursor/plans/humanoidcosoccer_整合_a34172af.plan.md) for full details.

## Phase 1 verification checklist (run after `pip install -e`)

These checks require a live Isaac Sim runtime (GPU). Run them in order:

1. **Joint orders** — run `play_kick_vs_gk.py` with `--num_envs 1` and inspect the printed
   `kicker joints` / `keeper joints` lists. Confirm each matches its source
   URDF order (kicker: `main.urdf`; keeper: `g1_29.urdf`).
2. **One step, sane actions** — load both checkpoints, run 1 step, print
   `kicker_actions` / `keeper_actions` ranges. Both should be within ~[-2, 2].
3. **Frozen ball, no kick** — temporarily set `kick_horizontal_force_threshold` very
   high so `KickContactTracker` never fires. Kicker follows the motion, keeper
   guards an empty goal; neither robot falls and they do not disturb each other.
4. **Real kick** — restore the threshold. `KickContactTracker` triggers, the ball
   flies toward +x, the keeper attempts a save.

If step 1 fails: the URDF joint order differs from what the checkpoints expect; re-check
`G1_JOINT_NAMES` (keeper) and the soccer USD order (kicker).
If step 3/4 fails: most likely the MotionCommand stub (see Risk 1 in the plan) —
`MotionCommand` accessed an env attribute the `DirectRLEnv` does not expose.
Inspect `MotionCommand.__init__` for the failing attribute and add it to the env.

## Phase 2: alternating self-play training

```bash
python scripts/train_kick_vs_gk.py \
  --kicker_ckpt ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-08-10_07-27-13_style001_stage2_style001_ball/model_18992.pt \
  --keeper_ckpt ~/Humanoid-Goalkeeper/legged_gym/resources/weight/goalkeeper.pt \
  --motion_path ~/HumanoidSoccer/motions/soccer-stylized \
  --num_envs 1024 --rounds 4 --iters_per_round 500
```

Play two trained snapshots:

```bash
python scripts/play_kick_vs_gk_trained.py \
  --kicker_ckpt logs/kick_vs_gk/kicker_round3/model_500.pt \
  --keeper_ckpt logs/kick_vs_gk/keeper_round4/model_500.pt \
  --motion_path ~/HumanoidSoccer/motions/soccer-stylized --num_envs 4
```

### Phase 2 verification checklist

1. **Warm-start no regression** — Round 1 iter 0 behavior should match phase-1
   inference (kicker motion + keeper guarding). If the keeper side regresses
   immediately, the HIMPPO→rsl_rl warm-start likely failed (see Risk below).
2. **Alternating improvement** — after Round 1, kicker goal-rate vs the frozen
   keeper should rise; after Round 2, keeper save-rate vs the frozen kicker
   should rise. Watch `Metrics/goal_scored_rate` / `save_success_rate` in
   tensorboard.
3. **No fall regression** — both robots' `fall_rate` should not climb across
   rounds. If it does, lower `rew_motion_tracking` (kicker) or add a fall penalty.
4. **Final match** — play the last snapshots of both sides with
   `play_kick_vs_gk_trained.py`; the contest should look sharper than phase-1
   inference.

### Phase 2 risk: keeper warm-start (highest risk)

The HIMPPO `ActorCritic` has auxiliary heads (`history_encoder`,
`ball_estimator`, `region_estimator`) that a plain rsl-rl MLP cannot host, so
the keeper is trained with `HIMOnPolicyRunner` (AMP disabled via `amp_coef=0`)
to preserve the architecture. Two known issues to watch at runtime:

- `HIMOnPolicyRunner` still constructs AMP discriminators from
  `train_cfg["amp"]`; with `num_amp_obs=0` the `AMP(0, ...)` build may error.
  If so, patch the amp section of `KeeperTrainPPORunnerCfg` to set `num_obs` to
  a small positive value and ignore the discriminator (amp_coef=0).
- `HimVecEnvWrapper` reads `env.motions`, `env._termination_ids`,
  `env._termination_privileged_obs`; these are stubbed in the env. If the
  runner touches AMP observation buffers despite `amp_coef=0`, add real buffers.

## Run with the two reference checkpoints

After `pip install -e ~/HumanoidSoccer/source/whole_body_tracking`,
`pip install -e ~/Humanoid-Goalkeeper/source/goalkeeper`, and
`pip install -e ~/humanoidCosoccer`, run the kick-vs-goalkeeper demo with the
released reference checkpoints:

```bash
conda activate lab_gk
cd ~/humanoidCosoccer
/home/liujiayi/miniforge3/envs/lab_gk/bin/python scripts/build_soccer_field_asset.py
export SOCCER_BALL_USD=/home/liujiayi/humanoidCoSoccer/assets/soccer_ball_viz.usda
export SOCCER_FIELD_USD=/home/liujiayi/humanoidCoSoccer/assets/soccer_field_viz.usda
python scripts/play_kick_vs_gk.py \
  --task Isaac-KickVsGoalkeeper-Direct-v0 \
  --kicker_ckpt ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-11-03_22-44-35_point/model_53000.pt \
  --keeper_ckpt ~/Humanoid-Goalkeeper/logs/himppo/goalkeeper_stage2/20261112_163329_goalkeeper/model_499.pt \
  --motion_path ~/HumanoidSoccer/motions/soccer-stylized/football_stylized-001_right.npz \
  --keeper_lock_s 4.2 \
  --num_envs 4
```

The two checkpoints above are the only ones shipped with this repository; all
other training artifacts remain in their respective upstream repos.

## License

This repository is licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) to remain
compatible with the most restrictive upstream license
([`Humanoid-Goalkeeper`](https://github.com/Sage-PhysicalAI/Humanoid-Goalkeeper),
CC BY-NC-SA 4.0;
[`HumanoidSoccer`](https://github.com/TeleHuman/HumanoidSoccer), CC BY-NC 4.0).
Commercial use is not allowed, and derivative works must use the same license.
See [`LICENSE`](LICENSE) for the full legal code.


