<p align="center">
<h1 align="center"><strong>Humanoid Soccer and Goalkeeper</strong></h1>
<div align="center">
  
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/deed.en)
[![YouTube 🎬](https://img.shields.io/badge/Youtube-🎬-red)](https://www.youtube.com/@HumanoidCosoccer)

</div>
  
This repository combines the kicker from HumanoidSoccer and the goalkeeper from Humanoid-Goalkeeper into one Isaac Lab scene. It loads both checkpoints and runs a kick-vs-goalkeeper demo

![p](0.jpg)


## Repository Layout
This project contains three repositories:
```text
humanoid-cosoccer/
├── HumanoidSoccer/           # kicker training (fork of TeleHuman/HumanoidSoccer)
├── Humanoid-Goalkeeper/      # goalkeeper training (fork of Sage-PhysicalAI/Humanoid-Goalkeeper)
└── humanoidCosoccer/         # this repo: kicker-vs-goalkeeper integration and self-play
```


## Installation
**Clone the three repositories**

```bash
mkdir humanoid-cosoccer-ws && cd humanoid-cosoccer-ws
git clone git@github.com:LiuJiaYi-AL/humanoidCosoccer.git
git clone git@github.com:LiuJiaYi-AL/HumanoidSoccer.git
git clone git@github.com:LiuJiaYi-AL/Humanoid-Goalkeeper.git
cd humanoidCosoccer
```

> The kicker is trained in `HumanoidSoccer` and the goalkeeper in `Humanoid-Goalkeeper`. This repo (`humanoidCosoccer`) only runs the combined kicker-vs-goalkeeper play. See each upstream README for standalone training.

**Create a conda environment:**

```bash
conda create -n lab_gk python=3.12
conda activate lab_gk
```

**Download and install [Isaac Sim 6.0](https://docs.isaacsim.omniverse.nvidia.com/latest/installation.html)** and **[Isaac Lab 3.0.0](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)**:


**Build the soccer assets:**

```bash
python scripts/build_soccer_field_asset.py
```

Set the asset paths (do this in every new shell before running play/train):

```bash
export SOCCER_BALL_USD="$PWD/assets/soccer_ball_viz.usda"
export SOCCER_FIELD_USD="$PWD/assets/soccer_field_viz.usda"
```


## Play
```
conda activate lab_gk
export SOCCER_BALL_USD="$PWD/assets/soccer_ball_viz.usda"
export SOCCER_FIELD_USD="$PWD/assets/soccer_field_viz.usda"

python scripts/play_kick_vs_gk.py \
  --task Isaac-KickVsGoalkeeper-Direct-v0 \
  --kicker_ckpt <run-name> \
  --keeper_ckpt <run-name> \
  --motion_path motions/soccer-stylized \
  --num_envs 1
```

> **Note**: Training the standalone kicker / keeper is done in their respective repos, not here. See:
> - `HumanoidSoccer/scripts/rsl_rl/train_multi.py` (kicker)
> - `Humanoid-Goalkeeper/scripts/train_himppo.py` (keeper)


## Acknowledgements
This project builds on two open-source codebases:
- **Kicker**: [TeleHuman/HumanoidSoccer](https://github.com/TeleHuman/HumanoidSoccer) —
  "Learning Soccer Skills for Humanoid Robots: A Progressive Perception-Action Framework"
  (Kong et al., 2026), licensed under CC BY-NC 4.0.
- **Goalkeeper**: [Sage-PhysicalAI/Humanoid-Goalkeeper](https://github.com/Sage-PhysicalAI/Humanoid-Goalkeeper) —
  "Humanoid Goalkeeper: Learning from Position Conditioned Task-Motion Constraints"
  (Ren et al., 2025), licensed under CC BY-NC-SA 4.0.
Modifications made in this fork:
- Both codebases have been ported to Isaac Sim 6.0 / Isaac Lab 3.0.0
  (originally v2.1.1 and IsaacGym, respectively).
  
| Repo | Upstream README says | This fork uses |
|---|---|---|
| `HumanoidSoccer` | Isaac Lab v2.1.1 | **Isaac Lab 3.0.0** (Isaac Sim 6.0) |
| `Humanoid-Goalkeeper` | IsaacGym + legged_gym, Python 3.8 | **Isaac Lab 3.0.0**, Python 3.12 |


## License

This codebase is under [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/deed.en). You may not use the material for commercial purposes, e.g., to make demos to advertise your commercial products.
