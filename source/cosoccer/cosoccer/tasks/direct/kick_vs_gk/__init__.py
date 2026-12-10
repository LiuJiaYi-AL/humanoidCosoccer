"""Register Isaac-KickVsGoalkeeper-Direct-v0 and the -Train-v0 variants."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-KickVsGoalkeeper-Direct-v0",
    entry_point=f"{__name__}.kick_vs_gk_env:KickVsGoalkeeperEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_vs_gk_env_cfg:KickVsGoalkeeperEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_cfg:KickVsGoalkeeperPPORunnerCfg",
    },
)

# Phase-2 training tasks: same env, but the runner cfg matches the learning side.
gym.register(
    id="Isaac-KickVsGoalkeeper-TrainKicker-Direct-v0",
    entry_point=f"{__name__}.kick_vs_gk_env:KickVsGoalkeeperEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_vs_gk_env_cfg:KickVsGoalkeeperEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_kicker_cfg:KickerTrainPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-KickVsGoalkeeper-TrainKeeper-Direct-v0",
    entry_point=f"{__name__}.kick_vs_gk_env:KickVsGoalkeeperEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_vs_gk_env_cfg:KickVsGoalkeeperEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_keeper_cfg:KeeperTrainPPORunnerCfg",
    },
)
