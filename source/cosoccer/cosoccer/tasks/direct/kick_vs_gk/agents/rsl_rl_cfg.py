"""RSL-RL runner config for Isaac-KickVsGoalkeeper-Direct-v0.

Phase 1 is inference-only; this config is a placeholder so the task can be
registered with an ``rsl_rl_cfg_entry_point``. Phase 2 (alternating self-play)
uses the per-side kicker/keeper configs in this package.
"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class KickVsGoalkeeperPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Placeholder PPO config (not used for phase-1 inference)."""

    num_steps_per_env = 24
    max_iterations = 1
    save_interval = 1000
    experiment_name = "kick_vs_gk"
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
