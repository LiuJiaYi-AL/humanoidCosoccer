"""Keeper (MLP) PPO config for phase-2 alternating self-play.

Warm-starts from the Humanoid-Goalkeeper HIMPPO checkpoint (model_state_dict
only; AMP disabled). The MLP dims [512, 256, 256] align with the HIMPPO
``ActorCritic`` so the weights load cleanly. Note: the HIMPPO ActorCritic
has auxiliary heads (history_encoder, ball_estimator, region_estimator); a
plain rsl-rl MLP cannot host those, so warm-start loads only the shared
``actor``/``critic`` weights and the auxiliary heads are re-initialized.
"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class KeeperTrainPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 100
    max_iterations = 5000
    save_interval = 200
    experiment_name = "kick_vs_gk_keeper"
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 256],
        critic_hidden_dims=[512, 256, 256],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
