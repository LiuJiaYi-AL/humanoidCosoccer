"""DualPolicy: load the keeper (HIMPPO ActorCritic) and kicker (LSTM PPO) checkpoints.

The env calls ``env.kicker_policy`` and ``env.keeper_policy`` inside
``_pre_physics_step``. Each is a callable ``obs -> action``. The kicker is
recurrent (LSTM) and exposes ``reset(env_ids)`` to clear hidden state on
episode reset; the keeper is a feed-forward MLP so reset is a no-op.

Note on rsl_rl versions: the kicker was trained with rsl_rl 2.3.3
(``ActorCriticRecurrent``) and the keeper with rsl_rl 5.x (HIMPPO). The
combined environment runs on the newer IsaacLab/rsl_rl 5.x stack, so the
kicker LSTM is loaded via a vendored copy of rsl_rl 2.3.3's
``ActorCriticRecurrent`` (see ``cosoccer.thirdparty.rsl_rl_v233``) instead of
``OnPolicyRunner``, whose config schema changed incompatibly in 5.x.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import yaml


class KeeperPolicy:
    """HIMPPO ActorCritic (feed-forward), loaded directly from the checkpoint."""

    def __init__(self, ckpt_path: str, device: str):
        from goalkeeper.rl.modules import ActorCritic

        loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
        # HIMPPO architecture (matches HimPpoPolicyCfg defaults). Critic dim is
        # pinned to 113 to match the released goalkeeper.pt (see model_state_dict).
        actor_critic = ActorCritic(
            num_actor_obs=960,
            num_critic_obs=113,
            num_one_step_obs=96,
            actor_history_length=10,
            num_actions=29,
            actor_hidden_dims=[512, 256, 256],
            critic_hidden_dims=[512, 256, 256],
            activation="elu",
            init_noise_std=1.0,
        ).to(device)
        actor_critic.load_state_dict(loaded["model_state_dict"])
        actor_critic.eval()
        self.actor_critic = actor_critic
        self.device = device

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_critic.act_inference(obs)

    def reset(self, env_ids):
        pass


class KickerInference:
    """Env-free LSTM inference policy (rsl_rl 2.3.3 ActorCriticRecurrent).

    Builds the recurrent actor-critic directly from the saved agent.yaml, loads
    the model + empirical-normalizer state, and returns a callable whose
    ``reset(env_ids)`` clears the LSTM hidden state. Uses the vendored 2.3.3
    classes so it works on the newer rsl_rl 5.x stack.
    """

    def __init__(self, ckpt_path: str, agent_yaml_path: str, device: str):
        import yaml as _yaml
        from cosoccer.thirdparty.rsl_rl_v233 import ActorCriticRecurrent, EmpiricalNormalization

        with open(agent_yaml_path) as f:
            agent_cfg = _yaml.safe_load(f)
        policy_cfg = dict(agent_cfg["policy"])
        policy_cfg.pop("class_name", None)

        loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = loaded["model_state_dict"]
        # Infer dims from the checkpoint so this works for any kicker run.
        num_actor_obs = int(sd["memory_a.rnn.weight_ih_l0"].shape[1])
        num_critic_obs = int(sd["memory_c.rnn.weight_ih_l0"].shape[1])
        num_actions = int(sd["actor.6.weight"].shape[0])

        self.policy = ActorCriticRecurrent(
            num_actor_obs, num_critic_obs, num_actions, **policy_cfg
        ).to(device)
        self.policy.load_state_dict(sd)
        self.policy.eval()

        self.empirical_normalization = bool(agent_cfg.get("empirical_normalization", False))
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_actor_obs], until=1.0e8).to(device)
            if "obs_norm_state_dict" in loaded:
                self.obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
            self.obs_normalizer.eval()
        else:
            self.obs_normalizer = torch.nn.Identity().to(device)
        self.device = device
        self.num_envs = None  # set on first call

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if self.num_envs is None:
            self.num_envs = obs.shape[0]
        return self.policy.act_inference(self.obs_normalizer(obs))

    def reset(self, env_ids):
        if not hasattr(self.policy, "reset"):
            return
        # The LSTM hidden states are inference tensors (env.step runs under
        # torch.inference_mode), so the in-place zeroing in Memory.reset must
        # also happen inside an inference-mode context.
        if self.num_envs is None:
            with torch.inference_mode():
                self.policy.reset(None)
            return
        dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        dones[env_ids] = True
        with torch.inference_mode():
            self.policy.reset(dones)


# Backwards-compatible alias. The old KickerPolicy used OnPolicyRunner, which is
# incompatible with rsl_rl 5.x's config schema; KickerInference replaces it.
KickerPolicy = KickerInference


class DualPolicy:
    """Holds both policies and injects them into the env."""

    def __init__(self, env, kicker_ckpt: str, keeper_ckpt: str, agent_yaml_path: str, device: str):
        self.keeper = KeeperPolicy(keeper_ckpt, device)
        self.kicker = KickerInference(kicker_ckpt, agent_yaml_path, device)
        env.keeper_policy = self.keeper
        env.kicker_policy = self.kicker
        self.env = env

    def reset(self, env_ids):
        self.kicker.reset(env_ids)
        self.keeper.reset(env_ids)


def default_agent_yaml_for_kicker(kicker_ckpt: str) -> str:
    """Resolve params/agent.yaml next to a kicker checkpoint."""
    ckpt_dir = os.path.dirname(os.path.abspath(kicker_ckpt))
    return os.path.join(ckpt_dir, "params", "agent.yaml")


def load_keeper_inference(ckpt_path: str, device: str) -> "KeeperPolicy":
    """Build a callable keeper inference policy without needing an env."""
    return KeeperPolicy(ckpt_path, device)


def load_kicker_inference(ckpt_path: str, agent_yaml_path: str, device: str) -> "KickerInference":
    """Build a callable kicker LSTM inference policy without needing an env."""
    return KickerInference(ckpt_path, agent_yaml_path, device)
