"""Policy and value network definitions for PPO.

Uses Flax linen for JAX-native neural networks, compatible with Brax PPO.
"""

from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
from brax.training.agents.ppo import networks as brax_ppo_networks
from brax.training import networks as brax_networks
from brax.training import types


ACTIVATION_MAP = {
    "relu": nn.relu,
    "tanh": nn.tanh,
    "swish": nn.swish,
    "elu": nn.elu,
}


class MLP(nn.Module):
    """Simple MLP with configurable layers and activation."""

    layer_sizes: Sequence[int]
    activation: str = "swish"
    kernel_init: nn.initializers.Initializer = nn.initializers.lecun_uniform()

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        act_fn = ACTIVATION_MAP.get(self.activation, nn.swish)
        for size in self.layer_sizes[:-1]:
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            x = act_fn(x)
        # Last layer: linear (no activation)
        x = nn.Dense(self.layer_sizes[-1], kernel_init=self.kernel_init)(x)
        return x


def make_ppo_networks(
    observation_size: int,
    action_size: int,
    config: dict,
) -> tuple:
    """Create PPO policy and value networks from config.

    Returns a network factory compatible with brax.training.agents.ppo.
    """
    net_cfg = config.get("network", {})
    policy_layers = net_cfg.get("policy_hidden_layers", [256, 256, 128])
    value_layers = net_cfg.get("value_hidden_layers", [256, 256, 128])
    activation = net_cfg.get("activation", "swish")

    def network_factory(
        observation_size: int,
        action_size: int,
        preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    ) -> brax_networks.FeedForwardNetwork:
        """Factory function compatible with Brax PPO trainer."""
        return brax_ppo_networks.make_ppo_networks(
            observation_size=observation_size,
            action_size=action_size,
            preprocess_observations_fn=preprocess_observations_fn,
            policy_hidden_layer_sizes=tuple(policy_layers),
            value_hidden_layer_sizes=tuple(value_layers),
            activation=ACTIVATION_MAP.get(activation, nn.swish),
        )

    return network_factory
