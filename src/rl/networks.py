"""Actor / Critic MLPs (2x64 tanh, orthogonal init) in flax.linen."""
import flax.linen as nn
import jax.numpy as jnp
import numpy as np


def _dense(n, scale):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(scale), bias_init=nn.initializers.zeros)


class Actor(nn.Module):
    num_actions: int
    hidden: int = 64

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = jnp.tanh(_dense(self.hidden, np.sqrt(2))(x))
        return _dense(self.num_actions, 0.01)(x)  # logits


class Critic(nn.Module):
    hidden: int = 64

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = jnp.tanh(_dense(self.hidden, np.sqrt(2))(x))
        return _dense(1, 1.0)(x).squeeze(-1)
