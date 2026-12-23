"""
A Gymnasium-compliant wrapper around ``CascadeEnv``.

``CascadeEnv`` is gym-*style* (``reset`` / ``step``, 5-tuple) but is a plain
class: no ``action_space``, no ``observation_space``, no registered id, and
``reset`` returns the observation alone. That is enough for our own agents
(rl/dqn.py, rl/ppo.py) and keeps the core free of a hard dependency, but it
stops anyone pointing a standard implementation (SB3, CleanRL, RLlib) at the
environment, which a benchmark has to allow.

``CascadeGym`` adds the compliant surface and nothing else: the dynamics,
rewards and ground truth stay in ``CascadeEnv``.

    spaces
        action       Discrete(n_reactions + 1); the last index is STOP
        observation  Dict(fired: MultiBinary(n), scenario: Discrete, target: Discrete)

    reset(seed=None, options=None) -> (obs, info)
        ``options``: {"scenario": int, "target": int} to pin the episode;
        either left out is drawn at random, as in ``CascadeEnv.reset``.

    step(a) -> (obs, reward, terminated, truncated, info)
        ``info["outcome"]`` is fire / repeat / invalid / goal / stop_right /
        stop_wrong, as in ``CascadeEnv``.

``expose_enabled=True`` adds ``info["action_mask"]`` (and ``info["reachable"]``),
for a masked or oracle baseline. It is **off by default and must stay off for
training and evaluation of a learnt policy**: which reactions are enabled is
the thing the agent is meant to work out, and the whole penalty-not-masking
design (see rl/env.py) assumes it is never handed over.

Registration is lazy, because an id has to carry a cascade:

    from rl.gym_env import CascadeGym, register
    register()                                     # "reactome/Cascade-v0"
    env = gymnasium.make("reactome/Cascade-v0", cascade=C, target=t)

or directly::

    env = CascadeGym(CascadeEnv(C, scenarios=..., targets=[t]))
"""

from __future__ import annotations

import typing

import numpy as np

from .env import CascadeEnv

try:
    import gymnasium as gym
except ModuleNotFoundError as e:                                      # pragma: no cover
    raise ModuleNotFoundError(
        "rl.gym_env needs gymnasium (optional): pip install 'gymnasium>=0.29', or uv sync --extra gym. "
        "The agents in rl/ use CascadeEnv directly and do not import this module."
    ) from e

ENV_ID = "reactome/Cascade-v0"


class CascadeGym(gym.Env):
    """``gymnasium.Env`` over a ``CascadeEnv``. See the module docstring."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, env: CascadeEnv, expose_enabled: bool = False, render_mode: str | None = None):
        super().__init__()
        self.env = env
        self.expose_enabled = expose_enabled
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(env.n_actions)
        self.observation_space = gym.spaces.Dict({
            "fired": gym.spaces.MultiBinary(env.n),
            "scenario": gym.spaces.Discrete(len(env.scenarios)),
            "target": gym.spaces.Discrete(len(env.targets)),
        })

    # --- gymnasium API ------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.env.rng.seed(seed)
        options = options or {}
        self.env.reset(scenario=options.get("scenario"), target=options.get("target"))
        return self._obs(), self._info()

    def step(self, action: int):
        _, reward, terminated, truncated, info = self.env.step(int(action))
        return self._obs(), float(reward), bool(terminated), bool(truncated), {**info, **self._info()}

    def render(self):
        if self.render_mode != "ansi":
            return None
        e = self.env
        return (f"scenario {e.si} target {e.name(e.target)} t={e.t} "
                f"fired {len(e.fired)}/{e.n}: {', '.join(sorted(e.name(i) for i in e.fired))}")

    def close(self):
        return None

    # --- helpers --------------------------------------------------------
    def _obs(self) -> dict:
        o = self.env.obs()
        return {"fired": o["fired"].astype(np.int8), "scenario": int(o["scenario"]), "target": int(o["target"])}

    def _info(self) -> dict:
        if not self.expose_enabled:
            return {}
        mask = np.zeros(self.env.n_actions, dtype=np.int8)
        mask[list(self.env.enabled())] = 1
        mask[self.env.STOP] = 1
        return {"action_mask": mask, "reachable": bool(self.env.reachable())}

    def action_name(self, a: int) -> str:
        return self.env.name(int(a))


def register(env_id: str = ENV_ID) -> str:
    """Register the id with gymnasium; ``gymnasium.make(env_id, cascade=C, ...)``
    then builds a ``CascadeEnv`` from the keywords and wraps it."""
    if env_id in gym.registry:
        return env_id
    gym.register(id=env_id, entry_point=_make, disable_env_checker=False)
    return env_id


def _make(cascade, scenarios: typing.Sequence[dict] = ({},), targets=None, mode: str = "goal",
          max_steps: int | None = None, seed: int | None = None, expose_enabled: bool = False,
          render_mode: str | None = None) -> CascadeGym:
    env = CascadeEnv(cascade, scenarios=scenarios, targets=targets, mode=mode, max_steps=max_steps, seed=seed)
    return CascadeGym(env, expose_enabled=expose_enabled, render_mode=render_mode)


__all__ = ["CascadeGym", "ENV_ID", "register"]
