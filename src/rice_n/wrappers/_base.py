from jaxnasium import Environment, Wrapper

from .._base import RiceBase


class RiceWrapper(RiceBase, Wrapper):
    """Passes every piece of `RiceBase` on to the wrapped env; override what changes.

    A wrapper changes who decides what, when, and with which information, or how it is
    rewarded. It can also change the decisions on their way in, or add `transfers` to them.
    To change how the economy works, swap one of the `components` instead.

    Standard wrappers (e.g. Jaxnasium wrappers) (logging, etc., ...) go around the rice wrappers.
    """

    _env: RiceBase

    # `Wrapper` forwards these to the wrapped env, which would skip this wrapper
    step = Environment.step
    reset = Environment.reset

    def actions(self):
        return self._env.actions()

    def initial_state(self, key):
        return self._env.initial_state(key)

    def transition(self, key, state, decisions):
        return self._env.transition(key, state, decisions)

    def features(self, state):
        return self._env.features(state)

    def action_masks(self, state):
        return self._env.action_masks(state)

    def mitigation_floor(self, state):
        return self._env.mitigation_floor(state)

    def rewards(self, state, prev_state):
        return self._env.rewards(state, prev_state)

    def info(self, state, decisions, rewards):
        return self._env.info(state, decisions, rewards)
