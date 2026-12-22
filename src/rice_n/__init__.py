"""RICE-N: a climate-economy model for multi-agent RL, in JAX. Start reading at `rice.py`."""

from . import components as components
from . import wrappers as wrappers
from .params import RiceParams as RiceParams
from .params import load_params as load_params
from .rice import Rice as Rice
