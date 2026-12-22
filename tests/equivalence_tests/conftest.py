"""Loaded by pytest before the test modules: pin jax to CPU before it is imported."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
