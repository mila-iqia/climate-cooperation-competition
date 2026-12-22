import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def clear_caches():
    """Compiled programs are never freed otherwise."""
    yield
    jax.clear_caches()
