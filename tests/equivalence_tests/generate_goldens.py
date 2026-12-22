"""Record the rice_jax reference trajectories into goldens/*.npz.

Run with the rice_jax environment, from the repository root:

    uv run --project refactored_out/rice_jax python tests/equivalence_tests/generate_goldens.py [case ...]

Without arguments all cases in `_equivalence.CASES` are (re)generated. Only regenerate
deliberately: the goldens are the reference rice_n has to match.
"""

from __future__ import annotations

import os

# Before anything imports jax: the goldens are CPU-only (see _equivalence.py)
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import time  # noqa: E402

import jax  # noqa: E402
from _equivalence import CASES, CASES_BY_NAME, make_adapter, rollout, save_golden  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", help="case names (default: all)")
    args = parser.parse_args()
    cases = [CASES_BY_NAME[n] for n in args.cases] if args.cases else CASES

    for case in cases:
        start = time.time()
        record = rollout(make_adapter("rice_jax", case), case)
        path = save_golden(case, record)
        print(
            f"{case.name:28s} {len(record['truncated']):3d} steps "
            f"{path.stat().st_size / 1024:7.1f} KiB  {time.time() - start:5.1f}s"
        )
        jax.clear_caches()  # compiled executables are not freed otherwise


if __name__ == "__main__":
    main()
