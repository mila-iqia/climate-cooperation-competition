# Equivalence tests: rice_jax → rice_n (temporary)

These tests check that the new `rice_n` package reproduces `rice_jax`, as it is on the `Refactor`
branch (commit 0067a35). **Delete this whole folder together with `rice_jax/`**, and also delete the
`[tool.uv] constraint-dependencies` jax pin in the root `pyproject.toml`.

| File | Purpose |
|------|---------|
| `_equivalence.py` | Case list (`CASES`), policies, `rollout`, golden IO, and the adapters for both implementations |
| `generate_goldens.py` | Records the rice_jax trajectories into `goldens/*.npz` (≈1 MB, committed) |
| `test_equivalence.py` | Replays the recorded actions and compares state, rewards, observations, action masks and done flags at every step |
| `conftest.py` | Pins jax to CPU before anything imports it |

```bash
# rice_n vs the goldens (root env). Cases rice_n can't express yet are skipped
uv run pytest tests/equivalence_tests

# Self-check of the harness: rice_jax must reproduce its own goldens bit-exactly
RICE_EQUIV_IMPL=rice_jax RICE_EQUIV_EXACT=1 uv run --project rice_jax pytest tests/equivalence_tests

# Regenerate (deliberately!) with rice_jax
uv run --project rice_jax python tests/equivalence_tests/generate_goldens.py [case ...]
```

## Notes

- **CPU only.** GPU results differ in the last bits (and for FaIR they don't even reproduce between runs), so
  the goldens record their backend and the tests refuse a mismatch.
- **Tolerance.** By default, values must agree within a few float32 ulps (`RTOL = 1e-6`, plus an absolute
  tolerance of 1e-6 × the largest magnitude of that quantity). Integers and booleans must match exactly.
  `RICE_EQUIV_EXACT=1` demands bit-identical results.
- **Hooking up rice_n.** Implement `_rice_n_adapter` in `_equivalence.py`. It translates the rice_jax-style
  `Case.env_kwargs` into a rice_n env (components and wrappers), and maps rice_n state and observations back
  to rice_jax names. All compatibility code lives here, so rice_n itself carries none. Raise
  `AdapterNotAvailable` for cases that rice_n can't express yet.
- **Known gaps (bugs in rice_jax, see `PENDING_FIXES.md`):**
  - `relative_reward_mode=True` crashes at construction, so it isn't covered.
  - FaIR breaks down at the end of the episode, so those cases keep only the first 18 steps.
  - Scenario subclasses (`BasicClub`, `MaxExport`, …) and MRIO are not covered yet.
