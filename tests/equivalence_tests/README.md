# Equivalence tests: rice_jax → rice_n (temporary)

These tests check that the new `rice_n` package reproduces `rice_jax`, as it is on the `Refactor`
branch (commit 0067a35). **Delete this whole folder together with `refactored_out/rice_jax/`**, and also delete the
`[tool.uv] constraint-dependencies` jax pin in the root `pyproject.toml`.

| File | Purpose |
|------|---------|
| `_equivalence.py` | Case list (`CASES`), policies, `rollout`, golden IO, and the adapters for both implementations |
| `generate_goldens.py` | Records the rice_jax trajectories into `goldens/*.npz` |
| `test_equivalence.py` | Replays the recorded actions and compares state, rewards, observations, action masks and done flags at every step |
| `conftest.py` | Pins jax to CPU before anything imports it |

```bash
# rice_n vs the goldens (root env)
uv run pytest tests/equivalence_tests

# Self-check of the harness: rice_jax must reproduce its own goldens
RICE_EQUIV_IMPL=rice_jax uv run --project refactored_out/rice_jax python -m pytest tests/equivalence_tests

# Regenerate (deliberately!) with rice_jax
uv run --project refactored_out/rice_jax python tests/equivalence_tests/generate_goldens.py [case ...]
```

## Notes

- **CPU only.** GPU results differ in the last bits (and for FaIR they don't even reproduce between runs), so
  the goldens record their backend and the tests refuse a mismatch.
- **Not jitted.** `lax.switch` compiles its branches even without `jit`, so the harness replaces it with
  an eager version (`_eager_switch`). Float values allow `rtol=1e-5`, `atol=1e-5`; export-limit masks
  allow a single differing level only when the feasible export share is within `1e-6` of that level.
  These tolerances were necessary because the same differences also occur when testing the pre-refactor
  `rice_n` source against the committed goldens.
- **rice_n adapter.** `_build_rice_n` in `_equivalence.py` translates the rice_jax-style `Case.env_kwargs`
  into rice_n parts and wrappers. All compatibility code lives there, so rice_n itself carries none.
  Entries that are constant in rice_jax (e.g. the negotiation state when negotiation is off) are filled in
  by the adapter.
- **Fixed since.** rice_n deliberately differs from rice_jax in:
  - `Negotiation` and `BasicClubTariffAmbition`, so those cases were removed;
  - the first step, in which rice_jax allows no exports: `export_limit` masks are compared after it;
  - observations: the adapter adds the entries that never change, which rice_n no longer has;
  - `BasicClub`: the adapter switches free trade among members off.
- **Known gaps (bugs in rice_jax, see `PENDING_FOR_REFACTOR.md`):**
  - `relative_reward_mode=True` crashes at construction, so it isn't covered.
  - FaIR-family climate trajectories are tested against independent end-of-episode references
    after the A5–A7 corrections, rather than against goldens that preserve the old bugs.
  - `OptimalMitigation` does nothing, so there is nothing to compare; rice_n does what it was meant to do.
