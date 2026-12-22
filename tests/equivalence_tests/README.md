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

# Self-check of the harness: rice_jax must reproduce its own goldens bit-exactly
RICE_EQUIV_IMPL=rice_jax uv run --project refactored_out/rice_jax python -m pytest tests/equivalence_tests

# Regenerate (deliberately!) with rice_jax
uv run --project refactored_out/rice_jax python tests/equivalence_tests/generate_goldens.py [case ...]
```

## Notes

- **CPU only.** GPU results differ in the last bits (and for FaIR they don't even reproduce between runs), so
  the goldens record their backend and the tests refuse a mismatch.
- **Exact, and not jitted.** Results have to be bit-identical. That only works without `jit`: XLA fuses
  and reorders arithmetic differently in every program, so under `jit` two implementations of the same
  formulas (or one implementation, jitted or not) differ by a few float32 ulps. `lax.switch` compiles its
  branches even without `jit`, so the harness replaces it with an eager version (`_eager_switch`).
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
  - FaIR breaks down at the end of the episode, so those cases keep only the first 18 steps.
  - `OptimalMitigation` does nothing, so there is nothing to compare; rice_n does what it was meant to do.
- **MRIO** (`_mrio.py`): needs the EORA tables in `refactored_out/csv_asset/mrio/`, and is skipped without them.
  Its goldens hold some of that data, so they are not in git: record them with `generate_goldens.py`.
  rice_jax mixes up the sectors (`PENDING_FOR_REFACTOR.md` D7); `scrambled_data` does the same, only for these tests.
