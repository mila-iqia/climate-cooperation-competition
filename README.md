# RICE-N

A climate-economy model for multi-agent reinforcement learning, in JAX. Every region of the world is an
agent that decides how much to save, how much to mitigate, and how to trade. The world then advances
five years.

## Run

Install [uv](https://docs.astral.sh/uv/), and then:

```bash
uv run main.py                                  # train PPO on 3 regions
uv run main.py --regions 7 --negotiation
uv run main.py --scenario basic_club
uv run main.py --help                           # all options
uv run pytest tests/test_*.py                   # tests
```

Add `--extra cuda` after `uv run` to use a GPU. Each run saves its settings, agent, episodes and plots in
`outputs/`.

To simulate without training:

```python
from rice_n import Rice, load_params
from rice_n.experiment import plot_episode, simulate

env = Rice(load_params(7))
episode = simulate(env, {"savings_rate": 0.25, "mitigation_rate": 0.5})
plot_episode(episode).savefig("episode.png")
```

## Design

```
main.py               builds an env from the options, trains and plots
src/rice_n/
    rice.py           the model: start reading here
    components/       parts of the model that you can swap: climate, damages, trade, ...
    wrappers/         rules around the model: negotiation, clubs, fixed actions, rewards
    params/           the parameters per region (3, 7 or 20 regions)
    experiment/       simulate, play, save and plot episodes
```

An experiment is a model made of components, with wrappers around it:

```python
from rice_n import Rice, components, load_params, wrappers

env = Rice(
    load_params(7),
    damage_fn=components.quadratic_damages,
    trade=components.NoTrade(),
)
env = wrappers.Negotiation(env)
env = wrappers.DiffReward(env)
```

Where to put something new:

- **Another formula** in the model (damages, utility, climate, ...): a component. Often just a function.
- **Another rule** for what regions can do, agree on or are rewarded for: a wrapper.
- **A different production or trade model**: a component in `components/`; use wrappers for
  additional policies, information, negotiation, or reward rules.

`make_env` in `main.py` puts everything together, so add your own scenario there.

For a step-by-step walkthrough on writing your own wrapper (building a 3-step opt-in
negotiation protocol), see [docs/tutorials/custom_negotiation.md](docs/tutorials/custom_negotiation.md)
or the interactive notebook [docs/tutorials/custom_negotiation.ipynb](docs/tutorials/custom_negotiation.ipynb).

## MRIO and CBAM

MRIO sectoral trade and CBAM compose with `Rice` as a trade component. Your Eora2 bundle
must be aggregated to the same regions as the RICE parameter files; the importer can choose
direct or embodied emissions and a satellite category:

```bash
uv run scripts/mrio/download_eora2.py
uv run scripts/mrio/download_eora2.py --all-years
uv run scripts/mrio/aggregate_eora2.py \
    --raw-dir csv_asset/mrio/eora2/<version>/common/2015/raw \
    --country-classes src/rice_n/params/9_regions_vuln/CountryClass_cbam_vuln_9.csv \
    --out-dir csv_asset/mrio/eora2_agg/2015/agg_9
uv run --extra mrio main.py --scenario cbam \
    --params-dir src/rice_n/params/9_regions_vuln \
    --mrio.tables <directory containing mrio_bundle.npz> \
    --mrio.emissions-scope embodied --mrio.satellite-category ghg
```

The 9-region vulnerability YAMLs and country classifications are kept under
`src/rice_n/params/9_regions_vuln/` and `src/rice_n/params/region_classes/`.
Regenerate the vulnerability mapping with
`uv run --extra mrio python scripts/mrio/generate_countryclass_vuln.py`.

The downloader defaults to the 2015 base year. It fetches the selected model's `QT` and
`Qy` satellite blocks as well as `T`, `y`, and `x`. `QT` supports sector-specific
production intensities; `Qy` records satellite flows associated with final demand and
is retained for global-emissions reconciliation. `--year YEAR` selects one licensed
year (1990–2015); `--all-years` explicitly downloads all 26 licensed years and may
require substantial storage.

The download script reads `token` from the local `.env` (or `EORA_TOKEN`) and does not print
the token or authenticated URLs. By default it first reuses a complete local cache, including
raw files without their original ZIPs, and only downloads missing blocks. Data is stored in
the gitignored `csv_asset/mrio/` directory; use `--no-skip-existing` to force redownloads.

The aggregator writes a `mrio_bundle.npz` with direct and embodied intensities for the
selected satellite categories. The 2015 Eora2 common file has 190 countries with 25
sectors each, plus an unsectorized `ROW / Total` account; that account is excluded from
sector-level production and emissions and its output is reported. Eora's official FAQ
specifies current-year thousand USD for MRIO values; it distinguishes individual-country
tables in USD as an exception. The 2015 fossil-CO2 total is below a rough comparison with
Global Carbon Budget 2016's fossil-and-industry estimate; we retain Eora's value unscaled
for current runs and track the difference as a research follow-up. The
3- and 7-region classifications omit PRK and VEN, so their production/emissions are excluded
and reported in bundle metadata; the 9-region classification assigns both to Rest of World.
