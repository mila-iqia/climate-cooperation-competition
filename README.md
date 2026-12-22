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
    extensions/       larger additions, with their own env, wrappers or data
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
- **A whole topic** with its own data or model: a folder in `extensions/`, made of the same parts.

`make_env` in `main.py` puts everything together, so add your own scenario there.

## Extensions

**`mrio`**: trade per sector, with carbon border tariffs (CBAM). You need your own input-output tables
(EORA26, aggregated to your regions):

```bash
uv run --extra mrio main.py --scenario cbam --params-dir <region yamls> \
    --mrio.tables <directory with the tables> --mrio.country-classes <csv>
```
