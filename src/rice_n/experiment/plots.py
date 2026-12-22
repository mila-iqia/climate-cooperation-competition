"""Every function draws one figure and returns it: `plot_episode(...).savefig("x.png")`."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .episodes import world_steps

# In this order, neighbours can be told apart by colour-blind readers; the line styles
# are for those who print in grayscale
COLORS = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
)  # fmt: skip
STYLES = ("-", "--", "-.", ":")
GRAY = "#b5b5b5"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0f4a96"])

PANELS = {
    "global_temperature": "Temperature increase (°C)",
    "global_carbon_mass": "Carbon in the atmosphere (GtC)",
    "decisions.mitigation_rate": "Mitigation rate",
    "decisions.savings_rate": "Savings rate",
    "gross_output_all_regions": "Output after damages and abatement",
    "damages_all_regions": "Share of output left after damages",
    "aggregate_consumption": "Consumption",
    "utility_all_regions": "Utility",
}


def plot_episode(episode, panels=PANELS, columns: int = 4):
    """One panel per quantity over time, with a line for every region.

    `panels` maps names in the episode to titles; those it doesn't have are left out.
    Values are those after each step, so they are drawn at the year in which it ends.
    """
    episode = world_steps(episode)
    panels = {name: title for name, title in panels.items() if name in episode}
    fig, axes = _grid(len(panels), columns)
    for ax, (name, title) in zip(axes, panels.items()):
        if name == "global_temperature":
            _lines(ax, episode, episode[name], ["Atmosphere", "Deep ocean"])
        elif name == "global_carbon_mass":
            _lines(ax, episode, episode[name][:, :1])
        else:
            _lines(ax, episode, episode[name])
        if name.startswith("decisions."):
            ax.set_ylim(-0.03, 1.03)  # rates
        ax.set_title(title)
    _region_legend(fig, episode["rewards"].shape[1])
    return fig


def plot_trade(episode):
    """How much of its consumption each region imports, how much it exports, and from whom."""
    episode = world_steps(episode)
    gross = episode["gross_imports"]  # [step, importer, exporter]
    imports = episode["imports_minus_tariffs"].sum(axis=2)
    exports = gross.sum(axis=1)
    output = episode["gross_output_all_regions"]
    domestic = output - episode["investment_all_regions"] - exports
    consumed = np.maximum(domestic + imports, 1e-8)

    fig, axes = _grid(3, 3)
    _lines(axes[0], episode, 100 * imports / consumed)
    axes[0].set_title("Imports (% of consumption)")
    _lines(axes[1], episode, 100 * exports / output)
    axes[1].set_title("Exports (% of output)")

    partners = 100 * (episode["imports_minus_tariffs"] / consumed[:, :, None]).mean(0)
    n = len(partners)
    image = axes[2].imshow(partners, cmap=BLUES, vmin=0, aspect="auto")
    axes[2].set_title("Imports by origin, average (%)")
    axes[2].set_xlabel("From region")
    axes[2].set_ylabel("To region")
    axes[2].set_xticks(range(0, n, 1 if n <= 7 else 5))
    axes[2].set_yticks(range(0, n, 1 if n <= 7 else 5))
    axes[2].grid(False)
    if n <= 7:
        for (i, j), value in np.ndenumerate(partners):
            color = "white" if value > 0.6 * partners.max() else "#191919"
            axes[2].text(j, i, f"{value:.1f}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=axes[2])
    _region_legend(fig, n)
    return fig


def plot_training(returns, steps_per_iteration: int):
    """The mean episode return of every region during training, and its moving average.

    `returns` are the metrics of jaxnasium's `train`, {region: array [iteration]}.
    """
    fig, axes = _grid(len(returns), 4)
    for ax, (region, values) in zip(axes, returns.items()):
        values = np.asarray(values, dtype=float)
        steps = np.arange(1, len(values) + 1) * steps_per_iteration
        finished = ~np.isnan(values)  # iterations in which an episode ended
        steps, values = steps[finished], values[finished]
        window = max(1, len(values) // 50)
        ax.plot(steps, values, color=COLORS[0], linewidth=1, alpha=0.3)
        if len(values):
            smooth = np.convolve(values, np.ones(window) / window, "valid")
            ax.plot(steps[window - 1 :], smooth, color=COLORS[0], linewidth=2)
        ax.set_title(f"{region}: episode return")
        ax.set_xlabel("Environment steps")
    return fig


def _grid(num_panels, columns):
    columns = min(columns, num_panels)
    rows = -(-num_panels // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.6 * columns, 2.8 * rows),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.grid(color="#e8e8e8", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[num_panels:]:
        ax.set_visible(False)
    return fig, axes.flat


def _lines(ax, episode, values, labels=None):
    """`values` [step, line] over the years; many lines become gray, with their mean."""
    years = episode["current_simulation_year"]
    values = values.reshape(len(years), -1)
    if values.shape[1] > len(COLORS):
        ax.plot(years, values, color=GRAY, linewidth=0.8)
        ax.plot(years, values.mean(axis=1), color=COLORS[0], linewidth=2)
        return
    for i, line in enumerate(values.T):
        label = labels[i] if labels else None
        ax.plot(
            years, line, color=COLORS[i], linestyle=STYLES[i % 4], lw=2, label=label
        )
    if labels:
        ax.legend(frameon=False)


def _region_legend(fig, num_regions):
    if num_regions > len(COLORS):
        lines = [
            Line2D([], [], color=GRAY, lw=0.8),
            Line2D([], [], color=COLORS[0], lw=2),
        ]
        labels = ["Each region", "Mean over regions"]
    else:
        lines = [
            Line2D([], [], color=COLORS[i], linestyle=STYLES[i % 4], lw=2)
            for i in range(num_regions)
        ]
        labels = [f"Region {i}" for i in range(num_regions)]
    fig.legend(lines, labels, loc="outside lower center", ncols=8, frameon=False)
