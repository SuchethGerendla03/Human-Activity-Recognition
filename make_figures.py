"""Step 4: figures -> figures/fig1-fig5 (.png for documents, .pdf for print quality). Error bars = sd over folds."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from config import ACTIVITIES, FACTORS, FIG_DIR, FS, LEVELS, RESULTS_DIR, ROTATION_DEG, SAMPLING_K  # noqa: E402
from models import MODELS  # noqa: E402

WIDTH = 7.08                                       # inches: A4 minus 1.5 cm margins
INK, GREY = "#0b0b0b", "#52514e"
MODEL_STYLE = dict(zip(MODELS, [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]))
ACTIVITY_STYLE = dict(zip(ACTIVITIES.values(), [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"),
                                                ("#eda100", "D"), ("#e87ba4", "v"), ("#008300", "P")]))
BLUES = LinearSegmentedColormap.from_list("blues", ["#f7fbff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
TITLE = {"rotation": "Phone orientation", "sampling": "Sampling rate", "sensor": "Cheap sensor"}
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 3.5, "pdf.fonttype": 42,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def level_label(factor, level):
    if factor == "rotation":
        return f"{ROTATION_DEG.get(level, 0)}°"
    if factor == "sampling":
        return f"{FS / SAMPLING_K.get(level, 1):.3g} Hz"
    return f"L{level}" if level else "ideal"


def curve(res, model, train_set, factor, metric="accuracy"):
    """(6 levels, 10 folds): level 0 = the clean test set, then the factor's levels 1-5."""
    d = res[(res.model == model) & (res.train_set == train_set)]
    tests = [d[d.test_factor == "clean"]] + [d[(d.test_factor == factor) & (d.test_level == lv)] for lv in LEVELS]
    return np.vstack([t.sort_values("fold")[metric].to_numpy() for t in tests])


def severity_axis(ax, factor, xlabel=True, chance=True):
    ax.set_xticks(range(6), [level_label(factor, lv) for lv in range(6)])
    if xlabel:
        ax.set_xlabel(f"{TITLE[factor].lower()} severity")
    if chance:
        ax.axhline(100 / 6, color=GREY, lw=0.8, ls=":", zorder=0)                 # chance accuracy (6 classes)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


def fig1_degradation_curves(res):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.05), sharey=True)
    for ax, factor in zip(axes, FACTORS):
        for m, (color, marker) in MODEL_STYLE.items():
            a = curve(res, m, "clean", factor) * 100
            ax.errorbar(range(6), a.mean(1), a.std(1, ddof=1), color=color, marker=marker, capsize=2, elinewidth=0.8, label=m)
        severity_axis(ax, factor)
        ax.set_title(TITLE[factor], loc="left")
    axes[0].set(ylabel="accuracy (%)", ylim=(0, 100))
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 0.2), frameon=False)
    axes[1].text(0, 100 / 6 + 2, "chance", fontsize=6, color=GREY)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "fig1_degradation_curves")


def fig2_per_activity(res, model="SVM"):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.9), sharey=True)
    for ax, factor in zip(axes, FACTORS):
        for act, (color, marker) in ACTIVITY_STYLE.items():
            ax.plot(range(6), curve(res, model, "clean", factor, f"f1_{act}").mean(1), color=color, marker=marker,
                    label=act.capitalize())
        severity_axis(ax, factor, chance=False)
        ax.set_title(TITLE[factor], loc="left")
    axes[0].set(ylabel=f"F1 per activity ({model})", ylim=(0, 1.02))
    axes[0].legend(loc="lower left", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.6)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "fig2_per_activity")


def heatmap(ax, mat, xticks, yticks, bold=None, fontsize=6):
    ax.imshow(mat, cmap=BLUES, vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(mat):
        if v >= 0.5:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=fontsize, color="white" if v > 55 else INK,
                    fontweight="bold" if bold is not None and bold[i, j] else "normal")
    ax.set_xticks(range(len(xticks)), xticks)
    ax.set_yticks(range(len(yticks)), yticks)
    ax.grid(False)
    ax.spines[:].set_visible(False)


def fig3_confusion(conf, model="SVM"):
    names, short = list(ACTIVITIES.values()), ["WALK", "UP", "DOWN", "SIT", "STAND", "LAY"]
    fig, axes = plt.subplots(1, 3, figsize=(5.0, 1.95))
    for ax, (factor, level) in zip(axes, [("clean", 0), ("rotation", 4), ("sampling", 5)]):
        d = conf[(conf.model == model) & (conf.train_set == "clean") & (conf.test_factor == factor) & (conf.test_level == level)]
        cm = np.array([[d[f"{t}->{p}"].sum() for p in names] for t in names], float)
        heatmap(ax, 100 * cm / cm.sum(1, keepdims=True), short, short if ax is axes[0] else [], fontsize=5.8)
        ax.tick_params(axis="x", rotation=90)
        ax.set_title("clean test" if factor == "clean" else f"{TITLE[factor].lower()}: {level_label(factor, level)}", fontsize=7.5)
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("true activity")
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, "fig3_confusion")


def fig4_training_strategies(res):
    regimes = [("clean", "trained clean", "#8a8984", (0, (4, 2)), "o"),
               ("without", "trained without this factor", "#e34948", "-", "^"),
               ("mixed", "trained mixed", "#4a3aa7", "-", "s")]
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 3.55), sharex="col", sharey=True)
    for r, m in enumerate(MODELS):
        for c, factor in enumerate(FACTORS):
            ax = axes[r, c]
            for key, label, color, ls, marker in regimes:
                a = curve(res, m, f"without_{factor}" if key == "without" else key, factor) * 100
                ax.errorbar(range(6), a.mean(1), a.std(1, ddof=1), color=color, ls=ls, marker=marker, capsize=1.5,
                            elinewidth=0.7, label=label)
            severity_axis(ax, factor, xlabel=r == 2)
            if r == 0:
                ax.set_title(TITLE[factor], loc="left")
        axes[r, 0].set_ylabel(f"{m}\naccuracy (%)")
    axes[0, 0].set_ylim(0, 100)
    axes[0, 1].legend(loc="lower left", bbox_to_anchor=(0, 0.2), frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.4)
    save(fig, "fig4_training_strategies")


def fig5_rotation_grid(res):
    fig, axes = plt.subplots(1, 3, figsize=(5.2, 1.75))
    degrees = [str(ROTATION_DEG.get(lv, 0)) for lv in range(6)]
    for ax, m in zip(axes, MODELS):
        mat = np.vstack([curve(res, m, "clean" if lv == 0 else f"rotation_{lv}", "rotation").mean(1)
                         for lv in range(6)]) * 100                   # rows = training rotation, cols = test
        heatmap(ax, mat, degrees, [d + "°" for d in degrees] if ax is axes[0] else [], bold=mat >= mat.max(0))
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(m, fontsize=7.5)
        ax.set_xlabel("test rotation (°)")
    axes[0].set_ylabel("training rotation")
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, "fig5_rotation_grid")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(RESULTS_DIR / "results.csv")
    fig1_degradation_curves(res)
    fig2_per_activity(res)
    fig3_confusion(pd.read_csv(RESULTS_DIR / "confusion.csv"))
    fig4_training_strategies(res)
    fig5_rotation_grid(res)
    print(f"figures -> {FIG_DIR}")
