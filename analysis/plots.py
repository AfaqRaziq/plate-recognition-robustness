"""Robustness curves, restoration gain and Markdown tables from results/*.csv.

python -m analysis.plots
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from utils.config import load_config, resolve  # noqa: E402

LABELS = {
    "motion_blur": "Motion blur (kernel px)",
    "darkness": "Darkness (gamma)",
    "noise": "Gaussian noise (sigma)",
    "rotation": "Rotation (degrees)",
}
COLOURS = {"classical": "#d9822b", "deep": "#2f6fdf"}


def robustness_curves(df: pd.DataFrame, metric: str, path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)
    clean = df[df["degradation"] == "none"].set_index("pipeline")[metric]
    for ax, kind in zip(axes.flat, LABELS, strict=True):
        part = df[df["degradation"] == kind]
        for pipeline, colour in COLOURS.items():
            for restoration, style in ((False, "-"), (True, "--")):
                sel = part[(part["pipeline"] == pipeline) & (part["restoration"] == restoration)]
                if sel.empty:
                    continue
                sel = sel.sort_values("value")
                label = f"{pipeline}{' + restoration' if restoration else ''}"
                ax.plot(sel["value"], sel[metric], style, marker="o", color=colour, label=label)
            if pipeline in clean.index:
                ax.axhline(clean[pipeline], color=colour, lw=0.8, alpha=0.4)
        ax.set_title(LABELS[kind])
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(metric.replace("_", " "))
    axes[1, 0].set_ylabel(metric.replace("_", " "))
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{metric.replace('_', ' ').capitalize()} vs severity (thin line: clean image)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def restoration_gain(df: pd.DataFrame, path) -> pd.DataFrame:
    """Accuracy with minus without restoration, per pipeline and degradation (mean over levels)."""
    part = df[df["degradation"] != "none"]
    pivot = part.pivot_table(
        index=["pipeline", "degradation", "level"], columns="restoration", values="plate_accuracy"
    )
    pivot["gain"] = pivot[True] - pivot[False]
    gain = pivot.groupby(["pipeline", "degradation"])["gain"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(gain, x="degradation", y="gain", hue="pipeline", palette=COLOURS, ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("plate accuracy gain")
    ax.set_xlabel("")
    ax.set_title("What restoration buys back (mean over levels)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return gain.round(4)


def markdown(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    results = resolve(load_config(args.config)["paths"]["results"])
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    path = results / "robustness.csv"
    if path.exists():
        df = pd.read_csv(path)
        robustness_curves(df, "plate_accuracy", figures / "robustness_plate_accuracy.png")
        robustness_curves(df, "recall", figures / "robustness_detection_recall.png")
        gain = restoration_gain(df, figures / "restoration_gain.png")
        print("### Restoration gain\n\n" + markdown(gain) + "\n")
    else:
        print(f"{path} not found: run `python -m experiments.run_robustness`")

    for name in ("yolo_test", "subsets"):
        path = results / f"{name}.csv"
        if path.exists():
            print(f"### {name}\n\n{markdown(pd.read_csv(path))}\n")


if __name__ == "__main__":
    main()
