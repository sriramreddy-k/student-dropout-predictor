"""Draw the charts used in the README. Run after training:  python -m dropout.charts"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from . import config, data, explain

BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 160, "savefig.bbox": "tight"})


def bars(series: pd.Series, title: str, note: str, file: str, fmt="{:.0%}", colors=BLUE) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(series) + 1.3))
    ax.barh(series.index, series.values, color=colors, height=0.62)
    ax.invert_yaxis()
    for i, v in enumerate(series.values):
        ax.annotate(fmt.format(v), (v, i), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
    ax.set_xlim(0, series.max() * 1.12)
    finish(fig, ax, title, note, file)


def finish(fig, ax, title, note, file):
    ax.annotate(title, (0, 1), xycoords=("figure fraction", "axes fraction"), xytext=(0, 28),
                textcoords="offset points", fontsize=14, fontweight="bold")
    ax.annotate(note, (0, 1), xycoords=("figure fraction", "axes fraction"), xytext=(0, 10),
                textcoords="offset points", color=SOFT)
    fig.savefig(config.FIGURES / file); plt.close(fig)


def main() -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    df = data.load()
    y = data.target(df)
    train, _ = data.split(df)

    by_course = y.groupby(df.Course.map(data.COURSES)).agg(["mean", "size"]).sort_values("mean", ascending=False)
    by_course.index = [f"{c} ({n})" for c, n in zip(by_course.index, by_course["size"])]
    bars(by_course["mean"], "Dropout rate by course", f"Number of students in brackets. Overall rate {y.mean():.0%}.",
         "dropout_by_course.png")

    X = data.features(df, "after_sem1")
    seen = X["No units recorded sem 1"] == 0
    names = ["Passed none", "Up to half", "Over half, up to 80%", "Over 80%, not all", "Passed all"]
    band = pd.cut(X.loc[seen, "Pass rate sem 1"], [-0.01, 0, 0.5, 0.8, 0.9999, 1], labels=names)
    rate = y[seen].groupby(band, observed=True).agg(["mean", "size"])
    rate.index = [f"{b} ({n})" for b, n in zip(rate.index, rate["size"])]
    bars(rate["mean"], "Dropout rate by share of semester 1 units passed",
         f"Number of students in brackets. Leaves out {int((~seen).sum())} students with no units recorded.",
         "dropout_by_pass_rate.png")

    saved = joblib.load(config.MODEL_FILE)
    model = saved["model"]
    Xt = data.features(train, saved["stage"])
    ready = model.named_steps["prepare"].transform(Xt)
    values = shap.LinearExplainer(model.named_steps["model"], shap.maskers.Independent(ready, len(ready))).shap_values(ready)
    groups = [explain.group_of(explain._source_column(n)) for n in model.named_steps["prepare"].get_feature_names_out()]
    strength = pd.DataFrame(values).T.groupby(groups).sum().T.abs().mean().sort_values(ascending=False)
    bars(strength, "What moves the model's score most", "Average size of the SHAP value (log-odds), related columns added together.",
         "shap_importance.png", "{:.2f}")

    pred = pd.read_csv(config.REPORTS / "test_predictions.csv")
    pred["bin"] = pd.cut(pred.probability, [i / 10 for i in range(11)], include_lowest=True)
    cal = pred.groupby("bin", observed=True).agg(p=("probability", "mean"), a=("actual", "mean"), n=("actual", "size"))
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.plot([0, 1], [0, 1], color=SOFT, lw=1, ls=(0, (4, 4)))
    ax.annotate("Perfect match", (0.17, 0.17), xytext=(6, -14), textcoords="offset points", color=SOFT)
    ax.plot(cal.p, cal.a, color=BLUE, lw=2, marker="o", ms=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Risk the model gave", ylabel="Share who really dropped out")
    ax.xaxis.set_major_formatter("{x:.0%}"); ax.yaxis.set_major_formatter("{x:.0%}")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    finish(fig, ax, "Can you trust the percentages?", f"{len(pred)} test students, grouped by predicted risk.", "calibration.png")
    print("Saved 4 charts to reports/figures")


if __name__ == "__main__":
    main()
