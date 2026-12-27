"""Generate EDA figures for the NHIS sleep and mental-health analysis."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "src"
FIGURE_DIR = PROJECT_DIR / "figures" / "eda"

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from config import DATA_FILE, FEATURES, SOURCE_COLUMNS
from data_processing import load_analysis_data


FEATURE_LABELS = {
    "LSATIS4": "Life satisfaction",
    "ANXFREQ": "Anxiety frequency",
    "ANXLEVEL": "Anxiety level",
    "DEPFREQ": "Depression frequency",
    "DEPLEVEL": "Depression level",
    "SAD": "Felt sad",
    "NERVOUS": "Felt nervous",
    "RESTLESS": "Felt restless",
    "HOPELESS": "Felt hopeless",
    "EFFORT": "Everything was an effort",
    "WORTHLESS": "Felt worthless",
    "SUPPORT": "Social support",
    "LONELY": "Loneliness",
}

COLORS = {
    "blue": "#31688e",
    "teal": "#21918c",
    "gold": "#e6ab02",
    "red": "#d95f02",
}

def configure_plot_style() -> None:
    """Set a consistent style for all exported figures."""

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#27364b",
            "text.color": "#1d2939",
            "font.size": 10,
        }
    )


def load_raw_data() -> pd.DataFrame:
    """Read requested raw fields before the project cleaning rules are applied."""

    raw = pd.read_csv(DATA_FILE, usecols=SOURCE_COLUMNS)
    return raw.rename(columns=lambda column: column.removesuffix("_A"))


def save_figure(fig: plt.Figure, name: str, report: PdfPages) -> None:
    """Save a figure as a PNG and append it to the combined PDF report."""

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=180, bbox_inches="tight")
    report.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_age_distribution(data: pd.DataFrame, report: PdfPages) -> None:
    ages = data["AGEP"].dropna()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(
        ages,
        bins=np.arange(17.5, 66.5, 1),
        color=COLORS["blue"],
        edgecolor="white",
    )
    ax.set(
        xlabel="Age (years)",
        ylabel="Respondents",
        title="Age distribution (18-65 years)",
        xlim=(17.5, 65.5),
    )
    ax.text(.99, .95, f"n = {len(ages):,}", transform=ax.transAxes, ha="right", va="top")
    save_figure(fig, "age_distribution", report)


def plot_sleep_distribution(data: pd.DataFrame, report: PdfPages) -> None:
    counts = data["SLPHOURS"].value_counts().reindex(range(1, 25), fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(counts.index, counts.values, color=COLORS["teal"], width=.82)
    ax.set(
        xticks=range(1, 25),
        xlabel="Usual sleep duration (hours)",
        ylabel="Respondents",
        title="Sleep-duration distribution",
    )
    save_figure(fig, "sleep_duration_distribution_eda", report)


def plot_response_distribution(data: pd.DataFrame, feature: str, report: PdfPages) -> None:
    values = data[feature].dropna()
    levels = sorted(values.unique())
    counts = values.value_counts().reindex(levels, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar([str(level) for level in levels], counts.values, color=COLORS["blue"])
    ax.bar_label(bars, labels=[f"{count:,}" for count in counts.values], padding=2, fontsize=8)
    ax.set(
        xlabel="Response code (ordered)",
        ylabel="Respondents",
        title=f"Response distribution - {FEATURE_LABELS[feature]}",
    )
    ax.margins(y=.14)
    save_figure(fig, f"response_{feature.lower()}", report)


def plot_sleep_by_response(data: pd.DataFrame, feature: str, report: PdfPages) -> None:
    levels = sorted(data[feature].dropna().unique())
    groups = [data.loc[data[feature] == level, "SLPHOURS"].dropna().to_numpy() for level in levels]
    nonempty = [(level, values) for level, values in zip(levels, groups) if len(values)]
    labels = [str(level) for level, _ in nonempty]
    sample_sizes = [len(values) for _, values in nonempty]

    fig, ax = plt.subplots(figsize=(max(7.5, len(labels) * .95), 4.8))
    ax.boxplot(
        [values for _, values in nonempty],
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#8ecae6", "edgecolor": COLORS["blue"]},
        medianprops={"color": COLORS["red"], "linewidth": 1.8},
        whiskerprops={"color": COLORS["blue"]},
        capprops={"color": COLORS["blue"]},
    )

    label_height = max(24.5, float(data["SLPHOURS"].max()) + 1)
    for position, sample_size in enumerate(sample_sizes, start=1):
        ax.text(position, label_height, f"n={sample_size:,}", ha="center", va="bottom", fontsize=7)

    ax.set(
        xlabel="Response code (ordered)",
        ylabel="Usual sleep duration (hours)",
        title=f"Sleep duration by {FEATURE_LABELS[feature].lower()}",
        ylim=(0, label_height + 2),
    )
    save_figure(fig, f"sleep_by_{feature.lower()}", report)


def plot_sleep_by_age_band(data: pd.DataFrame, report: PdfPages) -> None:
    bands = pd.cut(data["AGEP"], bins=[17, 29, 44, 65], labels=["18-29", "30-44", "45-65"])
    groups = [data.loc[bands == band, "SLPHOURS"].dropna().to_numpy() for band in bands.cat.categories]
    labels = [f"{band}\n(n={len(values):,})" for band, values in zip(bands.cat.categories, groups)]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.boxplot(
        groups,
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#9bd3c7", "edgecolor": COLORS["teal"]},
        medianprops={"color": COLORS["red"], "linewidth": 1.8},
    )
    ax.set(
        title="Sleep duration by age band",
        ylabel="Usual sleep duration (hours)",
        xlabel="Age band",
    )
    save_figure(fig, "sleep_by_age_band", report)


def plot_age_sleep_heatmap(data: pd.DataFrame, report: PdfPages) -> None:
    """Show respondent counts for each whole-year age and whole-hour sleep bin."""

    scatter_data = data[["AGEP", "SLPHOURS"]].dropna()
    counts, age_edges, sleep_edges = np.histogram2d(
        scatter_data["AGEP"],
        scatter_data["SLPHOURS"],
        bins=[np.arange(17.5, 66.5, 1), np.arange(0.5, 25.5, 1)],
    )

    heatmap = np.ma.masked_where(counts.T == 0, counts.T)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    image = ax.pcolormesh(
        age_edges,
        sleep_edges,
        heatmap,
        cmap=cmap,
        norm=matplotlib.colors.LogNorm(vmin=1, vmax=max(1, counts.max())),
        shading="flat",
    )
    ax.set(
        xlabel="Age (years)",
        ylabel="Usual sleep duration (hours)",
        title="Respondent counts by age and sleep duration",
        xlim=(17.5, 65.5),
        ylim=(0.5, 24.5),
        xticks=range(18, 66, 4),
        yticks=range(1, 25),
    )
    fig.colorbar(image, ax=ax, label="Respondents (log scale)")
    ax.text(
        .99,
        .97,
        f"Complete pairs: n = {len(scatter_data):,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#475467",
    )
    save_figure(fig, "age_vs_sleep_heatmap", report)


def plot_raw_missingness(raw: pd.DataFrame, report: PdfPages) -> None:
    missing = raw.isna().sum().sort_values(ascending=True)
    nonresponse = pd.Series({column: raw[column].isin([7, 8, 9]).sum() for column in raw.columns})
    positions = np.arange(len(missing))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(positions, missing.values, color="#b8c4d6", label="Blank / NA")
    ax.barh(
        positions,
        nonresponse.reindex(missing.index).values,
        left=missing.values,
        color=COLORS["gold"],
        label="NHIS codes 7/8/9",
    )
    ax.set_yticks(positions, labels=missing.index)
    ax.set(xlabel="Raw records", title="Raw-data missingness and nonresponse codes")
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, "raw_missingness", report)


def plot_spearman_heatmap(data: pd.DataFrame, report: PdfPages) -> None:
    features = [*FEATURES, "SLPHOURS"]
    correlation = data[features].corr(method="spearman", min_periods=2)

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(features)), features, rotation=50, ha="right")
    ax.set_yticks(range(len(features)), features)
    for row in range(len(features)):
        for column in range(len(features)):
            value = correlation.iloc[row, column]
            text_color = "white" if abs(value) > .55 else "#243447"
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7, color=text_color)
    fig.colorbar(image, ax=ax, shrink=.78, label="Spearman correlation")
    ax.set_title(
        "Ordinal features and sleep duration (Spearman)\n"
        "Descriptive summary: response codes may not have equal intervals",
        pad=14,
    )
    save_figure(fig, "spearman_feature_heatmap", report)


def generate_eda() -> None:
    """Load the raw and cleaned samples, then export every EDA figure."""

    configure_plot_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data()
    data, _, _ = load_analysis_data()

    report_path = FIGURE_DIR / "eda_report.pdf"
    with PdfPages(report_path, metadata={"Title": "NHIS Sleep and Mental Health EDA"}) as report:
        plot_age_distribution(data, report)
        plot_sleep_distribution(data, report)

        for feature in FEATURES:
            plot_response_distribution(data, feature, report)
            plot_sleep_by_response(data, feature, report)

        plot_sleep_by_age_band(data, report)
        plot_age_sleep_heatmap(data, report)
        plot_raw_missingness(raw, report)
        plot_spearman_heatmap(data, report)

    print(f"Created EDA figures for {len(data):,} cleaned respondents in {FIGURE_DIR}")
    print(f"Combined report: {report_path}")


if __name__ == "__main__":
    generate_eda()
