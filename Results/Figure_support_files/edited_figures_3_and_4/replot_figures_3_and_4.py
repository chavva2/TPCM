# -*- coding: utf-8 -*-
"""Replot TPM Figures 3 and 4 from saved CSV outputs (Spyder-ready).

Place this script in the same directory as:
    tpm_master_publication_final_criticality_v3.py
    Results/

Expected files somewhere below Results/02_original:
    05_process_signatures/.../validation_and_process_metrics_raw.csv
       OR process_signature_N20_scenario_means.csv
    09_ablation/.../A0ABC_domain_summary.csv
       OR A0ABC_trial_domain_means.csv

Open this file in Spyder and press F5. No command-line arguments are needed.
The script only reads existing results; it does not rerun simulations.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# USER-EDITABLE SETTINGS
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "Results"
ORIGINAL_FOLDER_NAME = "02_original"
OUTPUT_DIR = SCRIPT_DIR / "edited_figures_3_and_4"

# Typography. Arial closely matches the existing figures; math remains italic.
FONT_FAMILY = "Arial"
BASE_FONT_SIZE = 11
TITLE_FONT_SIZE = 18
PANEL_TITLE_SIZE = 13
AXIS_LABEL_SIZE = 12
TICK_LABEL_SIZE = 10
LEGEND_SIZE = 10
PANEL_LETTER_SIZE = 15

# Output
DPI = 600
SAVE_PNG = True
SAVE_PDF = True
SAVE_TIFF = True
SHOW_FIGURES = True

# Domain order and colors used by the existing process-signature figure.
DOMAIN_ORDER = [
    "Mystical-Unitive",
    "Doctrinal-Reflective",
    "Devotional-Relational",
    "Visionary-Dream/Presence",
    "Charismatic-Prophetic",
]
DOMAIN_SHORT = {
    "Mystical-Unitive": "Mystical",
    "Doctrinal-Reflective": "Doctrinal",
    "Devotional-Relational": "Devotional",
    "Visionary-Dream/Presence": "Visionary",
    "Charismatic-Prophetic": "Charismatic",
}
DOMAIN_COLORS = {
    "Mystical-Unitive": "#4C72B0",
    "Doctrinal-Reflective": "#8172B2",
    "Devotional-Relational": "#55A868",
    "Visionary-Dream/Presence": "#CCB974",
    "Charismatic-Prophetic": "#C44E52",
}

# Ablation style matching the original A0/A/B/C figure.
VERSION_ORDER = ["A0", "A", "B", "C"]
VERSION_COLORS = {
    "A0": "#8C8C8C",
    "A":  "#4C72B0",
    "B":  "#55A868",
    "C":  "#C44E52",
}
VERSION_HATCHES = {"A0": "", "A": "/", "B": "\\", "C": "x"}

# Symbols follow Eqs. 31, 32, 39, and 40 in the paper.
# The plotted process-signature quantities are network averages, so bars are used
# on S and M. If you prefer the current caption's S_G and M_G, edit only here.
PROCESS_PANEL_TITLES = {
    "mean_network_synchrony": r"Mean temporal network synchrony, $\bar{S}$",
    "mean_network_metastability": r"Mean network metastability, $\bar{M}$",
    "dwell_balance": r"DMN--FPN dwell balance, $B_{\mathrm{DF}}$",
    "switch_rate": r"DMN--FPN switch rate, $s_r$",
}
PROCESS_YLABELS = {
    "mean_network_synchrony": r"Mean synchrony, $\bar{S}$",
    "mean_network_metastability": r"Mean metastability, $\bar{M}$",
    "dwell_balance": r"Dwell balance, $B_{\mathrm{DF}}$",
    "switch_rate": r"Switch rate, $s_r$ (Hz)",
}

ABLATION_PANEL_TITLES = {
    "switch_rate": r"DMN--FPN switch rate, $s_r$",
    "dwell_balance": r"DMN--FPN dwell balance, $B_{\mathrm{DF}}$",
    "dmn_mean_dwell": r"Mean DMN-led dwell duration, $\mu_{\mathrm{DMN}}$",
    "fpn_mean_dwell": r"Mean FPN-led dwell duration, $\mu_{\mathrm{FPN}}$",
}
ABLATION_YLABELS = {
    "switch_rate": r"Switch rate, $s_r$ (Hz)",
    "dwell_balance": r"Dwell balance, $B_{\mathrm{DF}}$",
    "dmn_mean_dwell": r"Mean DMN-led dwell, $\mu_{\mathrm{DMN}}$ (s)",
    "fpn_mean_dwell": r"Mean FPN-led dwell, $\mu_{\mathrm{FPN}}$ (s)",
}

# =============================================================================
# GENERAL HELPERS
# =============================================================================

def find_unique_file(root: Path, filenames):
    """Return the first uniquely located preferred filename below root."""
    for filename in filenames:
        matches = sorted(root.rglob(filename))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"Multiple copies of {filename} found; using:\n  {matches[0]}")
            return matches[0]
    names = ", ".join(filenames)
    raise FileNotFoundError(f"Could not find any of [{names}] below:\n{root}")


def normalize_domain(value):
    """Map full or shortened domain names to the manuscript's full labels."""
    text = str(value).strip()
    if text in DOMAIN_ORDER:
        return text
    lookup = {v.lower(): k for k, v in DOMAIN_SHORT.items()}
    if text.lower() in lookup:
        return lookup[text.lower()]
    for full in DOMAIN_ORDER:
        if text.lower() in full.lower() or full.lower() in text.lower():
            return full
    return text


def apply_common_axis_style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=1)
    ax.grid(False)


def save_figure(fig, stem):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / stem
    if SAVE_PNG:
        fig.savefig(path.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.08)
    if SAVE_PDF:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    if SAVE_TIFF:
        fig.savefig(path.with_suffix(".tif"), dpi=DPI, bbox_inches="tight",
                    pad_inches=0.08, pil_kwargs={"compression": "tiff_lzw"})


# =============================================================================
# FIGURE 3: PROCESS SIGNATURES
# =============================================================================

def load_process_scenario_means(process_root: Path):
    """Load saved scenario means, or calculate them from validation raw data."""
    try:
        path = find_unique_file(process_root, ["process_signature_N20_scenario_means.csv"])
        data = pd.read_csv(path)
        print(f"Figure 3 source:\n  {path}")
    except FileNotFoundError:
        path = find_unique_file(process_root, ["validation_and_process_metrics_raw.csv"])
        raw = pd.read_csv(path)
        print(f"Figure 3 source:\n  {path}")
        if "N_G" in raw.columns:
            raw = raw.loc[raw["N_G"] == 20].copy()
        needed = ["mean_network_synchrony", "mean_network_metastability",
                  "dwell_balance", "switch_rate"]
        missing = [c for c in needed if c not in raw.columns]
        if missing:
            raise KeyError(f"Figure 3 raw file is missing columns: {missing}")
        data = (raw.groupby(["scenario", "domain"], as_index=False)[needed]
                    .mean())

    data["domain"] = data["domain"].map(normalize_domain)
    if "N_G" in data.columns:
        data = data.loc[data["N_G"] == 20].copy()
    return data


def plot_process_signatures(original_root: Path):
    process_root = original_root / "05_process_signatures"
    data = load_process_scenario_means(process_root)
    metrics = ["mean_network_synchrony", "mean_network_metastability",
               "dwell_balance", "switch_rate"]
    missing = [c for c in metrics if c not in data.columns]
    if missing:
        raise KeyError(f"Process-signature table is missing columns: {missing}")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.8))
    axes = axes.ravel()
    x = np.arange(len(DOMAIN_ORDER))

    for panel, (ax, metric) in enumerate(zip(axes, metrics)):
        scenario_values = []
        means, sds = [], []
        for domain in DOMAIN_ORDER:
            values = data.loc[data["domain"] == domain, metric].dropna().to_numpy(float)
            if len(values) == 0:
                raise ValueError(f"No Figure 3 values found for domain {domain!r}")
            scenario_values.append(values)
            means.append(values.mean())
            sds.append(values.std(ddof=1) if len(values) > 1 else 0.0)

        ax.bar(x, means, yerr=sds,
               color=[DOMAIN_COLORS[d] for d in DOMAIN_ORDER],
               edgecolor="#555555", linewidth=1.0, alpha=0.68,
               error_kw={"ecolor": "black", "elinewidth": 1.3,
                         "capsize": 4, "capthick": 1.3}, zorder=1)

        # Deterministic offsets make all five scenario points visible.
        for i, (domain, values) in enumerate(zip(DOMAIN_ORDER, scenario_values)):
            offsets = np.linspace(-0.075, 0.075, len(values))
            ax.scatter(i + offsets, values, s=42,
                       facecolor=DOMAIN_COLORS[domain], edgecolor="#222222",
                       linewidth=1.0, zorder=3)

        ax.set_title(PROCESS_PANEL_TITLES[metric], fontsize=PANEL_TITLE_SIZE, pad=10)
        ax.set_ylabel(PROCESS_YLABELS[metric], fontsize=AXIS_LABEL_SIZE)
        ax.set_xticks(x)
        ax.set_xticklabels([DOMAIN_SHORT[d] for d in DOMAIN_ORDER],
                           rotation=28, ha="right")
        if metric == "dwell_balance":
            ax.axhline(0, color="#777777", linestyle="--", linewidth=1.1, zorder=0)
            ax.set_ylim(-1.05, 1.05)
        elif metric in ("mean_network_synchrony", "mean_network_metastability", "switch_rate"):
            ax.set_ylim(bottom=0)
        ax.text(-0.12, 1.06, chr(65 + panel), transform=ax.transAxes,
                fontsize=PANEL_LETTER_SIZE, fontweight="bold", va="bottom")
        apply_common_axis_style(ax)

    fig.suptitle(r"TPM process signatures at $N_G=20$",
                 fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.10,
                        top=0.91, wspace=0.28, hspace=0.48)
    save_figure(fig, "Figure_3_process_signatures_edited")
    return fig


# =============================================================================
# FIGURE 4: A0/A/B/C ABLATION
# =============================================================================

def load_ablation_summary(ablation_root: Path):
    """Load the saved domain summary, or reconstruct it from trial-domain means."""
    try:
        path = find_unique_file(ablation_root, ["A0ABC_domain_summary.csv"])
        summary = pd.read_csv(path)
        print(f"Figure 4 source:\n  {path}")
    except FileNotFoundError:
        path = find_unique_file(ablation_root, ["A0ABC_trial_domain_means.csv"])
        trial_domain = pd.read_csv(path)
        print(f"Figure 4 source:\n  {path}")
        metrics = ["switch_rate", "dwell_balance", "dmn_mean_dwell", "fpn_mean_dwell"]
        rows = []
        for (version, domain), group in trial_domain.groupby(["version", "domain"]):
            row = {"version": version, "domain": domain, "n_trials": len(group)}
            for metric in metrics:
                row[f"{metric}_mean"] = group[metric].mean()
                row[f"{metric}_ci95"] = 1.96 * group[metric].sem()
            rows.append(row)
        summary = pd.DataFrame(rows)
    summary["domain"] = summary["domain"].map(normalize_domain)
    return summary


def plot_ablation(original_root: Path):
    ablation_root = original_root / "09_ablation"
    summary = load_ablation_summary(ablation_root)
    metrics = ["switch_rate", "dwell_balance", "dmn_mean_dwell", "fpn_mean_dwell"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.8))
    axes = axes.ravel()
    x = np.arange(len(DOMAIN_ORDER))
    width = 0.18
    offsets = dict(zip(VERSION_ORDER, (-1.5*width, -0.5*width, 0.5*width, 1.5*width)))

    for panel, (ax, metric) in enumerate(zip(axes, metrics)):
        for version in VERSION_ORDER:
            means, ci95 = [], []
            for domain in DOMAIN_ORDER:
                row = summary.loc[(summary["version"] == version) &
                                  (summary["domain"] == domain)]
                if len(row) != 1:
                    raise ValueError(f"Expected one Figure 4 row for {version}, {domain}; found {len(row)}")
                means.append(float(row.iloc[0][f"{metric}_mean"]))
                ci95.append(float(row.iloc[0][f"{metric}_ci95"]))
            ax.bar(x + offsets[version], means, width,
                   yerr=ci95, label=version,
                   color=VERSION_COLORS[version], hatch=VERSION_HATCHES[version],
                   edgecolor="#222222", linewidth=0.9, alpha=0.92,
                   error_kw={"ecolor": "black", "elinewidth": 1.1,
                             "capsize": 3, "capthick": 1.1})

        ax.set_title(ABLATION_PANEL_TITLES[metric], fontsize=PANEL_TITLE_SIZE, pad=10)
        ax.set_ylabel(ABLATION_YLABELS[metric], fontsize=AXIS_LABEL_SIZE)
        ax.set_xticks(x)
        ax.set_xticklabels([DOMAIN_SHORT[d] for d in DOMAIN_ORDER],
                           rotation=28, ha="right")
        if metric == "dwell_balance":
            ax.axhline(0, color="#777777", linestyle="--", linewidth=1.1)
            ax.set_ylim(-1.05, 1.05)
        else:
            ax.set_ylim(bottom=0)
        ax.text(-0.12, 1.06, chr(65 + panel), transform=ax.transAxes,
                fontsize=PANEL_LETTER_SIZE, fontweight="bold", va="bottom")
        apply_common_axis_style(ax)

    # Single legend for the complete figure.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Model version", ncol=4,
               frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.936),
               fontsize=LEGEND_SIZE, title_fontsize=LEGEND_SIZE + 1)
    fig.suptitle("TPM A0/A/B/C cycling ablation",
                 fontsize=TITLE_FONT_SIZE, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.10,
                        top=0.84, wspace=0.28, hspace=0.48)
    save_figure(fig, "Figure_4_ablation_edited")
    return fig


# =============================================================================
# RUN BOTH FIGURES
# =============================================================================

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.size": BASE_FONT_SIZE,
    "axes.labelsize": AXIS_LABEL_SIZE,
    "axes.titlesize": PANEL_TITLE_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "it",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

if not RESULTS_DIR.exists():
    raise FileNotFoundError(
        f"Results folder not found:\n{RESULTS_DIR}\n\n"
        "Place this script in the same directory as the TPM code and Results folder."
    )

original_matches = sorted(RESULTS_DIR.rglob(ORIGINAL_FOLDER_NAME))
if not original_matches:
    raise FileNotFoundError(f"Could not find {ORIGINAL_FOLDER_NAME} below:\n{RESULTS_DIR}")
if len(original_matches) > 1:
    print("Multiple 02_original folders found; using:")
    print(f"  {original_matches[0]}")
ORIGINAL_ROOT = original_matches[0]

fig3 = plot_process_signatures(ORIGINAL_ROOT)
fig4 = plot_ablation(ORIGINAL_ROOT)

print("\nFinished. Edited figures saved to:")
print(f"  {OUTPUT_DIR}")
print("\nFigure 3 error bars: SD across the five scenario means in each domain.")
print("Figure 4 error bars: normal-approximation 95% CI (±1.96 SEM) across trial-level domain means.")

if SHOW_FIGURES:
    plt.show()
else:
    plt.close(fig3)
    plt.close(fig4)
