# -*- coding: utf-8 -*-
"""Recreate the original TPM perturbed phenomenology heat map with only its title changed.

Place this script in the same folder as the Results directory, open in Spyder,
and press F5. The script recursively locates the original-scenario CSV:
02_original/08_phenomenology/raw_data/phenomenological_profile_perturbed_mean.csv

All formatting below is copied from plot_phenomenology() in
`tpm_master_publication_final_criticality_v3.py`. The only intentional visual
changes are the shortened title and mathematical x-axis index labels.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Only intended change
NEW_TITLE = "Phenomenological profiles"

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "Results"
TARGET_FILENAME = "phenomenological_profile_perturbed_mean.csv"

if not RESULTS_DIR.exists():
    raise FileNotFoundError(
        f"Results folder not found:\n{RESULTS_DIR}\n\n"
        "Place this script in the same folder as the Results directory."
    )

# Search specifically inside the original-scenario phenomenology stage.
all_matches = sorted(RESULTS_DIR.rglob(TARGET_FILENAME))
matches = [p for p in all_matches if "02_original" in p.parts and "08_phenomenology" in p.parts]

if not matches:
    raise FileNotFoundError(
        f"Could not find {TARGET_FILENAME} under an "
        "02_original/08_phenomenology folder inside:\n"
        f"{RESULTS_DIR}"
    )

if len(matches) > 1:
    print("Multiple matching original-run CSV files were found:")
    for i, path in enumerate(matches, start=1):
        print(f"  {i}. {path}")
    raise RuntimeError(
        "More than one original phenomenology CSV was found. Set CSV_PATH "
        "manually to the desired file to avoid using the wrong run."
    )

CSV_PATH = matches[0]
print(f"Using saved matrix:\n{CSV_PATH}")

# The CSV was written by mean_heat.to_csv(...), with domain names as row labels.
heat = pd.read_csv(CSV_PATH, index_col=0)

# Constants copied from the TPM code.
LABELS = (
    "Devotional-Relational",
    "Doctrinal-Reflective",
    "Mystical-Unitive",
    "Visionary-Dream/Presence",
    "Charismatic-Prophetic",
)
INDEX_ORDER = ("I_Dev", "I_Doc", "I_Mys", "I_Vis", "I_Char")
y_domain_labels = ["Devotional", "Doctrinal", "Mystical", "Visionary", "Charismatic"]
x_index_labels = [
    r"$I_{Dev}$",
    r"$I_{Doc}$",
    r"$I_{Mys}$",
    r"$I_{Vis}$",
    r"$I_{Char}$",
]

missing_rows = [name for name in LABELS if name not in heat.index]
missing_columns = [name for name in INDEX_ORDER if name not in heat.columns]
if missing_rows or missing_columns:
    raise ValueError(
        "The CSV does not match the TPM phenomenology matrix.\n"
        f"Missing rows: {missing_rows}\nMissing columns: {missing_columns}"
    )

# This block reproduces plot_phenomenology() exactly, except for NEW_TITLE.
ordered = heat.reindex(LABELS)[list(INDEX_ORDER)]
values = ordered.to_numpy(dtype=float)
maximum = max(float(np.nanmax(np.abs(values))), 0.05)

fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
image = ax.imshow(
    values,
    cmap="RdBu_r",
    vmin=-maximum,
    vmax=maximum,
    aspect="auto",
    interpolation="nearest",
)
ax.set_xticks(
    np.arange(5),
    x_index_labels,
    rotation=0,
    ha="center",
)
ax.set_yticks(np.arange(5), y_domain_labels)
ax.set_xlabel("Phenomenological index", fontsize=12, labelpad=10)
ax.set_ylabel("RSE domain", fontsize=12, labelpad=10)
ax.set_title(NEW_TITLE, fontsize=15, pad=14)
ax.tick_params(axis="both", labelsize=10, length=4, width=0.9, pad=5)
for spine in ax.spines.values():
    spine.set_linewidth(1.0)
colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.045)
colorbar.set_label(
    "Normalized mean z-scored index",
    fontsize=11,
    rotation=90,
    labelpad=13,
)
colorbar.ax.tick_params(labelsize=9)

# Save beside the original figure, using a new stem so nothing is overwritten.
OUTPUT_DIR = CSV_PATH.parent.parent / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STEM = OUTPUT_DIR / "phenomenological_profile_perturbed_mean_title_and_labels_edited"

fig.savefig(STEM.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.10)
fig.savefig(STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.10)
fig.savefig(
    STEM.with_suffix(".tif"),
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.10,
    pil_kwargs={"compression": "tiff_lzw"},
)

print("\nFinished. The title and x-axis index labels were changed; all other plotting settings were preserved.")
print(f"Saved to:\n{OUTPUT_DIR}")
plt.show()
