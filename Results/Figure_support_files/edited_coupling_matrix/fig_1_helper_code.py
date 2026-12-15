# ============================================================
# Figure 1: TPCM Coupling Architecture
# Reproduce original figure with corrected title
# ============================================================

from pathlib import Path
import matplotlib.axes
import tpm_master_publication_final_criticality_v3 as tpm

# Output directory: same folder as this script
OUTPUT_DIR = Path(__file__).resolve().parent

# Preserve the original Matplotlib title function
original_set_title = matplotlib.axes.Axes.set_title

def corrected_set_title(self, label, *args, **kwargs):
    label = label.replace(
        "TPM coupling architecture",
        "TPCM coupling architecture"
    )
    return original_set_title(self, label, *args, **kwargs)

# Temporarily correct the title
matplotlib.axes.Axes.set_title = corrected_set_title

try:
    tpm.plot_coupling_matrix(
        outdir=OUTPUT_DIR,
        cintra=2.1
    )
finally:
    # Restore original Matplotlib behavior
    matplotlib.axes.Axes.set_title = original_set_title

print("Figure 1 successfully regenerated!")

