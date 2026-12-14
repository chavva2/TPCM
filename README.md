# TPCM: Computational Model of Religious and Spiritual Experiences

**Code, scenario ratings, and simulation outputs accompanying:**  
*A Computational and Neurophenomenological Model of Brain Mediation of Religious and Spiritual Experiences (RSEs)*  
**Authors:** Vishnuteja R. Chavva, Hemal P. Trivedi, Abdullah Ansar, Michael C. Barros, Ogonnaya Uma, and Patrick McNamara.  
**Manuscript status:** Prepared for submission to *Frontiers in Human Neuroscience*; citation and DOI to be added after publication.

## Overview

This repository contains a computational implementation of the **Tripartite Cycling Model (TPCM)** discussed by McNamara and Grafman (2024). It represents four abstract neural-network populations with coupled Kuramoto oscillators:

- **DMN:** default mode network
- **FPN:** frontoparietal network
- **SN:** salience network
- **VN:** visual/REM-associated network

Scenario-level **valence, arousal, and dominance (VAD)** inputs modulate oscillator frequencies. An adaptive subsystem changes DMN–FPN coupling and produces time-dependent leadership, switching, and dwell patterns. Analyses include network coherence, metastability, process signatures, VAD robustness, four-condition ablations, entropy–complexity measures, theory-informed phenomenological indices, and classification consistency. The model is **phenomenological**, not a fitted or independently validated biophysical model; category rules and several parameter choices are theory-informed.

## Repository contents

The paths below describe the manuscript-related files and the uploaded `Results` dataset structure. GitHub's live directory listing was not independently accessible when this README was prepared; confirm any additional top-level files against the repository.

| Path | Purpose |
| --- | --- |
| `tpm_master_publication_final_criticality_v3.py` | Main Python implementation: simulation, parameter selection, metrics, ablations, robustness analyses, and publication figures. |
| `spyder_mindfulness_figure.py` | Standalone Spyder-oriented script for a representative Mindfulness scenario figure; imports the main model script. |
| `original_rater_raw_ratings.csv` | Raw ratings for the original scenario set, used for VAD-related analyses. |
| `new_rater_raw_ratings.csv` | Raw ratings from the external-rater scenario set. |
| `Results/` | Saved outputs from the publication simulation suite. |
| `Results/TPM_publication_criticality_v3_full_suite_12jobs_20261029_192627.zip` | Archived full-suite results; may duplicate the extracted directory. |
| `Results/TPM_publication_criticality_v3_full_suite_12jobs_20261029_192627/` | Extracted results, arranged by analysis stage. |

### Results directory guide

All paths below are relative to `Results/TPM_publication_criticality_v3_full_suite_12jobs_20261029_192627/`.

| Directory | Contents and interpretation |
| --- | --- |
| `01_model_selection/original/lambda_CGG_selection/raw_data/` | Coarse and fine coupling searches, confirmation runs, summaries, and selected parameter record (`criticality_*`). |
| `02_original/02_ICC/raw_data/` | Inter-rater reliability outputs for the original ratings. |
| `02_original/03_coupling/raw_data/` | Coupling matrix used in the model. |
| `02_original/05_process_signatures/raw_data/` | Original-scenario trial-level validation/process metrics and scenario means. |
| `02_original/06_robustness_VAD/raw_data/` | VAD perturbation robustness, VAD-only benchmarks, and parameter-sweep results. |
| `02_original/07_entropy_complexity_dwell/raw_data/` | Entropy–complexity and time-scale-sensitive dwell metrics, including trial/domain and scenario summaries. |
| `02_original/08_phenomenology/raw_data/` | Unperturbed and perturbed phenomenological-index profiles, weights, and perturbation trials. |
| `02_original/09_ablation/raw_data/` | Four-condition cycling ablation, trial-level records, domain summaries, and paired factorial contrasts. |
| `02_original/scenario_set_used.csv` | Original scenario inputs used for that run. |
| `03_new_raters/` | Parallel ICC, coupling, process-signature, robustness, entropy–complexity, phenomenology, and ablation outputs for externally rated scenarios. |
| `03_new_raters/scenario_set_used.csv` | External-rater scenario inputs used for that run. |
| `04_comparisons/` | External-minus-original comparisons of ICC, process metrics, classification accuracy, time metrics, and ablation means. |
| `05_cache/original/` and `05_cache/new_raters/` | Cached intermediate feature, validation, robustness, and VAD-grid calculations. |

The main results include files named `validation_and_process_metrics_raw.csv`, `A0ABC_cycling_raw.csv`, `A0ABC_domain_summary.csv`, `vad_parameter_sweep_raw.csv`, and `phenomenological_profile_unperturbed.csv`. **Raw** files generally contain finer-grained records than **summary** files. Use the corresponding `scenario_set_used.csv` and run metadata to interpret them; do not assume that similarly named files from the two scenario sets are interchangeable.

### Four ablation conditions

- **A0:** Baseline oscillator frequencies with fixed coupling.
- **A:** VAD-dependent frequencies with fixed coupling.
- **B:** Baseline frequencies with adaptive cycling.
- **C:** VAD-dependent frequencies with adaptive cycling.

These comparisons help isolate the contributions of affect-dependent frequency changes and adaptive DMN–FPN coupling to simulated temporal organization.

## Downloading the complete data with Git LFS

Several raw CSV files and the ZIP archive exceed GitHub's ordinary file-size recommendations or limits. They are stored using **Git Large File Storage (Git LFS)**. Install Git LFS before cloning or retrieving the data.

On macOS with MacPorts:

```bash
sudo port install git-lfs
git lfs install
```

Clone and retrieve the actual large-file contents:

```bash
git clone https://github.com/chavva2/TPCM.git
cd TPCM
git lfs pull
```

To confirm tracked large files:

```bash
git lfs ls-files
```

Downloading the repository as a ZIP from the GitHub website may not be equivalent to a Git LFS-enabled clone. If an expected CSV appears to contain a short `version https://git-lfs.github.com/spec/v1` pointer rather than data rows, run `git lfs pull`.

## Software requirements

The main Python script imports **NumPy**, **pandas**, and **Matplotlib**; it also supports analyses using **scikit-learn**. Use a dedicated Python environment and record package versions for an exact rerun.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib scikit-learn
```

No exact pinned dependency versions are asserted here. The historical run environment should be recorded separately if exact computational reproducibility is required.

## Running the model

From the repository root, first inspect the actual command-line options:

```bash
python tpm_master_publication_final_criticality_v3.py --help
```

A short smoke test:

```bash
python tpm_master_publication_final_criticality_v3.py --mode quick
```

Full analysis for the original scenarios (computationally expensive):

```bash
python tpm_master_publication_final_criticality_v3.py --mode full --scenario-set original --jobs 12
```

Full analysis for the external-rater scenarios:

```bash
python tpm_master_publication_final_criticality_v3.py --mode full --scenario-set new-rater --jobs 12
```

Other supported modes include `coupling`, `ablation`, `features`, `time-metrics`, `icc`, `phenom-unperturbed`, `phenom-perturbed`, `robust-vad`, `rerun-both`, and `compare-ablation`. The script's `--help` output is authoritative for their required arguments. The default oscillator count is **20 per network** (`--nper 20`); the main script also exposes trial-count and output-directory settings. Do not assume the defaults reproduce every saved publication run without checking its metadata and exact command configuration.

For the representative Mindfulness figure, place `spyder_mindfulness_figure.py` alongside the main script, review its user settings, and run it in Spyder. The script contains its own scenario, trial-count, and coupling settings, which should be checked against the final manuscript before use.

## Reproducing the manuscript analyses

1. **Retrieve data:** Clone with Git LFS and confirm the large CSVs contain real data.
2. **Inspect recorded outputs:** Start with `01_model_selection`, then compare `02_original` and `03_new_raters`.
3. **Match scenarios:** Check each `scenario_set_used.csv` against the appropriate raw rater input.
4. **Inspect primary dynamics:** Use `05_process_signatures` and `09_ablation` for switching, dwell, and coupling comparisons.
5. **Inspect supporting analyses:** Use `06_robustness_VAD`, `07_entropy_complexity_dwell`, and `08_phenomenology`.
6. **Compare scenario sets:** Use `04_comparisons` for external-minus-original summaries.
7. **Rerun if needed:** Execute the relevant mode of the main script, retaining run settings, random seeds, software versions, and generated metadata.

The saved outputs are the intended reference for manuscript figures and reported statistics. Re-running stochastic simulations may not reproduce identical rows unless the original seeds, settings, code revision, and software environment are matched.

## Scientific interpretation and limitations

- The four oscillator populations are abstract proxies, not direct reconstructions of measured brain activity or functional connectivity.
- Network phase-velocity measures should not be equated with neuroimaging activation.
- The five RSE categories are theory-informed domains, not a validated exhaustive taxonomy.
- VAD-informed classification and model selection can make original-scenario classification accuracy partly an internal-consistency measure rather than independent out-of-sample validation.
- The external-rater analyses probe sensitivity to independently assigned inputs; temporal-pattern robustness and exact-label accuracy should be distinguished.
- Entropy–complexity and phenomenological-index profiles characterize simulated quantities and do not establish corresponding biological biomarkers.

## Reference and citation

**Conceptual framework:** McNamara, P., and Grafman, J. (2024). *Advances in brain and religion studies: a review and synthesis of recent representative studies.* Frontiers in Human Neuroscience, 18, 1495565. https://doi.org/10.3389/fnhum.2024.1495565

**Computational manuscript:** Chavva, V. R., Trivedi, H. P., Ansar, A., Barros, M. C., Uma, O., and McNamara, P. *A Computational and Neurophenomenological Model of Brain Mediation of Religious and Spiritual Experiences (RSEs).* Manuscript prepared for submission. Update this citation once the paper is published.

For reproducibility, cite the paper and record the exact Git commit hash (`git rev-parse HEAD`) used to retrieve the code and data.

## Data use and contact

The repository is intended to support inspection and reproducibility of the computational analyses. Before redistributing or reusing raw rater data, check the repository's license and any applicable participant-consent or data-sharing restrictions. **No license is implied by this README.**

For questions, use the GitHub repository's Issues page or contact the corresponding author, **Vishnuteja R. Chavva**, through the manuscript's listed correspondence details.
