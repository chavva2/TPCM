#!/usr/bin/env python3
"""
TPM MASTER PUBLICATION SUITE
============================

A single, standalone, GitHub-ready implementation that consolidates the final
model, metrics, ablations, and publication figures from:

* tpm_publication_suite_v7.py
* tpm_publication_suite_v7_2.py
* tpm_publication_suite_v9_final.py
* tpm_ablation_standalone_v11.py

The code is written as a readable scientific workflow. A new reader can begin
at ``main()`` near the bottom and follow the stages in order.

Model summary
-------------
Twenty-five religious/spiritual-experience scenarios are represented by
Valence, Arousal, and Dominance (VAD). VAD values perturb the characteristic
frequencies of four populations of Kuramoto oscillators:

    DMN : default mode network
    FPN : frontoparietal network
    SN  : salience network
    VN  : REM-associated visual network

An adaptive DMN/FPN subsystem changes within-network coupling over time. The
model returns phase-velocity activation, synchrony, metastability, DMN/FPN
switching and dwell statistics, entropy-complexity measures, classification,
and normalized phenomenological indices.

Important interpretation
------------------------
This is a phenomenological model, not a fitted biophysical brain model. The VAD
coefficients, coupling coefficients, classifier rules, and index weights are
explicit theory-based assumptions. Outputs should therefore be described as
internal consistency and mechanistic predictions until independently validated.

Examples
--------
Quick smoke test:
    python tpm_master_publication_suite.py --mode quick

Publication-oriented run (computationally expensive):
    python tpm_master_publication_suite.py --mode full --scenario-set original --jobs 12

External-rater scenario run:
    python tpm_master_publication_suite.py --mode full --scenario-set new-rater --jobs 12
Only make the coupling-matrix figure:
    python tpm_master_publication_suite.py --mode coupling
Only recompute entropy/complexity and time-scale-sensitive dwell metrics:
    python tpm_master_publication_suite.py --mode time-metrics --scenario-set new-rater --feature-trials 1000 --jobs 12
Compute ICC from raw new-rater VAD ratings:
    python tpm_master_publication_suite.py --mode icc --scenario-set new-rater --icc-csv /path/to/new_rater_raw_ratings.csv

Only run the A0/A/B/C ablation:
    python tpm_master_publication_suite.py --mode ablation --ablation-trials 1000
Only run robustness and expected-range VAD analyses across N_G:
    python tpm_master_publication_suite.py --mode robust-vad --scenario-set new-rater
Create an external-minus-original ablation comparison from completed summaries:
    python tpm_master_publication_suite.py --mode compare-ablation \
        --new-summary /path/to/external/A0ABC_domain_summary.csv \
        --original-summary /path/to/original/A0ABC_domain_summary.csv

Publication-figure policy
-------------------------
All figure functions use local Matplotlib style contexts. This prevents settings
left in an interactive Spyder session from changing title, label, tick, or legend
sizes. Standard figures are exported as vector PDF, 600-dpi PNG, and compressed
600-dpi TIFF files. The plotting functions reproduce the layouts used in the
paper for both the original and external-rater scenario sets.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
import shutil
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import permutations
from multiprocessing import Pool, cpu_count, freeze_support
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Matplotlib is configured for non-interactive, reproducible file generation.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.model_selection import LeaveOneOut, cross_val_score
    from sklearn.neighbors import NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


# =============================================================================
# 1. CONSTANTS AND THEORY-BASED PARAMETERS
# =============================================================================

DMN, FPN, SN, VN = 0, 1, 2, 3
NETWORK_NAMES = ("DMN", "FPN", "SN", "VN")

LABELS = (
    "Devotional-Relational",
    "Doctrinal-Reflective",
    "Mystical-Unitive",
    "Visionary-Dream/Presence",
    "Charismatic-Prophetic",
)
SHORT = {label: label.split("-")[0] for label in LABELS}
COLORS = {
    LABELS[0]: "#55a868",
    LABELS[1]: "#8172b3",
    LABELS[2]: "#4c72b0",
    LABELS[3]: "#ccb974",
    LABELS[4]: "#c44e52",
}

# Centralized publication typography. Each plotting function applies one of
# these dictionaries with plt.rc_context(), so figure appearance is reproducible
# even when the script is run repeatedly inside Spyder.
PAPER_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    "legend.fontsize": 7.0, "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
}
ENTROPY_STYLE = {**PAPER_STYLE, "axes.titlesize": 8.5,
                 "axes.labelsize": 9.0, "xtick.labelsize": 7.5,
                 "ytick.labelsize": 7.5, "legend.fontsize": 6.5}
ABLATION_COLORS = {"A0": "#8c8c8c", "A": "#4c72b0",
                   "B": "#55a868", "C": "#c44e52"}
ABLATION_HATCHES = {"A0": "", "A": "/", "B": "\\", "C": "x"}

# Final criticality-selected operating point.
SELECTED_LAMBDA = 2.3
SELECTED_CGG = 2.1
# Backward-compatible alias used by the existing command-line interface.
SELECTED_CINTRA = SELECTED_CGG

# Numerical integration and analysis sampling intervals (seconds).
# The analysis series is saved every two integration steps, so the physical
# spacing is exactly 0.04 s. Keeping these values centralized prevents the
# previous mismatch between a requested 0.05-s interval and an actual 0.04-s
# interval produced by integer step rounding.
INTEGRATION_DT = 0.02
ANALYSIS_SAVE_DT = 0.04
ORDINAL_ORDER = 3
ORDINAL_DELAY_SAMPLES = 1

# Baseline frequencies are in Hz. Individual angular frequencies are later
# sampled around 2*pi*frequency with SIGMA_OMEGA heterogeneity.
BASE_FREQ_HZ = np.array([0.4, 0.2, 0.2, 0.2], dtype=float)
SIGMA_OMEGA = 0.1 * 2.0 * np.pi

# Rows are receiving networks; columns are source networks. The diagonal is
# stored as zero because within-network coupling is supplied separately by
# C_GG and the adaptive multiplier.
NETWORK_COUPLING = np.array(
    [
        [0.0, -0.4, -0.5, -0.2],
        [-0.4, 0.0, 0.3, -0.1],
        [-0.5, 0.3, 0.0, 0.4],
        [-0.2, -0.4, 0.5, 0.0],
    ],
    dtype=float,
)

# Final network-specific VAD frequency coefficients.
VAD_COEFFICIENTS: Dict[str, Dict[str, float]] = {
    "dmn": {"v": 0.9, "a": -0.4, "d": 0.3, "v2": 0.2, "absv_a": -0.2},
    "fpn": {"v2": 0.4, "a": -0.2, "d": 0.8, "d2": 0.4},
    "sn": {"a": 0.7, "absv": 0.3, "d": 0.2, "v2": 0.2},
    "vn": {"a": 0.8, "absv_a": 0.3, "v_a": 0.5, "d": 0.2, "d2": 0.1},
}

# Final normalized six-term phenomenological indices from v7.2.
INDEX_WEIGHTS: Dict[str, Dict[str, float]] = {
    "I_Dev": {
        "A_DMN": 1.25, "R_DMN": 1.00, "A_SN": 0.50,
        "A_FPN": 0.50, "switch_rate": 0.75, "A_VN": -0.50,
    },
    "I_Doc": {
        "A_FPN": 1.00, "R_FPN": 1.00, "C_FPN": 0.50,
        "A_DMN": -0.75, "A_VN": -0.75, "M_SN": -0.50,
    },
    "I_Mys": {
        "A_FPN": -1.25, "R_FPN": -1.00, "switch_rate": -1.00,
        "dwell_balance": 0.75, "M_DMN": -0.50, "C_DMN": -0.50,
    },
    "I_Vis": {
        "A_VN": 1.50, "R_VN": 1.00, "C_VN": 1.00,
        "M_VN": 1.00, "A_FPN": -0.75, "C_SN": -0.75,
    },
    "I_Char": {
        "A_SN": 1.25, "M_SN": 1.00, "C_SN": 1.00,
        "A_FPN": 0.75, "C_FPN": 0.50, "A_VN": 0.25,
    },
}
INDEX_ORDER = ("I_Dev", "I_Doc", "I_Mys", "I_Vis", "I_Char")

# Explicit classifier post-processing thresholds. The activation-voting stage is
# unchanged; these rules resolve theoretically meaningful overlaps among the
# Devotional, Mystical, Visionary, and Charismatic domains.
POST_THRESHOLDS = {
    # Existing DMN-family split.
    "myst_a": 0.71,
    "myst_d": 0.31,

    # Rule B: low-FPN Mystical rescue from a raw Visionary vote.
    "myst_fpn_max": 0.15,
    "myst_dmn_min": 0.25,

    # Rule C: positive, moderately aroused Devotional resolver.
    "dev_v_min": 0.50,
    "dev_a_max": 0.70,
    "dev_d_min": 0.45,

    # Rule A2: Charismatic support must include strong agency/arousal or an
    # FPN-over-DMN pattern; dominance alone no longer overrides Visionary.
    "char_d_high": 0.70,
    "char_a_high": 0.8,
    "char_d_with_high_a": 0.40,
    "char_d_with_fpn": 0.7,
}

# Expert-defined VAD regions used only for expected-range analyses.
VAD_RANGES = {
    LABELS[0]: {"v": [(0.4, 0.9)], "a": (0.4, 0.9), "d": (0.3, 0.7)},
    LABELS[1]: {"v": [(-0.5, -0.2), (0.2, 0.5)], "a": (0.1, 0.7), "d": (0.7, 0.9)},
    LABELS[2]: {"v": [(0.4, 0.9)], "a": (0.1, 0.7), "d": (0.1, 0.3)},
    LABELS[3]: {"v": [(-0.9, -0.4), (0.4, 0.9)], "a": (0.4, 0.9), "d": (0.1, 0.7)},
    LABELS[4]: {"v": [(-0.9, -0.4), (0.4, 0.9)], "a": (0.5, 0.9), "d": (0.3, 0.9)},
}

# name, valence, arousal, dominance, expected domain
ORIGINAL_SCENARIOS = (
    ("Individual Prayer", .675, .400, .650, LABELS[0]),
    ("Communal Prayer Worship", .750, .675, .500, LABELS[0]),
    ("Remembrance", .600, .425, .450, LABELS[0]),
    ("Community Service", .525, .425, .550, LABELS[0]),
    ("Visiting Sacred Sites/Objects", .675, .675, .525, LABELS[0]),
    ("Lexical/Conceptual Contemplation", .325, .300, .800, LABELS[1]),
    ("Pragmatic/Ethical Contemplation", -.200, .325, .875, LABELS[1]),
    ("Debate", -.300, .525, .825, LABELS[1]),
    ("Lecture/Discussion", .325, .350, .800, LABELS[1]),
    ("Meaning Making (Negative)", .225, .375, .800, LABELS[1]),
    ("Mindfulness", .500, .225, .250, LABELS[2]),
    ("Sensory Immersion", .675, .500, .100, LABELS[2]),
    ("Sensory Deprivation Tank", .450, .125, .125, LABELS[2]),
    ("Repetitive Chanting Meditation", .450, .325, .200, LABELS[2]),
    ("Drug Induced Ego Dissolution", .675, .575, .125, LABELS[2]),
    ("Psychedelics", .700, .675, .175, LABELS[3]),
    ("Nightmare", -.725, .850, .100, LABELS[3]),
    ("Lucid dream", .575, .700, .650, LABELS[3]),
    ("Supernatural Agent Visitation", .650, .750, .500, LABELS[3]),
    ("Out of body/Near death experience", .450, .750, .225, LABELS[3]),
    ("High Enthusiasm Preaching", .625, .725, .875, LABELS[4]),
    ("Low Enthusiasm Preaching", .450, .525, .725, LABELS[4]),
    ("Channeling", .550, .800, .425, LABELS[4]),
    ("Ego dystonic perseverance", .400, .675, .675, LABELS[4]),
    ("Supernatural powers display", .650, .825, .725, LABELS[4]),
)

NEW_RATER_SCENARIOS = (
    ("Sacred Viewing", .6500, .7000, .5750, LABELS[0]),
    ("Circumambulation", .5500, .2750, .7375, LABELS[0]),
    ("Spontaneous Crying", .8500, .8875, .1000, LABELS[0]),
    ("Somatic Devotion", .4750, .4250, .7250, LABELS[0]),
    ("Bliss-like States", .9375, .6250, .3875, LABELS[0]),
    ("Revelatory Insight", .9000, .8750, .5250, LABELS[1]),
    ("Conceptual/Contextual Revelation", .7000, .7750, .5000, LABELS[1]),
    ("Integration", .5750, .3750, .8875, LABELS[1]),
    ("Contemplative Textual Transcription", .7125, .3750, .8000, LABELS[1]),
    ("Austerity-based Insight", .7000, .7250, .6000, LABELS[1]),
    ("Eliminative Absorption", .5000, .5250, .5125, LABELS[2]),
    ("Nature/Environmental Absorption", .8250, .5750, .4750, LABELS[2]),
    ("Timeless Absorption", .6500, .6000, .3250, LABELS[2]),
    ("Agentive Absorption", .2250, .5500, .0500, LABELS[2]),
    ("Awareness Absorption", .6250, .7750, .2000, LABELS[2]),
    ("Sense Presence", -.0625, .7625, .1625, LABELS[3]),
    ("Auditory Revelation", .5500, .8250, .1750, LABELS[3]),
    ("Life Review", .4250, .8500, .1625, LABELS[3]),
    ("Synchronicity/REM-Based (Creative) Meaning", .6000, .7750, .2750, LABELS[3]),
    ("Astral Travel", .7250, .9250, .5500, LABELS[3]),
    ("Empowered Utterance", .8750, .8250, .7250, LABELS[4]),
    ("Led Collective Fervor", .7625, .8375, .6625, LABELS[4]),
    ("Warning Impulse", -.0500, .6875, .6875, LABELS[4]),
    ("Mandated Calling", .5000, .7625, .2750, LABELS[4]),
    ("Transmitted Blessing", .5500, .8000, .5250, LABELS[4]),
)
SCENARIO_SETS = {
    "original": ORIGINAL_SCENARIOS,
    "new-rater": NEW_RATER_SCENARIOS,
}
NEW_EXAMPLE_SCENARIOS = {
    LABELS[0]: "Sacred Viewing", LABELS[1]: "Revelatory Insight",
    LABELS[2]: "Eliminative Absorption", LABELS[3]: "Sense Presence",
    LABELS[4]: "Empowered Utterance",
}
CURRENT_SCENARIO_SET = "original"
SCENARIOS = ORIGINAL_SCENARIOS
FIGURE_SUFFIX = ""

def activate_scenario_set(name: str) -> None:
    """Select a scenario set in the parent process or a spawned worker."""
    global CURRENT_SCENARIO_SET, SCENARIOS, EXAMPLE_SCENARIOS, FIGURE_SUFFIX
    CURRENT_SCENARIO_SET = name
    SCENARIOS = SCENARIO_SETS[name]
    EXAMPLE_SCENARIOS = (ORIGINAL_EXAMPLE_SCENARIOS if name == "original"
                         else NEW_EXAMPLE_SCENARIOS)
    FIGURE_SUFFIX = "" if name == "original" else " (new raters)"

ORIGINAL_EXAMPLE_SCENARIOS = {
    LABELS[0]: "Individual Prayer",
    LABELS[1]: "Lexical/Conceptual Contemplation",
    LABELS[2]: "Mindfulness",
    LABELS[3]: "Psychedelics",
    LABELS[4]: "Channeling",
}
EXAMPLE_SCENARIOS = ORIGINAL_EXAMPLE_SCENARIOS

ABLATION_VERSIONS = {
    "A0": {"label": "Baseline frequencies; fixed coupling", "vad_frequency": False, "cycling": False},
    "A":  {"label": "VAD frequencies; fixed coupling", "vad_frequency": True, "cycling": False},
    "B":  {"label": "Baseline frequencies; adaptive cycling", "vad_frequency": False, "cycling": True},
    "C":  {"label": "VAD frequencies; adaptive cycling", "vad_frequency": True, "cycling": True},
}


@dataclass(frozen=True)
class CyclingParameters:
    """Parameters of the latent adaptive DMN/FPN cycling subsystem."""
    Delta: float = 0.30
    tau_x: float = 4.0
    g_dep: float = 1.15
    E_thresh: float = 0.42
    E_width: float = 0.06
    noise_open: float = 0.015
    noise_closed: float = 0.0
    kappa: float = 0.010
    leak: float = 0.022
    e_pulse: float = 1.15
    s_tonic: float = 0.7
    A_c: float = 0.58
    m_lo: float = 0.4
    m_hi: float = 1.6
    tilt: float = 0.9


CYCLING = CyclingParameters()


# =============================================================================
# 2. MODEL EQUATIONS
# =============================================================================

def frequency_shift(v: float, a: float, d: float,
                    coefficients: Mapping[str, Mapping[str, float]] = VAD_COEFFICIENTS) -> np.ndarray:
    """Return the four VAD-dependent frequency shifts in Hz.

    The equations are explicit phenomenological assumptions. They are kept in
    one function so robustness analyses can perturb every coefficient without
    changing the simulation engine.
    """
    c = coefficients
    return np.array([
        c["dmn"]["v"] * v + c["dmn"]["a"] * a + c["dmn"]["d"] * d
        + c["dmn"]["v2"] * v**2 + c["dmn"]["absv_a"] * abs(v) * a,
        c["fpn"]["v2"] * v**2 + c["fpn"]["a"] * a + c["fpn"]["d"] * d
        + c["fpn"]["d2"] * d**2,
        c["sn"]["a"] * a + c["sn"]["absv"] * abs(v) + c["sn"]["d"] * d
        + c["sn"]["v2"] * v**2,
        c["vn"]["a"] * a + c["vn"]["absv_a"] * abs(v) * a
        + c["vn"]["v_a"] * v * a + c["vn"]["d"] * d + c["vn"]["d2"] * d**2,
    ], dtype=float)


def network_frequencies_hz(v: float, a: float, d: float, use_vad: bool = True,
                           coefficients: Mapping[str, Mapping[str, float]] = VAD_COEFFICIENTS) -> np.ndarray:
    """Return scenario-specific mean frequencies for DMN, FPN, SN, and VN."""
    return BASE_FREQ_HZ + frequency_shift(v, a, d, coefficients) if use_vad else BASE_FREQ_HZ.copy()


def gate(E: float, cp: CyclingParameters = CYCLING) -> float:
    """Smoothly map the salience/excitability variable E to [0, 1]."""
    return 1.0 / (1.0 + np.exp(-(E - cp.E_thresh) / cp.E_width))


def make_coupling_blocks(n_per: int, lam: float, cintra: float,
                         coupling: np.ndarray = NETWORK_COUPLING) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Build fixed inter-network and adaptive within-network coupling blocks."""
    n_total = 4 * n_per
    groups = [np.arange(g * n_per, (g + 1) * n_per) for g in range(4)]
    inter = np.zeros((n_total, n_total), dtype=float)
    intra = np.zeros((n_total, n_total), dtype=float)
    for g in range(4):
        for h in range(4):
            block = np.ix_(groups[g], groups[h])
            if g == h:
                intra[block] = cintra
            else:
                inter[block] = lam * coupling[g, h]
    np.fill_diagonal(inter, 0.0)
    np.fill_diagonal(intra, 0.0)
    return inter, intra, groups


def simulate(v: float, a: float, d: float, *, n_per: int = 20, T: float = 130.0,
             dt: float = INTEGRATION_DT, warm: float = 35.0,
             save_dt: float = ANALYSIS_SAVE_DT,
             seed: int = 0, lam: float = SELECTED_LAMBDA,
             cintra: float = SELECTED_CINTRA, use_vad_frequencies: bool = True,
             use_cycling: bool = True, dynamical_noise: bool = False,
             coupling: np.ndarray = NETWORK_COUPLING,
             coefficients: Mapping[str, Mapping[str, float]] = VAD_COEFFICIENTS,
             cp: CyclingParameters = CYCLING) -> Dict[str, object]:
    """Run one adaptive Kuramoto simulation.

    ``A[g]`` is mean absolute phase velocity, used as the model's activation
    proxy. ``R[g]`` is the within-network Kuramoto order parameter. The latent
    variables RD/RF change coupling; they are not the same as measured R_DMN and
    R_FPN.
    """
    if not (0 <= a <= 1 and 0 <= d <= 1 and -1 <= v <= 1):
        raise ValueError("VAD values must satisfy V in [-1,1], A,D in [0,1].")
    if warm >= T:
        raise ValueError("warm must be smaller than T.")

    rng = np.random.default_rng(seed)
    n_total = 4 * n_per
    inter, intra, groups = make_coupling_blocks(n_per, lam, cintra, coupling)

    mean_hz = network_frequencies_hz(v, a, d, use_vad_frequencies, coefficients)
    mean_omega = 2 * np.pi * mean_hz
    omega = np.concatenate([
        rng.normal(mean_omega[g], SIGMA_OMEGA, n_per) for g in range(4)
    ])
    theta = rng.uniform(0, 2 * np.pi, n_total)

    # Latent adaptive subsystem initial state.
    RD, RF = 0.62, 0.42
    xD, xF = RD, RF
    E = 0.0
    previous_latent_leader = 1
    pulse_injected = False
    base_gain = lam / 2.0
    competition = lam * abs(coupling[DMN, FPN]) / 2.0
    bias_dmn = cp.tilt * (0.5 - d)
    bias_fpn = cp.tilt * (d - 0.5)
    tonic_source = cp.s_tonic * max(a - cp.A_c, 0.0)

    n_steps = int(T / dt)
    save_ratio = save_dt / dt
    save_every = max(1, int(round(save_ratio)))
    effective_save_dt = save_every * dt
    if not np.isclose(effective_save_dt, save_dt, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"save_dt={save_dt} must be an integer multiple of dt={dt}; "
            f"the nearest realizable interval is {effective_save_dt}."
        )
    sqrt_dt = math.sqrt(dt)

    time_saved: List[float] = []
    R_hist = [[] for _ in range(4)]
    A_hist = [[] for _ in range(4)]
    global_R_hist: List[float] = []
    latent_hist: List[Tuple[float, float, float]] = []
    multiplier = np.ones(n_total)

    for step in range(n_steps):
        t = step * dt

        if use_cycling:
            network_multipliers = (RD / 0.6, RF / 0.6, 1.0, 1.0)
        else:
            network_multipliers = (1.0, 1.0, 1.0, 1.0)
        for g in range(4):
            multiplier[groups[g]] = np.clip(network_multipliers[g], cp.m_lo, cp.m_hi)

        # The row multiplier follows the validated source code: the adaptive
        # envelope scales coupling received by oscillators in that network.
        K = inter + intra * multiplier[:, None]
        sin_theta, cos_theta = np.sin(theta), np.cos(theta)
        dtheta = omega + (cos_theta * (K @ sin_theta) - sin_theta * (K @ cos_theta)) / n_total
        theta = theta + dt * dtheta

        if use_cycling:
            if not pulse_injected and t >= warm:
                E += cp.e_pulse * (a + 0.3 * abs(v))
                pulse_injected = True

            e = gate(E, cp)
            aD = base_gain * (1.0 - e * cp.g_dep * xD)
            aF = base_gain * (1.0 - e * cp.g_dep * xF)
            dRD = RD * (-cp.Delta + aD * (1.0 - RD**2)) - competition * RF * RD + bias_dmn
            dRF = RF * (-cp.Delta + aF * (1.0 - RF**2)) - competition * RD * RF + bias_fpn

            noise_scale = 0.0
            if dynamical_noise:
                noise_scale = cp.noise_closed + (cp.noise_open - cp.noise_closed) * e
            RD = np.clip(RD + dt * dRD + noise_scale * sqrt_dt * rng.standard_normal(), 0.0, 1.2)
            RF = np.clip(RF + dt * dRF + noise_scale * sqrt_dt * rng.standard_normal(), 0.0, 1.2)
            xD += dt * (-xD + RD) / cp.tau_x
            xF += dt * (-xF + RF) / cp.tau_x

            latent_leader = 1 if RD >= RF else -1
            switched = float(latent_leader != previous_latent_leader)
            E = max(E + dt * (tonic_source - cp.leak * E) - cp.kappa * switched, 0.0)
            previous_latent_leader = latent_leader

        if t >= warm and step % save_every == 0:
            time_saved.append(t - warm)
            for g in range(4):
                phases = theta[groups[g]]
                R_hist[g].append(abs(np.mean(np.exp(1j * phases))))
                A_hist[g].append(np.mean(np.abs(dtheta[groups[g]])))
            global_R_hist.append(abs(np.mean(np.exp(1j * theta))))
            latent_hist.append((RD, RF, E))

    R = [np.asarray(x, dtype=float) for x in R_hist]
    A = [np.asarray(x, dtype=float) for x in A_hist]
    R_global = np.asarray(global_R_hist, dtype=float)
    A_mean = np.asarray([x.mean() for x in A], dtype=float)
    R_mean = np.asarray([x.mean() for x in R], dtype=float)
    R_meta = np.asarray([x.std(ddof=0) for x in R], dtype=float)
    half = max(1, len(R_global) // 2)

    return {
        "t": np.asarray(time_saved), "R": R, "A": A,
        "latent": np.asarray(latent_hist), "R_global": R_global,
        "frequency_means_hz": mean_hz, "Amean": A_mean,
        "act_norm": A_mean / A_mean.sum(), "Rmean": R_mean, "Rmeta": R_meta,
        "sync_global": float(R_global.mean()),
        "meta_global": float(R_global.std(ddof=0)),
        "mean_network_synchrony": float(np.mean([x.mean() for x in R])),
        "mean_network_metastability": float(np.mean([x.std(ddof=0) for x in R])),
        "dt_integration": dt,
        "dt_save": effective_save_dt,
        "save_every": save_every,
    }


# =============================================================================
# 3. FEATURE EXTRACTION
# =============================================================================

def permutation_entropy_complexity(series: Sequence[float], order: int = 3,
                                   delay: int = 1) -> Tuple[float, float]:
    """Normalized Bandt-Pompe permutation entropy and statistical complexity."""
    x = np.asarray(series, dtype=float)
    patterns = list(permutations(range(order)))
    lookup = {pattern: i for i, pattern in enumerate(patterns)}
    counts = np.zeros(len(patterns), dtype=float)
    stop = len(x) - (order - 1) * delay
    for i in range(max(0, stop)):
        window = x[i:i + order * delay:delay]
        counts[lookup[tuple(np.argsort(window, kind="stable"))]] += 1
    p = counts / counts.sum() if counts.sum() else np.ones(len(patterns)) / len(patterns)
    entropy = -np.sum(p * np.log(p + 1e-12)) / np.log(len(patterns))
    uniform = np.ones(len(patterns)) / len(patterns)

    def shannon(q: np.ndarray) -> float:
        return float(-np.sum(q * np.log(q + 1e-12)))

    js = shannon((p + uniform) / 2) - 0.5 * shannon(p) - 0.5 * shannon(uniform)
    n = len(patterns)
    q0 = -2.0 / (((n + 1) / n) * np.log(n + 1) - 2 * np.log(2 * n) + np.log(n))
    return float(entropy), float(js * q0 * entropy)


def _persistent_states(difference: np.ndarray, dt_save: float, min_dwell: float) -> Tuple[np.ndarray, float]:
    """Convert R_DMN-R_FPN to persistent +/-1 states.

    Runs shorter than ``min_dwell`` are replaced by the longer adjacent run.
    This is the corrected v11 logic and avoids counting a short excursion as a
    complete switch between two longer identical states.
    """
    threshold = 0.25 * np.std(difference) if np.std(difference) > 0 else 1e-6
    state = np.where(difference > threshold, 1,
                     np.where(difference < -threshold, -1, 0)).astype(int)
    current = int(state[0]) if len(state) and state[0] else 1
    for i in range(len(state)):
        if state[i] == 0:
            state[i] = current
        else:
            current = int(state[i])

    minimum_samples = max(1, int(np.ceil(min_dwell / dt_save)))
    while len(state):
        changes = np.flatnonzero(np.diff(state) != 0) + 1
        bounds = np.r_[0, changes, len(state)]
        lengths = np.diff(bounds)
        short = np.flatnonzero(lengths < minimum_samples)
        if len(short) == 0 or len(lengths) == 1:
            break
        k = int(short[0])
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        if k == 0:
            replacement = int(state[hi])
        elif k == len(lengths) - 1:
            replacement = int(state[lo - 1])
        else:
            replacement = int(state[lo - 1] if lengths[k - 1] >= lengths[k + 1] else state[hi])
        state[lo:hi] = replacement
    return state, threshold


def cycling_readouts(result: Mapping[str, object], min_dwell: float = 0.5) -> Dict[str, float]:
    """Calculate corrected DMN/FPN switching and dwell metrics."""
    R = result["R"]
    d = np.asarray(R[DMN]) - np.asarray(R[FPN])
    dt_save = float(result.get("dt_save", ANALYSIS_SAVE_DT))
    state, threshold = _persistent_states(d, dt_save, min_dwell)
    changes = np.flatnonzero(np.diff(state) != 0) + 1
    bounds = np.r_[0, changes, len(state)]
    durations = np.diff(bounds) * dt_save
    labels = state[bounds[:-1]] if len(state) else np.array([], dtype=int)
    switches = max(0, len(labels) - 1)
    dmn_dwell = durations[labels == 1]
    fpn_dwell = durations[labels == -1]
    dmn_mean = float(dmn_dwell.mean()) if len(dmn_dwell) else 0.0
    fpn_mean = float(fpn_dwell.mean()) if len(fpn_dwell) else 0.0
    denominator = dmn_mean + fpn_mean
    window = len(d) * dt_save
    dwell_ratio = dmn_mean / fpn_mean if dmn_mean > 0 and fpn_mean > 0 else np.nan
    return {
        "switch_rate": switches / window if window else 0.0,
        "n_switches": int(switches), "n_cycles": switches / 2.0,
        "dmn_mean_dwell": dmn_mean, "fpn_mean_dwell": fpn_mean,
        "mean_dwell": float(durations.mean()) if len(durations) else window,
        "dwell_balance": (dmn_mean - fpn_mean) / denominator if denominator else 0.0,
        "dwell_ratio": dwell_ratio,
        "dmn_fraction": float(np.mean(state == 1)) if len(state) else 0.0,
        "fpn_fraction": float(np.mean(state == -1)) if len(state) else 0.0,
        "zero_switch": int(switches == 0), "threshold": float(threshold),
    }


def extract_features(result: Mapping[str, object]) -> Dict[str, float]:
    """Collect all scalar features used in tables, figures, and indices."""
    row: Dict[str, float] = {}
    cy = cycling_readouts(result)
    R = result["R"]
    for g, name in enumerate(NETWORK_NAMES):
        h, c = permutation_entropy_complexity(R[g])
        row[f"A_{name}"] = float(result["Amean"][g])
        row[f"R_{name}"] = float(result["Rmean"][g])
        row[f"M_{name}"] = float(result["Rmeta"][g])
        row[f"H_{name}"] = h
        row[f"C_{name}"] = c
    mean_R = np.mean(np.vstack(R), axis=0)
    row["H"], row["C"] = permutation_entropy_complexity(mean_R)
    row.update({k: float(v) for k, v in cy.items()})
    row["sync_global"] = float(result["sync_global"])
    row["meta_global"] = float(result["meta_global"])
    row["mean_network_synchrony"] = float(result["mean_network_synchrony"])
    row["mean_network_metastability"] = float(result["mean_network_metastability"])
    dt_save = float(result.get("dt_save", ANALYSIS_SAVE_DT))
    row["dt_integration"] = float(result.get("dt_integration", INTEGRATION_DT))
    row["dt_save"] = dt_save
    row["ordinal_delay_samples"] = float(ORDINAL_DELAY_SAMPLES)
    row["ordinal_delay_seconds"] = float(ORDINAL_DELAY_SAMPLES * dt_save)
    row["ordinal_window_span_seconds"] = float(
        (ORDINAL_ORDER - 1) * ORDINAL_DELAY_SAMPLES * dt_save
    )
    return row


# =============================================================================
# 4. CLASSIFICATION AND PHENOMENOLOGICAL INDICES
# =============================================================================

def domains_in_range(v: float, a: float, d: float) -> List[str]:
    """Return all expert-defined domains whose VAD range includes the point."""
    matches = []
    for label, region in VAD_RANGES.items():
        if (any(lo <= v <= hi for lo, hi in region["v"])
                and region["a"][0] <= a <= region["a"][1]
                and region["d"][0] <= d <= region["d"][1]):
            matches.append(label)
    return matches


def classify(v: float, a: float, d: float, result: Mapping[str, object]) -> Tuple[str, Dict[str, object]]:
    """Classify one trajectory using activation ranks plus explicit VAD resolvers.

    The original top-three 3/2/1 activation-voting architecture is retained.
    Post-processing resolves four theoretically overlapping profile families:
    (1) the existing DMN-associated Mystical/Devotional split; (2) low-FPN,
    low-dominance Mystical profiles that initially vote Visionary; (3) positive,
    moderately aroused Devotional profiles with DMN above FPN; and (4) the
    Visionary/Charismatic boundary, for which elevated dominance must be
    accompanied by strong agency/arousal or FPN-over-DMN support.
    """
    activation = np.clip(np.asarray(result["act_norm"], dtype=float), 0, 1)
    top_three = np.argsort(-activation)[:3]
    associated = {
        DMN: (LABELS[0], LABELS[2]),
        FPN: (LABELS[1], LABELS[4]),
        SN: (LABELS[4], LABELS[3], LABELS[1]),
        VN: (LABELS[3], LABELS[2]),
    }
    votes: Counter = Counter()
    for rank, network in enumerate(top_three):
        for label in associated[int(network)]:
            votes[label] += (3, 2, 1)[rank]

    raw = votes.most_common(1)[0][0] if votes else LABELS[4]
    final = raw
    reason = "none"

    # Existing DMN-family resolver: low-arousal, low-dominance profiles are
    # classified as Mystical; the remaining DMN-family profiles are Devotional.
    if raw in (LABELS[2], LABELS[0]):
        if a < POST_THRESHOLDS["myst_a"] and d < POST_THRESHOLDS["myst_d"]:
            final = LABELS[2]
            reason = "DMN-family split: low arousal and low dominance"
        else:
            final = LABELS[0]
            reason = "DMN-family split: Devotional otherwise"

    # Rule B: rescue low-FPN Mystical profiles that initially receive a raw
    # Visionary vote because VN/SN rank above DMN.
    elif (
        raw == LABELS[3]
        and activation[FPN] <= POST_THRESHOLDS["myst_fpn_max"]
        and activation[DMN] >= POST_THRESHOLDS["myst_dmn_min"]
        and d < POST_THRESHOLDS["myst_d"]
    ):
        final = LABELS[2]
        reason = "Rule B: low-FPN, substantial-DMN, low-dominance Mystical rescue"

    # Rule C: resolve positive, moderately aroused relational profiles as
    # Devotional when DMN activation remains above FPN activation.
    elif (
        raw in (LABELS[3], LABELS[4])
        and v >= POST_THRESHOLDS["dev_v_min"]
        and a <= POST_THRESHOLDS["dev_a_max"]
        and d >= POST_THRESHOLDS["dev_d_min"]
        and activation[DMN] > activation[FPN]
    ):
        final = LABELS[0]
        reason = "Rule C: positive moderate-arousal Devotional resolver with DMN > FPN"

    # Rule A2: preserve a VN-led Visionary result unless the profile also shows
    # strong Charismatic support. This prevents dominance alone from overriding
    # clear visual-network evidence.
    elif raw == LABELS[3]:
        charismatic_support = (
            d >= POST_THRESHOLDS["char_d_high"]
            or (
                a >= POST_THRESHOLDS["char_a_high"]
                and d >= POST_THRESHOLDS["char_d_with_high_a"]
            )
            or (
                activation[FPN] > activation[DMN]
                and d >= POST_THRESHOLDS["char_d_with_fpn"]
            )
        )
        if charismatic_support:
            final = LABELS[4]
            reason = "Rule A2: Charismatic supported by agency/arousal or FPN > DMN"
        else:
            final = LABELS[3]
            reason = "Rule A2: VN-led Visionary result retained"

    return final, {
        "raw_label": raw,
        "final_label": final,
        "rule_used": reason != "none",
        "rule_reason": reason,
        "activation_rank": [NETWORK_NAMES[i] for i in top_three],
        "activation_normalized": activation.tolist(),
        "votes": dict(votes),
        "classifier_version": "activation_rank_v2_rules_A2_B_C",
        "classifier_thresholds": dict(POST_THRESHOLDS),
    }


def add_phenomenological_indices(features: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Add final normalized six-term indices and return domain-mean heat map."""
    required = sorted({name for weights in INDEX_WEIGHTS.values() for name in weights})
    missing = sorted(set(required) - set(features.columns))
    if missing:
        raise KeyError("Missing index features: " + ", ".join(missing))
    z: Dict[str, np.ndarray] = {}
    for name in required:
        sd = float(features[name].std(ddof=1))
        z[name] = (features[name].to_numpy() - float(features[name].mean())) / (sd if sd > 0 else 1.0)
    scored = features.copy()
    for index, weights in INDEX_WEIGHTS.items():
        numerator = sum(weight * z[name] for name, weight in weights.items())
        scored[index] = numerator / sum(abs(weight) for weight in weights.values())
    heat = scored.groupby("domain")[list(INDEX_ORDER)].mean().reindex(LABELS)
    row_argmax = [INDEX_ORDER[int(np.argmax(heat.iloc[i].to_numpy()))] for i in range(5)]
    audit = {
        "normalized_by_absolute_weight": True,
        "six_terms_each": all(len(INDEX_WEIGHTS[k]) == 6 for k in INDEX_ORDER),
        "diagonal_dominant": all(row_argmax[i] == INDEX_ORDER[i] for i in range(5)),
        "row_argmax": row_argmax, "weights": INDEX_WEIGHTS,
    }
    return scored, heat, audit


# =============================================================================
# 5. PUBLICATION FIGURES
# =============================================================================

def save_figure(fig: plt.Figure, outdir: Path, stem: str) -> None:
    """Save editable-vector PDF and high-resolution PNG."""
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", pad_inches=.08)
    fig.savefig(outdir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=.08)
    fig.savefig(outdir / f"{stem}.tif", dpi=600, bbox_inches="tight", pad_inches=.08,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

def add_panel_labels(axes, letters: str, *, x: float = -0.12, y: float = 1.05,
                     fontsize: float = 11) -> None:
    """Add consistent bold uppercase labels to a multi-panel Matplotlib figure."""
    axes_flat = np.asarray(axes, dtype=object).ravel()
    if len(letters) != len(axes_flat):
        raise ValueError("Number of panel letters must equal number of axes.")
    for ax, letter in zip(axes_flat, letters):
        ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=fontsize, fontweight="bold", fontfamily="DejaVu Sans",
                clip_on=False)


def plot_coupling_matrix(outdir: Path, cintra: float = SELECTED_CINTRA,
                         display_diagonal: float | None = None) -> None:
    """Create the paper-ready coupling-matrix visualization requested by the user.

    By default the diagonal displays the final C_GG=2.1. Because the off-
    diagonal color scale is scientifically informative only between -0.6 and
    +0.6, diagonal cells are saturated. Pass ``display_diagonal=2.0`` only when
    reproducing the older example exactly; the annotation still reports the
    supplied value.
    """
    diagonal_value = cintra if display_diagonal is None else display_diagonal
    matrix = NETWORK_COUPLING.copy()
    np.fill_diagonal(matrix, diagonal_value)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(4), NETWORK_NAMES)
    ax.set_yticks(range(4), NETWORK_NAMES)
    diagonal_labels = {
    DMN: r"$C_{G,G}m_{\mathrm{DMN}}(t)$",
    FPN: r"$C_{G,G}m_{\mathrm{FPN}}(t)$",
    SN: r"$C_{G,G}$",
    VN: r"$C_{G,G}$",}

    for i in range(4):
        for j in range(4):
            if i == j:
                label = diagonal_labels[i]
            else:
                label = rf"${NETWORK_COUPLING[i, j]:.2f}\lambda$"
    
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="black",
                fontsize=11,
            )
    ax.set_title("TPM coupling architecture" + FIGURE_SUFFIX)
    fig.colorbar(image, ax=ax, label="Coupling coefficient")
    fig.tight_layout()
    save_figure(fig, outdir, "coupling_matrix")
    pd.DataFrame(matrix, index=NETWORK_NAMES, columns=NETWORK_NAMES).to_csv(outdir / "coupling_matrix.csv")


def plot_scenario(result_rows: List[Mapping[str, object]], scenario: str, outdir: Path) -> None:
    """Plot activation, order parameters, and DMN-FPN difference for one scenario."""
    t = np.asarray(result_rows[0]["result"]["t"])
    fig, axes = plt.subplots(3, 1, figsize=(8.1, 8.0), sharex=True)
    for g, name in enumerate(NETWORK_NAMES):
        A = np.vstack([x["result"]["A"][g] for x in result_rows])
        R = np.vstack([x["result"]["R"][g] for x in result_rows])
        for trace in A:
            axes[0].plot(t, trace, color=COLORS.get(LABELS[g] if g < 4 else LABELS[0], "gray"), alpha=.03, lw=.5)
        axes[0].plot(t, A.mean(axis=0), lw=1.5, label=name)
        for trace in R:
            axes[1].plot(t, trace, alpha=.03, lw=.5)
        axes[1].plot(t, R.mean(axis=0), lw=1.5, label=name)
    difference = np.vstack([x["result"]["R"][DMN] - x["result"]["R"][FPN] for x in result_rows])
    for trace in difference:
        axes[2].plot(t, trace, color="#777", alpha=.05, lw=.5)
    axes[2].plot(t, difference.mean(axis=0), color="black", lw=1.5)
    axes[2].axhline(0, color="#777", ls="--", lw=.8)
    axes[0].set_ylabel("Activation proxy")
    axes[1].set_ylabel("Order parameter R")
    axes[2].set_ylabel("R_DMN - R_FPN")
    axes[2].set_xlabel("Time after warm-up (s)")
    axes[0].legend(frameon=False, ncol=4)
    axes[1].legend(frameon=False, ncol=4)
    add_panel_labels(axes, "ABC", x=-0.10, y=1.04, fontsize=11)
    fig.suptitle(f"{scenario}: simulated network dynamics{FIGURE_SUFFIX}", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97])
    save_figure(fig, outdir, "scenario_" + scenario.lower().replace(" ", "_").replace("/", "_") + "_dynamics")


def plot_process_signatures(validation: pd.DataFrame, outdir: Path, n_per: int = 20) -> None:
    """Plot the four process signatures with publication-scale typography.

    This function preserves the original data aggregation, domain order, bars,
    error bars, and scenario points. Only the figure typography and spacing are
    controlled locally so settings retained by Spyder cannot enlarge the labels.
    """
    ps = (validation[validation.N_G == n_per]
          .groupby(["scenario", "domain"])[["mean_network_synchrony",
                                             "mean_network_metastability",
                                             "dwell_balance", "switch_rate"]]
          .mean().reset_index())
    ps.to_csv(outdir / f"process_signature_N{n_per}_scenario_means.csv", index=False)
    order = (LABELS[2], LABELS[1], LABELS[0], LABELS[3], LABELS[4])
    specs = (
        ("mean_network_synchrony", "Mean within-network synchrony"),
        ("mean_network_metastability", "Mean within-network metastability"),
        ("dwell_balance", "DMN-FPN dwell balance"),
        ("switch_rate", "Switch rate (Hz)"),
    )
    process_style = {
        **PAPER_STYLE,
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.0,
    }
    with plt.rc_context(process_style):
        fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.6))
        rng = np.random.default_rng(0)
        for ax, (column, title) in zip(axes.flat, specs):
            means = [ps.loc[ps.domain == domain, column].mean() for domain in order]
            errors = [ps.loc[ps.domain == domain, column].std(ddof=1) for domain in order]
            ax.bar(range(5), means, yerr=errors, capsize=3,
                   color=[COLORS[d] for d in order], alpha=.68, edgecolor="#333")
            for i, domain in enumerate(order):
                values = ps.loc[ps.domain == domain, column].to_numpy()
                ax.scatter(i + rng.uniform(-.08, .08, len(values)), values, s=18,
                           color=COLORS[domain], edgecolor="#222")
            ax.set_xticks(range(5))
            ax.set_xticklabels([SHORT[d] for d in order], rotation=25,
                               ha="right", fontsize=8)
            ax.set_title(title, fontsize=9.0, pad=7)
            ax.spines[["top", "right"]].set_visible(False)
            if column == "dwell_balance":
                ax.axhline(0, color="#777", ls="--", lw=.8)
                ax.set_ylim(-1.05, 1.05)
        add_panel_labels(axes, "ABCD", x=-0.11, y=1.035, fontsize=9.5)
        fig.suptitle(rf"TPM process signatures at $N_G={n_per}$" + FIGURE_SUFFIX,
                     fontsize=12, fontweight="bold", y=.985)
        fig.subplots_adjust(left=.10, right=.985, bottom=.12, top=.90,
                            wspace=.22, hspace=.48)
        save_figure(fig, outdir, f"process_signature_N{n_per}")

def plot_phenomenology(heat: pd.DataFrame, outdir: Path,
                        stem: str = "phenomenological_profile",
                        title: str = "Phenomenological profiles") -> None:
    """Save a publication-ready phenomenological-profile heat map.

    The visual content matches the original figure while using a wider canvas,
    smaller typography, anchored tick labels, and explicit padding so that the
    title, axis labels, and color-bar label are not clipped.
    """
    display_labels = ["Devotional", "Doctrinal", "Mystical", "Visionary", "Charismatic"]
    ordered = heat.reindex(LABELS)[list(INDEX_ORDER)]
    values = ordered.to_numpy(dtype=float)
    maximum = max(float(np.nanmax(np.abs(values))), 0.05)

    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    image = ax.imshow(values, cmap="RdBu_r", vmin=-maximum, vmax=maximum,
                      aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(5), display_labels, rotation=38, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(np.arange(5), display_labels)
    ax.set_xlabel("Phenomenological index", fontsize=12, labelpad=10)
    ax.set_ylabel("RSE domain", fontsize=12, labelpad=10)
    ax.set_title(title + FIGURE_SUFFIX, fontsize=15, pad=14)
    ax.tick_params(axis="both", labelsize=10, length=4, width=0.9, pad=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.045)
    colorbar.set_label("Normalized mean z-scored index", fontsize=11,
                       rotation=90, labelpad=13)
    colorbar.ax.tick_params(labelsize=9)

    fig.savefig(outdir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.10)
    fig.savefig(outdir / f"{stem}.tif", dpi=600, bbox_inches="tight",
                pad_inches=0.10, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

def plot_entropy_complexity(features: pd.DataFrame, outdir: Path) -> None:
    """Create the paper-style entropy-complexity centroids and continuum figure.

    Panel A contains trial-domain centroids with 95% confidence intervals and
    open scenario-level means. Panel B contains every raw trial observation and
    the 30-quantile binned continuum used in the manuscript. Explicit margins,
    compact titles, and independently positioned panel labels prevent the title
    collisions seen in earlier versions of the external-rater figure.
    """
    required = {"trial", "scenario", "domain", "H", "C"}
    missing = sorted(required - set(features.columns))
    if missing:
        raise KeyError("Entropy-complexity plot is missing: " + ", ".join(missing))
    scenario = features.groupby(["scenario", "domain"], as_index=False)[["H", "C"]].mean()
    centroids = features.groupby(["trial", "domain"], as_index=False)[["H", "C"]].mean()
    ordered = features.sort_values("H").copy()
    ordered["H_bin"] = pd.qcut(ordered["H"], 30, duplicates="drop")
    curve = ordered.groupby("H_bin", observed=True)[["H", "C"]].mean().reset_index(drop=True)
    scenario.to_csv(outdir / "entropy_complexity_scenario_means.csv", index=False)
    centroids.to_csv(outdir / "entropy_complexity_trial_domain_centroids.csv", index=False)
    curve.to_csv(outdir / "entropy_complexity_continuum_curve.csv", index=False)

    with plt.rc_context(ENTROPY_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.35))
        ax = axes[0]
        for domain in LABELS:
            z = centroids[centroids["domain"] == domain]
            zs = scenario[scenario["domain"] == domain]
            ax.errorbar(z["H"].mean(), z["C"].mean(),
                        xerr=1.96*z["H"].sem(), yerr=1.96*z["C"].sem(),
                        fmt="o", ms=5, capsize=2.5, color=COLORS[domain],
                        label=SHORT[domain], zorder=4)
            ax.scatter(zs["H"], zs["C"], s=15, facecolors="none",
                       edgecolors=COLORS[domain], linewidths=.8, alpha=.62, zorder=3)
        ax.set_title("Entropy-complexity domain centroids" + FIGURE_SUFFIX, pad=8)
        ax.set_xlabel("Permutation entropy, H"); ax.set_ylabel("Statistical complexity, C")
        ax.legend(frameon=False, loc="best", handletextpad=.4,
                  borderaxespad=.35, labelspacing=.30)
        ax = axes[1]
        ax.scatter(ordered["H"], ordered["C"], c=ordered["H"], cmap="viridis",
                   s=4, alpha=.12, linewidths=0)
        ax.plot(curve["H"], curve["C"], color="black", lw=1.5,
                label="Binned continuum")
        ax.set_title("Entropy-complexity continuum" + FIGURE_SUFFIX, pad=8)
        ax.set_xlabel("H"); ax.set_ylabel("C"); ax.legend(frameon=False, loc="best")
        panel_x = (-0.175, -0.13)
        for letter, ax, xpos in zip("AB", axes, panel_x):
            ax.text(xpos, 1.035, letter, transform=ax.transAxes, fontsize=10,
                    fontweight="bold", ha="right", va="bottom", clip_on=False)
            ax.spines[["top", "right"]].set_visible(False)
        fig.subplots_adjust(left=.10, right=.985, bottom=.18, top=.84, wspace=.34)
        save_figure(fig, outdir, "entropy_complexity_centroids_and_continuum")

def _recommended_chunksize(n_tasks: int, jobs: int) -> int:
    """Balance IPC overhead against load balancing for similarly costly tasks."""
    return max(1, min(64, math.ceil(n_tasks / max(1, jobs * 8))))

def _run_tasks(worker, tasks: Iterable[tuple], jobs: int, label: str,
               *, chunksize: int | None = None) -> list:
    tasks = list(tasks)
    if not tasks:
        return []
    jobs = max(1, min(int(jobs), len(tasks), cpu_count() or 1))
    chunksize = _recommended_chunksize(len(tasks), jobs) if chunksize is None else max(1, int(chunksize))
    start = time.time()
    output = []
    if jobs <= 1:
        iterator = map(worker, tasks)
        for i, item in enumerate(iterator, 1):
            output.extend(item if isinstance(item, list) else [item])
            if i == 1 or i == len(tasks) or i % max(1, len(tasks) // 100) == 0:
                elapsed = max(time.time() - start, 1e-9)
                print(f"\r{label}: {i:,}/{len(tasks):,} ({100*i/len(tasks):5.1f}%) {i/elapsed:,.2f}/s", end="", flush=True)
        print()
        return output
    with Pool(processes=jobs, maxtasksperchild=100, initializer=activate_scenario_set, initargs=(CURRENT_SCENARIO_SET,)) as pool:
        iterator = pool.imap(worker, tasks, chunksize=chunksize)
        for i, item in enumerate(iterator, 1):
            output.extend(item if isinstance(item, list) else [item])
            if i == 1 or i == len(tasks) or i % max(1, len(tasks) // 100) == 0:
                elapsed = max(time.time() - start, 1e-9)
                print(f"\r{label}: {i:,}/{len(tasks):,} ({100*i/len(tasks):5.1f}%) {i/elapsed:,.2f}/s", end="", flush=True)
    print()
    return output

def _feature_worker(task: tuple) -> Dict[str, object]:
    trial, scenario_index, n_per, lam, cintra, noise = task
    name, v, a, d, domain = SCENARIOS[scenario_index]
    seed = trial * 1009 + scenario_index * 37 + 3
    result = simulate(v, a, d, n_per=n_per, seed=seed, lam=lam, cintra=cintra,
                      dynamical_noise=noise)
    return {"trial": trial, "N_G": n_per, "scenario": name, "domain": domain,
            "V": v, "A": a, "D": d, **extract_features(result)}


def _validation_worker(task: tuple) -> Dict[str, object]:
    trial, scenario_index, n_per, lam, cintra, noise = task
    name, v, a, d, domain = SCENARIOS[scenario_index]
    seed = trial * 1009 + scenario_index * 37 + 7
    result = simulate(v, a, d, n_per=n_per, seed=seed, lam=lam, cintra=cintra,
                      dynamical_noise=noise)
    predicted, audit = classify(v, a, d, result)
    # Preserve the original expected-range overlap convention in a separate flag.
    possible = domains_in_range(v, a, d)
    range_consistent = int(predicted in possible) if possible else 0
    f = extract_features(result)
    return {"trial": trial, "N_G": n_per, "scenario": name, "domain": domain,
            "predicted": predicted, "correct": int(predicted == domain),
            "range_consistent": range_consistent,
            "rule_used": int(audit["rule_used"]), **f}


def _robustness_worker(task: tuple) -> Dict[str, object]:
    trial, n_per, lam, cintra, noise = task
    rng = np.random.default_rng(500 + trial)
    perturbed_coupling = NETWORK_COUPLING * rng.uniform(.7, 1.3, NETWORK_COUPLING.shape)
    perturbed_coefficients = {
        network: {key: value * float(rng.uniform(.7, 1.3)) for key, value in terms.items()}
        for network, terms in VAD_COEFFICIENTS.items()
    }
    correct = 0
    for i, (name, v, a, d, domain) in enumerate(SCENARIOS):
        result = simulate(v, a, d, n_per=n_per, seed=trial * 1009 + i * 37 + 11,
                          lam=lam, cintra=cintra, dynamical_noise=noise,
                          coupling=perturbed_coupling, coefficients=perturbed_coefficients)
        predicted, _ = classify(v, a, d, result)
        correct += int(predicted == domain)
    return {"trial": trial, "N_G": n_per, "accuracy": correct / len(SCENARIOS)}


def run_feature_trials(trials: int, n_per: int, lam: float, cintra: float,
                       noise: bool, jobs: int) -> pd.DataFrame:
    tasks = ((t, i, n_per, lam, cintra, noise) for t in range(trials) for i in range(len(SCENARIOS)))
    return pd.DataFrame(_run_tasks(_feature_worker, tasks, jobs, "Feature trials"))


def run_validation(trials: int, n_values: Sequence[int], lam: float, cintra: float,
                   noise: bool, jobs: int) -> pd.DataFrame:
    tasks = ((t, i, n, lam, cintra, noise) for n in n_values for t in range(trials) for i in range(len(SCENARIOS)))
    return pd.DataFrame(_run_tasks(_validation_worker, tasks, jobs, "Validation/process trials"))


def run_robustness(trials: int, n_values: Sequence[int], lam: float, cintra: float,
                   noise: bool, jobs: int) -> pd.DataFrame:
    tasks = ((t, n, lam, cintra, noise) for n in n_values for t in range(trials))
    return pd.DataFrame(_run_tasks(_robustness_worker, tasks, jobs, "Robustness trials"))


def compute_vad_baselines() -> pd.DataFrame:
    """Leave-one-out VAD-only null baselines."""
    rows = [{"model": "Chance", "input": "none", "loocv_accuracy": 0.20}]
    if not HAVE_SKLEARN:
        rows.append({"model": "scikit-learn unavailable", "input": "VAD only", "loocv_accuracy": np.nan})
        return pd.DataFrame(rows)
    X = np.array([[v, a, d] for _, v, a, d, _ in SCENARIOS])
    y = np.array([domain for *_, domain in SCENARIOS])
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "Linear discriminant analysis": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        "Nearest centroid": make_pipeline(StandardScaler(), NearestCentroid()),
    }
    cv = LeaveOneOut()
    for name, model in models.items():
        rows.append({"model": name, "input": "VAD only",
                     "loocv_accuracy": float(np.mean(cross_val_score(model, X, y, cv=cv)))})
    return pd.DataFrame(rows)


def _vad_grid_worker(task: tuple) -> Dict[str, object]:
    trial, v, a, d, n_per, lam, cintra = task
    possible = domains_in_range(v, a, d)
    result = simulate(v, a, d, n_per=n_per, T=130, warm=35,
                      dt=INTEGRATION_DT, save_dt=ANALYSIS_SAVE_DT,
                      seed=trial + 1, lam=lam, cintra=cintra)
    predicted, _ = classify(v, a, d, result)
    return {"trial": trial, "N_G": n_per, "V": v, "A": a, "D": d,
            "predicted": predicted, "eligible_domains": "|".join(possible),
            "correct": int(predicted in possible)}

def run_vad_grid(step: float, trials: int, n_per: int, lam: float, cintra: float,
                 jobs: int = 1) -> pd.DataFrame:
    """Evaluate in-range VAD points in parallel using process workers."""
    values_v = np.arange(-1, 1 + step / 2, step)
    values_a = np.arange(0, 1 + step / 2, step)
    values_d = np.arange(0, 1 + step / 2, step)
    points = [(float(v), float(a), float(d)) for v in values_v for a in values_a
              for d in values_d if domains_in_range(float(v), float(a), float(d))]
    tasks = ((trial, v, a, d, n_per, lam, cintra)
             for trial in range(trials) for v, a, d in points)
    return pd.DataFrame(_run_tasks(_vad_grid_worker, tasks, jobs, "VAD-grid trials"))

def run_vad_grid_across_sizes(step: float, trials: int, n_values: Sequence[int],
                              lam: float, cintra: float, jobs: int = 1) -> pd.DataFrame:
    """Run the expected-range VAD grid for every requested oscillator count."""
    frames = []
    n_values = tuple(int(n) for n in n_values)
    for index, n_per in enumerate(n_values, start=1):
        print(f"VAD expected-range sweep: N_G={n_per} "
              f"({index}/{len(n_values)})", flush=True)
        frames.append(run_vad_grid(step, trials, n_per, lam, cintra, jobs))
    return pd.concat(frames, ignore_index=True)

def _ablation_worker(task: tuple) -> Dict[str, object]:
    version, trial, scenario_index, n_per, T, warm, lam, cintra, noise = task
    cfg = ABLATION_VERSIONS[version]
    name, v, a, d, domain = SCENARIOS[scenario_index]
    seed = trial * 1009 + scenario_index * 37 + 17
    result = simulate(v, a, d, n_per=n_per, T=T, warm=warm, seed=seed,
                      lam=lam, cintra=cintra, use_vad_frequencies=cfg["vad_frequency"],
                      use_cycling=cfg["cycling"], dynamical_noise=noise)
    features = extract_features(result)
    return {"version": version, "version_label": cfg["label"], "trial": trial,
            "scenario": name, "domain": domain, "V": v, "A": a, "D": d,
            **{f"freq_{NETWORK_NAMES[g]}_hz": result["frequency_means_hz"][g] for g in range(4)},
            **features}


def run_ablation(trials: int, n_per: int, T: float, warm: float, lam: float,
                 cintra: float, noise: bool, jobs: int, outdir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tasks = ((version, trial, i, n_per, T, warm, lam, cintra, noise)
             for version in ABLATION_VERSIONS for trial in range(trials)
             for i in range(len(SCENARIOS)))
    raw = pd.DataFrame(_run_tasks(_ablation_worker, tasks, jobs, "A0/A/B/C ablation"))
    metrics = ["switch_rate", "dmn_mean_dwell", "fpn_mean_dwell", "mean_dwell",
               "dwell_balance", "dmn_fraction", "zero_switch",
               "mean_network_synchrony", "mean_network_metastability"]
    trial_domain = raw.groupby(["version", "trial", "domain"])[metrics].mean().reset_index()
    summary_rows = []
    for (version, domain), group in trial_domain.groupby(["version", "domain"]):
        row = {"version": version, "domain": domain, "n_trials": len(group)}
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
            row[f"{metric}_sem"] = group[metric].sem()
            row[f"{metric}_ci95"] = 1.96 * group[metric].sem()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    comparisons = (
        ("B", "A0", "B-A0: cycling effect at baseline frequencies"),
        ("C", "A", "C-A: cycling effect with VAD frequencies"),
        ("A", "A0", "A-A0: VAD-frequency effect with fixed coupling"),
        ("C", "B", "C-B: VAD-frequency effect with adaptive cycling"),
    )
    contrast_rows = []
    for domain in LABELS:
        z = trial_domain[trial_domain.domain == domain].set_index(["trial", "version"])
        for left, right, label in comparisons:
            for metric in ("switch_rate", "dmn_mean_dwell", "fpn_mean_dwell", "dwell_balance", "mean_network_metastability"):
                x = z.xs(left, level="version")[metric]
                y = z.xs(right, level="version")[metric]
                common = x.index.intersection(y.index)
                diff = x.loc[common] - y.loc[common]
                contrast_rows.append({"domain": domain, "contrast": label, "metric": metric,
                                      "mean_difference": diff.mean(), "sd_difference": diff.std(ddof=1),
                                      "sem_difference": diff.sem(), "ci95": 1.96 * diff.sem(),
                                      "n_pairs": len(diff)})
    contrasts = pd.DataFrame(contrast_rows)

    raw.to_csv(outdir / "A0ABC_cycling_raw.csv", index=False)
    trial_domain.to_csv(outdir / "A0ABC_trial_domain_means.csv", index=False)
    summary.to_csv(outdir / "A0ABC_domain_summary.csv", index=False)
    contrasts.to_csv(outdir / "A0ABC_paired_factorial_contrasts.csv", index=False)
    plot_ablation(summary, outdir)
    return summary, contrasts


def plot_ablation(summary: pd.DataFrame, outdir: Path) -> None:
    """Plot the four-condition cycling ablation in the manuscript's bar style.

    A0 isolates baseline frequencies and fixed coupling; A adds VAD-dependent
    frequencies; B adds adaptive cycling to baseline frequencies; and C is the
    full model. Grouped bars and 95% trial-level confidence intervals make the
    four mechanisms directly comparable for every RSE domain.
    """
    order = (LABELS[2], LABELS[1], LABELS[0], LABELS[3], LABELS[4])
    specs = (("switch_rate", "DMN-FPN switch rate", "Switch rate (Hz)"),
             ("dwell_balance", "DMN-FPN dwell balance", "DMN-FPN dwell balance"),
             ("dmn_mean_dwell", "Mean DMN-led dwell duration", "Mean DMN-led dwell (s)"),
             ("fpn_mean_dwell", "Mean FPN-led dwell duration", "Mean FPN-led dwell (s)"))
    versions = tuple(ABLATION_VERSIONS)
    x = np.arange(len(order)); width=.18
    offsets = dict(zip(versions, (-1.5*width, -.5*width, .5*width, 1.5*width)))
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.7))
        title = "TPM A0/A/B/C cycling ablation" + FIGURE_SUFFIX
        fig.suptitle(title, fontsize=15, fontweight="bold", y=.985)
        for ax, (metric, panel_title, ylabel) in zip(axes.flat, specs):
            for version in versions:
                z = summary[summary.version == version].set_index("domain").reindex(order)
                ax.bar(x+offsets[version], z[f"{metric}_mean"], width,
                       yerr=z[f"{metric}_ci95"], capsize=2.3,
                       color=ABLATION_COLORS[version], edgecolor="#222",
                       linewidth=.75, hatch=ABLATION_HATCHES[version])
            ax.set_title(panel_title, pad=7); ax.set_ylabel(ylabel)
            ax.set_xticks(x, [SHORT[d] for d in order], rotation=25, ha="right")
            ax.grid(axis="y", linestyle=":", linewidth=.55, alpha=.45)
            ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
            if metric == "dwell_balance":
                ax.axhline(0, color="#666", ls="--", lw=.9); ax.set_ylim(-1.05,1.05)
        handles=[Patch(facecolor=ABLATION_COLORS[v], edgecolor="#222",
                       hatch=ABLATION_HATCHES[v], label=v) for v in versions]
        fig.legend(handles=handles, title="Model version", frameon=False, ncol=4,
                   loc="upper center", bbox_to_anchor=(.5,.93),
                   handlelength=1.6, columnspacing=1.7)
        for letter, ax in zip("ABCD", axes.flat):
            ax.text(-.12,1.04,letter,transform=ax.transAxes,fontsize=12,
                    fontweight="bold",ha="left",va="bottom",clip_on=False)
        fig.subplots_adjust(left=.085,right=.985,bottom=.085,top=.82,
                            wspace=.22,hspace=.42)
        save_figure(fig,outdir,"ABC_cycling_comparison")

def plot_robustness_and_vad(validation: pd.DataFrame, robustness: pd.DataFrame,
                            vad: pd.DataFrame, baselines: pd.DataFrame,
                            outdir: Path) -> None:
    """Create the combined robustness and expected-range VAD figure.

    Panel A uses a single horizontal four-item legend placed inside the lower
    plotting region, immediately above the x axis and below the chance line.
    Panel B retains its compact two-column domain legend.
    """
    trial_accuracy = (validation.groupby(["N_G", "trial"])["correct"]
                      .mean().rename("accuracy").reset_index())
    validation_summary = trial_accuracy.groupby("N_G")["accuracy"].agg(["mean", "sem"])
    robustness_summary = robustness.groupby("N_G")["accuracy"].agg(["mean", "sem"])
    expanded = vad.assign(domain=vad["eligible_domains"].fillna("").str.split("|"))
    expanded = expanded.explode("domain")
    expanded = expanded[expanded["domain"].isin(LABELS)]
    vad_domain = expanded.groupby(["N_G", "domain"])["correct"].mean().unstack()
    vad_overall = vad.groupby("N_G")["correct"].mean()
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.35), sharey=True)
        ax = axes[0]
        unperturbed = ax.errorbar(validation_summary.index, validation_summary["mean"],
                    yerr=1.96 * validation_summary["sem"], fmt="o-", ms=4,
                    capsize=2.5, label="Unperturbed")
        perturbed = ax.errorbar(robustness_summary.index, robustness_summary["mean"],
                    yerr=1.96 * robustness_summary["sem"], fmt="s-", ms=4,
                    capsize=2.5, label="±30%")
        nonchance = baselines[baselines["model"] != "Chance"]
        vad_line = None
        if len(nonchance):
            vad_line = ax.axhline(float(nonchance["loocv_accuracy"].max()), color="#009E73",
                       ls="--", lw=1.2, label="VAD-only")
        chance = baselines[baselines["model"] == "Chance"]
        chance_line = ax.axhline(float(chance["loocv_accuracy"].iloc[0]) if len(chance) else .20,
                   color="#777777", ls=":", lw=1.2, label="Chance")
        ax.set_title("Robustness and baselines" + FIGURE_SUFFIX, pad=7)
        ax.set_xlabel(r"$N_G$"); ax.set_ylabel("Accuracy")
        # Arrange all four entries in one horizontal row. The anchor is inside
        # the axes, below the chance line but above the x axis, so it cannot be
        # clipped by tight-bounding-box export.
        handles = [h for h in (vad_line, chance_line, unperturbed, perturbed) if h is not None]
        labels = [h.get_label() for h in handles]
        ax.legend(handles, labels, frameon=False, loc="lower center",
                  bbox_to_anchor=(.5, .035), ncol=4, fontsize=6.4,
                  handlelength=1.8, columnspacing=.8, handletextpad=.35,
                  borderaxespad=0, labelspacing=.2)
        ax = axes[1]
        for domain in LABELS:
            if domain in vad_domain.columns:
                ax.plot(vad_domain.index, vad_domain[domain], "o-", ms=2.8,
                        lw=1.0, color=COLORS[domain], label=SHORT[domain])
        ax.plot(vad_overall.index, vad_overall.values, "k^-", ms=5,
                lw=1.4, label="Overall")
        ax.set_title("VAD expected-range accuracy" + FIGURE_SUFFIX, pad=7)
        ax.set_xlabel(r"$N_G$")
        ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.3,
                  handlelength=1.8, columnspacing=.9, labelspacing=.25)
        for letter, ax in zip("AB", axes):
            ax.text(-0.105, 1.035, letter, transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9.5,
                    fontweight="bold", clip_on=False)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(sorted(vad["N_G"].unique()))
            ax.spines[["top", "right"]].set_visible(False)
        fig.subplots_adjust(left=.09, right=.985, bottom=.18, top=.86, wspace=.16)
        save_figure(fig, outdir, "robustness_and_vad_combined")

def run_phenomenological_weight_perturbation(features: pd.DataFrame, outdir: Path,
                                              n_perturbations: int = 1000,
                                              perturbation: float = 0.25,
                                              seed: int = 1) -> Dict[str, object]:
    """Perturb index weights and save robustness statistics plus a mean heat map."""
    required = sorted({name for weights in INDEX_WEIGHTS.values() for name in weights})
    missing = sorted(set(required) - set(features.columns))
    if missing:
        raise KeyError("Missing index features: " + ", ".join(missing))
    z = {}
    for name in required:
        sd = float(features[name].std(ddof=1))
        z[name] = (features[name].to_numpy() - float(features[name].mean())) / (sd if sd > 0 else 1.0)
    domains = features["domain"].to_numpy()
    groups = {domain: np.flatnonzero(domains == domain) for domain in LABELS}

    def matrix_for(weights):
        scores = {}
        for index, terms in weights.items():
            numerator = sum(weight * z[name] for name, weight in terms.items())
            scores[index] = numerator / sum(abs(weight) for weight in terms.values())
        return np.array([[float(np.mean(scores[index][groups[domain]]))
                          for index in INDEX_ORDER] for domain in LABELS])

    def diagonal_holds(matrix):
        return all(int(np.argmax(matrix[row])) == row for row in range(5))

    rng = np.random.default_rng(seed)
    baseline_matrix = matrix_for(INDEX_WEIGHTS)
    matrices = np.empty((n_perturbations, 5, 5), dtype=float)
    preserved = np.zeros(n_perturbations, dtype=bool)
    for trial in range(n_perturbations):
        weights = {
            index: {name: weight * float(rng.uniform(1-perturbation, 1+perturbation))
                    for name, weight in terms.items()}
            for index, terms in INDEX_WEIGHTS.items()
        }
        matrices[trial] = matrix_for(weights)
        preserved[trial] = diagonal_holds(matrices[trial])
        if trial == 0 or trial + 1 == n_perturbations or (trial + 1) % max(1, n_perturbations // 100) == 0:
            print(f"\rPhenomenological weight perturbations: {trial+1:,}/{n_perturbations:,} "
                  f"({100*(trial+1)/n_perturbations:5.1f}%)", end="", flush=True)

    print()
    mean_heat = pd.DataFrame(matrices.mean(axis=0), index=LABELS, columns=INDEX_ORDER)
    sd_heat = pd.DataFrame(matrices.std(axis=0, ddof=1), index=LABELS, columns=INDEX_ORDER)
    mean_heat.to_csv(outdir / "phenomenological_profile_perturbed_mean.csv")
    sd_heat.to_csv(outdir / "phenomenological_profile_perturbed_sd.csv")
    pd.DataFrame({"perturbation_trial": np.arange(n_perturbations),
                  "full_diagonal_preserved": preserved.astype(int)}).to_csv(
                      outdir / "phenomenological_perturbation_trials.csv", index=False)
    plot_phenomenology(
        mean_heat, outdir,
        stem="phenomenological_profile_perturbed_mean",
        title=f"Phenomenological profiles: mean of {n_perturbations:,} perturbed index systems")

    result = {
        "baseline_full_diagonal": bool(diagonal_holds(baseline_matrix)),
        "mean_perturbed_full_diagonal": bool(diagonal_holds(mean_heat.to_numpy())),
        "n_perturbations": int(n_perturbations),
        "perturbation_fraction": float(perturbation),
        "n_preserving_full_diagonal": int(preserved.sum()),
        "pct_preserving_full_diagonal": float(100.0 * preserved.mean()),
        "seed": int(seed),
    }
    pd.DataFrame([result]).to_csv(outdir / "phenomenological_weight_perturbation.csv", index=False)
    (outdir / "phenomenological_weight_perturbation.json").write_text(json.dumps(result, indent=2))
    return result

def _criticality_trial_worker(task: tuple) -> Dict[str, object]:
    """Evaluate one scenario realization for one lambda/C_GG candidate.

    The protocol intentionally matches the production validation protocol:
    T=130 s, warm-up=35 s, dt=0.02 s, and save_dt=0.04 s unless explicit
    values are supplied by the criticality-search command line.
    """
    (stage, trial, scenario_index, n_per, lam, cintra, noise,
     T, warm, seed_offset) = task
    name, v, a, d, domain = SCENARIOS[scenario_index]
    seed = seed_offset + trial * 1009 + scenario_index * 37
    result = simulate(
        v, a, d, n_per=n_per, T=T, warm=warm,
        dt=INTEGRATION_DT, save_dt=ANALYSIS_SAVE_DT,
        seed=seed, lam=lam, cintra=cintra,
        dynamical_noise=noise,
    )
    predicted, _ = classify(v, a, d, result)
    features = extract_features(result)
    return {
        "stage": stage, "trial": trial, "scenario_index": scenario_index,
        "scenario": name, "domain": domain, "lambda": lam,
        "cintra": cintra, "predicted": predicted,
        "correct": int(predicted == domain),
        **features,
    }


def _accuracy_lower_95(trial_accuracy: pd.Series) -> float:
    """Normal-approximation lower 95% bound across independent trial means."""
    values = pd.Series(trial_accuracy, dtype=float).dropna()
    if len(values) <= 1:
        return float(values.mean()) if len(values) else np.nan
    return float(max(0.0, values.mean() - 1.96 * values.sem()))


def _summarize_criticality_candidate(raw: pd.DataFrame) -> Dict[str, object]:
    """Aggregate one candidate while retaining domain and network safeguards."""
    trial_accuracy = raw.groupby("trial")["correct"].mean()
    domain_accuracy = raw.groupby("domain")["correct"].mean().reindex(LABELS)
    sync_cols = [f"R_{name}" for name in NETWORK_NAMES]
    meta_cols = [f"M_{name}" for name in NETWORK_NAMES]
    sync = raw[sync_cols].mean()
    meta = raw[meta_cols].mean()
    mean_meta = float(meta.mean())
    meta_sd_across_networks = float(meta.std(ddof=0))
    balanced_meta = mean_meta - 0.25 * meta_sd_across_networks
    return {
        "lambda": float(raw["lambda"].iloc[0]),
        "cintra": float(raw["cintra"].iloc[0]),
        "n_trials": int(raw["trial"].nunique()),
        "n_simulations": int(len(raw)),
        "accuracy": float(raw["correct"].mean()),
        "accuracy_lower_95": _accuracy_lower_95(trial_accuracy),
        "minimum_domain_accuracy": float(domain_accuracy.min()),
        "macro_domain_accuracy": float(domain_accuracy.mean()),
        **{f"accuracy_{SHORT[d]}": float(domain_accuracy.loc[d]) for d in LABELS},
        **{f"sync_{name}": float(sync[f"R_{name}"]) for name in NETWORK_NAMES},
        **{f"meta_{name}": float(meta[f"M_{name}"]) for name in NETWORK_NAMES},
        "mean_network_synchrony": float(sync.mean()),
        "min_network_synchrony": float(sync.min()),
        "max_network_synchrony": float(sync.max()),
        "mean_network_metastability": mean_meta,
        "metastability_sd_across_networks": meta_sd_across_networks,
        "balanced_metastability": float(balanced_meta),
        "mean_statistical_complexity": float(raw["C"].mean()),
        "mean_permutation_entropy": float(raw["H"].mean()),
        "mean_global_synchrony": float(raw["sync_global"].mean()),
        "mean_global_metastability": float(raw["meta_global"].mean()),
        "mean_switch_rate": float(raw["switch_rate"].mean()),
        "mean_dwell_balance": float(raw["dwell_balance"].mean()),
        "zero_switch_fraction": float(raw["zero_switch"].mean()),
        "dmn_only_fraction": float((raw["dmn_fraction"] >= 0.999).mean()),
        "fpn_only_fraction": float((raw["fpn_fraction"] >= 0.999).mean()),
    }


def _mark_criticality_feasibility(
    table: pd.DataFrame, *, accuracy_floor: float, domain_floor: float,
    macro_accuracy_floor: float, sync_low: float, sync_high: float,
    degenerate_fraction_max: float, use_accuracy_ci: bool,
) -> pd.DataFrame:
    """Add transparent constraint flags; never silently relax a criterion."""
    out = table.copy()
    accuracy_column = "accuracy_lower_95" if use_accuracy_ci else "accuracy"
    out["passes_accuracy"] = out[accuracy_column] >= accuracy_floor
    out["passes_domain_floor"] = out["minimum_domain_accuracy"] >= domain_floor
    out["passes_macro_accuracy"] = out["macro_domain_accuracy"] >= macro_accuracy_floor
    out["passes_synchrony"] = (
        (out["min_network_synchrony"] >= sync_low)
        & (out["max_network_synchrony"] <= sync_high)
    )
    out["passes_cycling"] = (
        (out["zero_switch_fraction"] <= degenerate_fraction_max)
        & (out["dmn_only_fraction"] <= degenerate_fraction_max)
        & (out["fpn_only_fraction"] <= degenerate_fraction_max)
    )
    # Complexity is retained for ranking, not used as a hard feasibility gate.
    out["complexity_floor"] = np.nan
    out["passes_complexity"] = True
    out["passes_primary_constraints"] = (
        out["passes_accuracy"] & out["passes_domain_floor"]
        & out["passes_macro_accuracy"]
        & out["passes_synchrony"] & out["passes_cycling"]
    )
    return out


def _add_neighborhood_feasibility(table: pd.DataFrame, step: float,
                                  minimum_fraction: float) -> pd.DataFrame:
    """Measure whether a candidate belongs to a feasible region, not a grid spike."""
    out = table.copy()
    lookup = {
        (round(float(r["lambda"]), 10), round(float(r["cintra"]), 10)):
        bool(r["passes_primary_constraints"])
        for _, r in out.iterrows()
    }
    fractions, counts, available = [], [], []
    offsets = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
               if not (di == 0 and dj == 0)]
    for _, row in out.iterrows():
        flags = []
        for di, dj in offsets:
            key = (round(float(row["lambda"] + di * step), 10),
                   round(float(row["cintra"] + dj * step), 10))
            if key in lookup:
                flags.append(lookup[key])
        available.append(len(flags))
        counts.append(int(sum(flags)))
        fractions.append(float(np.mean(flags)) if flags else 0.0)
    out["available_neighbors"] = available
    out["feasible_neighbors"] = counts
    out["feasible_neighbor_fraction"] = fractions
    out["passes_neighborhood"] = out["feasible_neighbor_fraction"] >= minimum_fraction
    out["passes_all_constraints"] = (
        out["passes_primary_constraints"] & out["passes_neighborhood"]
    )
    return out


def criticality_search(
    n_per: int, trials: int, jobs: int, outdir: Path,
    coarse_step: float = .5, fine_radius: float = .5,
    fine_step: float = .1, noise: bool = False, *,
    T: float = 130.0, warm: float = 35.0,
    fine_trials: int | None = None, confirmation_trials: int = 100,
    confirmation_candidates: int = 8,
    accuracy_floor: float = .90, domain_floor: float = .75,
    macro_accuracy_floor: float = .90,
    sync_low: float = .30, sync_high: float = .70,
    degenerate_fraction_max: float = .25,
    neighbor_fraction_min: float = .60,
    search_seed_offset: int = 100_000,
    fine_seed_offset: int = 200_000,
    confirmation_seed_offset: int = 300_000,
) -> Dict[str, object]:
    """Constrained, full-protocol, criticality-inspired parameter search.

    Selection hierarchy:
      1. overall, macro-domain, minimum-domain, synchrony, and cycling constraints;
      2. locally feasible parameter neighborhood;
      3. near-optimal balanced metastability (one-SE rule);
      4. accuracy lower bound, domain floor, neighborhood stability, complexity.

    The original scenario set should be used for primary model selection. The
    new-rater set is best retained as an external generalization analysis.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    fine_trials = int(fine_trials if fine_trials is not None else trials)

    protocol = {
        "T": T, "warm": warm, "dt": INTEGRATION_DT,
        "save_dt": ANALYSIS_SAVE_DT, "N_G": n_per,
        "minimum_dwell_seconds": 0.5,
        "accuracy_floor": accuracy_floor, "domain_floor": domain_floor,
        "macro_accuracy_floor": macro_accuracy_floor,
        "synchrony_band": [sync_low, sync_high],
        "degenerate_fraction_max": degenerate_fraction_max,
        "neighbor_fraction_min": neighbor_fraction_min,
        "balanced_metastability_penalty": 0.25,
        "search_seed_offset": search_seed_offset,
        "fine_seed_offset": fine_seed_offset,
        "confirmation_seed_offset": confirmation_seed_offset,
        "scenario_set": CURRENT_SCENARIO_SET,
    }
    (outdir / "criticality_protocol.json").write_text(json.dumps(protocol, indent=2))

    def evaluate_points(points, stage, n_trials, seed_offset):
        summaries = []
        raw_frames = []
        for point_i, (lam, cintra) in enumerate(points, 1):
            tasks = (
                (stage, trial, i, n_per, float(lam), float(cintra), noise,
                 T, warm, seed_offset)
                for trial in range(n_trials) for i in range(len(SCENARIOS))
            )
            raw = pd.DataFrame(_run_tasks(
                _criticality_trial_worker, tasks, jobs,
                f"Criticality {stage} {point_i}/{len(points)}"
            ))
            summaries.append(_summarize_criticality_candidate(raw))
            raw_frames.append(raw)
            print(
                f"Criticality {stage} grid: {point_i}/{len(points)} "
                f"({100*point_i/len(points):5.1f}%)", flush=True
            )
        return pd.DataFrame(summaries), pd.concat(raw_frames, ignore_index=True)

    # Broad coarse screen.
    coarse_values = np.arange(.5, 5.0 + coarse_step / 2, coarse_step)
    coarse_points = [(float(l), float(c)) for l in coarse_values for c in coarse_values]
    coarse, coarse_raw = evaluate_points(
        coarse_points, "coarse", int(trials), search_seed_offset)
    coarse = _mark_criticality_feasibility(
        coarse, accuracy_floor=accuracy_floor, domain_floor=domain_floor,
        sync_low=sync_low, sync_high=sync_high,
        degenerate_fraction_max=degenerate_fraction_max,
        use_accuracy_ci=False, macro_accuracy_floor=macro_accuracy_floor,
    )
    coarse.to_csv(outdir / "criticality_coarse_search_summary.csv", index=False)
    coarse_raw.to_csv(outdir / "criticality_coarse_search_raw.csv", index=False)

    coarse_valid = coarse[coarse["passes_primary_constraints"]].copy()
    if coarse_valid.empty:
        raise RuntimeError(
            "No coarse-grid candidate met the prespecified accuracy, domain, "
            "synchrony, cycling, and complexity constraints. The search stopped "
            "without silently relaxing the criteria."
        )
    coarse_center = coarse_valid.sort_values(
        ["balanced_metastability", "accuracy", "mean_statistical_complexity"],
        ascending=False,
    ).iloc[0]

    # Fine grid around the best feasible coarse region.
    l_values = np.arange(
        max(.1, coarse_center["lambda"] - fine_radius),
        coarse_center["lambda"] + fine_radius + fine_step / 2, fine_step)
    c_values = np.arange(
        max(.1, coarse_center["cintra"] - fine_radius),
        coarse_center["cintra"] + fine_radius + fine_step / 2, fine_step)
    fine_points = [(float(l), float(c)) for l in l_values for c in c_values]
    fine, fine_raw = evaluate_points(
        fine_points, "fine", fine_trials, fine_seed_offset)
    fine = _mark_criticality_feasibility(
        fine, accuracy_floor=accuracy_floor, domain_floor=domain_floor,
        sync_low=sync_low, sync_high=sync_high,
        degenerate_fraction_max=degenerate_fraction_max,
        use_accuracy_ci=False, macro_accuracy_floor=macro_accuracy_floor,
    )
    fine = _add_neighborhood_feasibility(
        fine, fine_step, neighbor_fraction_min)
    fine.to_csv(outdir / "criticality_fine_search_summary.csv", index=False)
    fine_raw.to_csv(outdir / "criticality_fine_search_raw.csv", index=False)

    fine_valid = fine[fine["passes_all_constraints"]].copy()
    if fine_valid.empty:
        raise RuntimeError(
            "No fine-grid candidate met all primary and neighborhood constraints. "
            "Inspect criticality_fine_search_summary.csv; no fallback was selected."
        )

    # Confirm a short list with independent seeds and the same full protocol.
    shortlist = fine_valid.sort_values(
        ["balanced_metastability", "accuracy", "minimum_domain_accuracy",
         "feasible_neighbor_fraction", "mean_statistical_complexity"],
        ascending=False,
    ).head(int(confirmation_candidates))
    confirmation_points = list(zip(shortlist["lambda"], shortlist["cintra"]))
    confirmation, confirmation_raw = evaluate_points(
        confirmation_points, "confirmation", int(confirmation_trials),
        confirmation_seed_offset)

    # Confirmation applies the strict lower confidence bound with the same
    # domain, synchrony, cycling, and neighborhood criteria.
    confirmation = _mark_criticality_feasibility(
        confirmation, accuracy_floor=accuracy_floor, domain_floor=domain_floor,
        sync_low=sync_low, sync_high=sync_high,
        degenerate_fraction_max=degenerate_fraction_max,
        use_accuracy_ci=True, macro_accuracy_floor=macro_accuracy_floor,
    )
    neighbor_map = fine.set_index(["lambda", "cintra"])[
        ["available_neighbors", "feasible_neighbors",
         "feasible_neighbor_fraction", "passes_neighborhood"]
    ]
    confirmation = confirmation.join(
        neighbor_map, on=["lambda", "cintra"])
    confirmation["passes_all_constraints"] = (
        confirmation["passes_primary_constraints"]
        & confirmation["passes_neighborhood"].fillna(False)
    )
    confirmation.to_csv(outdir / "criticality_confirmation_summary.csv", index=False)
    confirmation_raw.to_csv(outdir / "criticality_confirmation_raw.csv", index=False)

    confirmed = confirmation[confirmation["passes_all_constraints"]].copy()
    if confirmed.empty:
        raise RuntimeError(
            "No shortlisted candidate retained a 95% lower accuracy bound >= "
            f"{accuracy_floor:.2f} under independent confirmation seeds. No "
            "operating point was selected."
        )

    # One-standard-error metastability rule. Estimate candidate-level SE from
    # confirmed trial means, then favor accuracy and regional stability among
    # statistically near-optimal metastability candidates.
    trial_network_meta = (
        confirmation_raw.groupby(["lambda", "cintra", "trial"])
        [[f"M_{name}" for name in NETWORK_NAMES]].mean()
    )
    trial_balanced_meta = (
        trial_network_meta.mean(axis=1)
        - 0.25 * trial_network_meta.std(axis=1, ddof=0)
    ).rename("trial_balanced_metastability").reset_index()
    balanced_meta_sem = trial_balanced_meta.groupby(["lambda", "cintra"])[
        "trial_balanced_metastability"
    ].sem().rename("balanced_metastability_sem")
    confirmed = confirmed.join(balanced_meta_sem, on=["lambda", "cintra"])
    best_meta_row = confirmed.sort_values(
        "balanced_metastability", ascending=False).iloc[0]
    one_se_cutoff = float(
        best_meta_row["balanced_metastability"]
        - best_meta_row.get("balanced_metastability_sem", 0.0)
    )
    confirmed["within_one_se_of_best_metastability"] = (
        confirmed["balanced_metastability"] >= one_se_cutoff)
    near_optimal = confirmed[
        confirmed["within_one_se_of_best_metastability"]
    ].copy()
    winner = near_optimal.sort_values(
        ["accuracy_lower_95", "minimum_domain_accuracy",
         "feasible_neighbor_fraction", "mean_statistical_complexity",
         "balanced_metastability"],
        ascending=False,
    ).iloc[0]

    confirmation_final = confirmation.merge(
        confirmed[["lambda", "cintra", "balanced_metastability_sem",
                   "within_one_se_of_best_metastability"]],
        on=["lambda", "cintra"], how="left"
    )
    confirmation_final["within_one_se_of_best_metastability"] = (
        confirmation_final["within_one_se_of_best_metastability"].fillna(False)
    )
    confirmation_final.to_csv(
        outdir / "criticality_confirmation_summary.csv", index=False
    )
    selection = {k: (bool(v) if isinstance(v, (np.bool_, bool))
                     else int(v) if isinstance(v, (np.integer,))
                     else float(v) if isinstance(v, (np.floating,))
                     else v)
                 for k, v in winner.to_dict().items()}
    selection.update({
        "criterion": (
            "Full-protocol constrained selection: overall, macro-domain, and minimum-domain accuracy floors, intermediate "
            "synchrony, nondegenerate cycling, a locally feasible neighborhood, "
            "and near-optimal balanced within-network metastability. Statistical "
            "complexity is used only as a tie-breaker; confirmation uses independent seeds."
        ),
        "one_se_metastability_cutoff": one_se_cutoff,
        "selection_scenario_set": CURRENT_SCENARIO_SET,
        "production_protocol": protocol,
    })
    (outdir / "criticality_selected_v2.json").write_text(
        json.dumps(selection, indent=2))
    pd.DataFrame([selection]).drop(columns=["production_protocol"], errors="ignore").to_csv(
        outdir / "criticality_selected_v2.csv", index=False)
    return selection

def _domain_means_from_summary(source: pd.DataFrame) -> pd.DataFrame:
    """Accept either A0ABC domain-summary or scenario-summary output."""
    metrics = ("switch_rate", "dwell_balance", "dmn_mean_dwell", "fpn_mean_dwell")
    if {f"{m}_mean" for m in metrics}.issubset(source.columns):
        out = source[["version", "domain"] + [f"{m}_mean" for m in metrics]].copy()
        return out.rename(columns={f"{m}_mean": m for m in metrics})
    required = {"version", "domain", "scenario", *metrics}
    missing = sorted(required - set(source.columns))
    if missing:
        raise KeyError("Comparison summary is missing: " + ", ".join(missing))
    return source.groupby(["version", "domain"], as_index=False)[list(metrics)].mean()

def plot_external_minus_original(new_source: pd.DataFrame, original_source: pd.DataFrame,
                                 outdir: Path) -> None:
    """Plot descriptive external-minus-original differences for the paper."""
    new = _domain_means_from_summary(new_source)
    original = _domain_means_from_summary(original_source)
    metrics=(("switch_rate","DMN-FPN switch rate","Hz"),
             ("dwell_balance","DMN-FPN dwell balance","index units"),
             ("dmn_mean_dwell","Mean DMN-led dwell duration","s"),
             ("fpn_mean_dwell","Mean FPN-led dwell duration","s"))
    merged=new.merge(original,on=["version","domain"],suffixes=("_new","_original"))
    for metric,_,_ in metrics:
        merged[f"{metric}_difference"]=merged[f"{metric}_new"]-merged[f"{metric}_original"]
    merged.to_csv(outdir/"external_minus_original_ablation_means.csv",index=False)
    order=(LABELS[2],LABELS[1],LABELS[0],LABELS[3],LABELS[4])
    versions=tuple(ABLATION_VERSIONS); x=np.arange(5); width=.18
    offsets=dict(zip(versions,(-1.5*width,-.5*width,.5*width,1.5*width)))
    with plt.rc_context(PAPER_STYLE):
        fig,axes=plt.subplots(2,2,figsize=(10.0,7.7))
        fig.suptitle("Change in cycling outcomes: external minus original scenarios",
                     fontsize=15,fontweight="bold",y=.985)
        for ax,(metric,title,unit) in zip(axes.flat,metrics):
            for version in versions:
                z=merged[merged.version==version].set_index("domain").reindex(order)
                ax.bar(x+offsets[version],z[f"{metric}_difference"],width,
                       color=ABLATION_COLORS[version],edgecolor="#222",
                       linewidth=.75,hatch=ABLATION_HATCHES[version])
            ax.axhline(0,color="#555",ls="--",lw=.9); ax.set_title(title,pad=7)
            ax.set_ylabel(f"External - original ({unit})")
            ax.set_xticks(x,[SHORT[d] for d in order],rotation=25,ha="right")
            ax.grid(axis="y",linestyle=":",linewidth=.55,alpha=.45)
            ax.set_axisbelow(True); ax.spines[["top","right"]].set_visible(False)
        handles=[Patch(facecolor=ABLATION_COLORS[v],edgecolor="#222",
                       hatch=ABLATION_HATCHES[v],label=v) for v in versions]
        fig.legend(handles=handles,title="Model version",frameon=False,ncol=4,
                   loc="upper center",bbox_to_anchor=(.5,.93))
        for letter,ax in zip("ABCD",axes.flat):
            ax.text(-.12,1.04,letter,transform=ax.transAxes,fontsize=12,
                    fontweight="bold",ha="left",va="bottom",clip_on=False)
        fig.subplots_adjust(left=.085,right=.985,bottom=.085,top=.82,wspace=.22,hspace=.42)
        save_figure(fig,outdir,"ABC_cycling_external_minus_original")

def plot_time_scale_metrics(features: pd.DataFrame, outdir: Path) -> None:
    """Save summaries and a four-panel figure for time-scale-sensitive metrics."""
    required = {"trial", "scenario", "domain", "switch_rate", "dmn_mean_dwell",
                "fpn_mean_dwell", "mean_dwell", "n_switches", "n_cycles",
                "dwell_balance", "dwell_ratio", "dmn_fraction", "fpn_fraction",
                "zero_switch", "dt_save", "ordinal_delay_seconds",
                "ordinal_window_span_seconds"}
    missing = sorted(required - set(features.columns))
    if missing:
        raise KeyError("Time-scale analysis is missing: " + ", ".join(missing))
    affected = features[["trial", "scenario", "domain", "dt_integration", "dt_save",
                         "ordinal_delay_samples", "ordinal_delay_seconds",
                         "ordinal_window_span_seconds", "switch_rate", "n_switches",
                         "n_cycles", "dmn_mean_dwell", "fpn_mean_dwell", "mean_dwell",
                         "dwell_balance", "dwell_ratio", "dmn_fraction", "fpn_fraction",
                         "zero_switch", "threshold", "H", "C"]].copy()
    affected.to_csv(outdir / "time_scale_sensitive_metrics_raw.csv", index=False)
    scenario = affected.groupby(["scenario", "domain"], as_index=False).mean(numeric_only=True)
    scenario.to_csv(outdir / "time_scale_sensitive_scenario_means.csv", index=False)
    trial_domain = affected.groupby(["trial", "domain"], as_index=False).mean(numeric_only=True)
    trial_domain.to_csv(outdir / "time_scale_sensitive_trial_domain_means.csv", index=False)
    summary_rows = []
    for domain in LABELS:
        z = trial_domain[trial_domain.domain == domain]
        row = {"domain": domain, "n_trial_domain_observations": len(z)}
        for metric in ("switch_rate", "dmn_mean_dwell", "fpn_mean_dwell", "mean_dwell",
                       "n_switches", "n_cycles", "dwell_balance", "dwell_ratio",
                       "dmn_fraction", "fpn_fraction", "zero_switch", "H", "C"):
            row[f"{metric}_mean"] = z[metric].mean()
            row[f"{metric}_sd"] = z[metric].std(ddof=1)
            row[f"{metric}_sem"] = z[metric].sem()
            row[f"{metric}_ci95"] = 1.96 * z[metric].sem()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(outdir / "time_scale_sensitive_domain_summary.csv", index=False)
    order = (LABELS[2], LABELS[1], LABELS[0], LABELS[3], LABELS[4])
    specs = (("switch_rate", "DMN-FPN switch rate", "Switch rate (Hz)"),
             ("dmn_mean_dwell", "Mean DMN-led dwell", "Duration (s)"),
             ("fpn_mean_dwell", "Mean FPN-led dwell", "Duration (s)"),
             ("mean_dwell", "Mean dwell across states", "Duration (s)"))
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.6))
        rng = np.random.default_rng(0)
        for ax, (metric, title, ylabel) in zip(axes.flat, specs):
            means = [trial_domain.loc[trial_domain.domain == d, metric].mean() for d in order]
            errors = [1.96 * trial_domain.loc[trial_domain.domain == d, metric].sem() for d in order]
            ax.bar(range(5), means, yerr=errors, capsize=3,
                   color=[COLORS[d] for d in order], alpha=.70, edgecolor="#333")
            for i, domain in enumerate(order):
                vals = scenario.loc[scenario.domain == domain, metric].to_numpy()
                ax.scatter(i + rng.uniform(-.08, .08, len(vals)), vals, s=16,
                           facecolors="none", edgecolors=COLORS[domain], linewidths=.8)
            ax.set_xticks(range(5), [SHORT[d] for d in order], rotation=25, ha="right")
            ax.set_title(title); ax.set_ylabel(ylabel)
            ax.spines[["top", "right"]].set_visible(False)
        add_panel_labels(axes, "ABCD", x=-.11, y=1.035, fontsize=10)
        fig.suptitle("Time-scale-corrected switching and dwell metrics" + FIGURE_SUFFIX,
                     fontsize=12, fontweight="bold", y=.985)
        fig.subplots_adjust(left=.10, right=.985, bottom=.12, top=.90,
                            wspace=.25, hspace=.46)
        save_figure(fig, outdir, "time_scale_corrected_dwell_and_switching")


def run_time_metrics_only(args: argparse.Namespace, outdir: Path) -> None:
    """Run only entropy/complexity and time-scale-sensitive cycling analyses."""
    features = run_feature_trials(args.feature_trials, args.nper, SELECTED_LAMBDA,
                                  SELECTED_CINTRA, args.dynamical_noise, args.jobs)
    features.to_csv(outdir / "features_time_metrics_raw.csv", index=False)
    plot_entropy_complexity(features, outdir)
    plot_time_scale_metrics(features, outdir)
    audit = {
        "integration_dt_seconds": INTEGRATION_DT,
        "saved_series_dt_seconds": ANALYSIS_SAVE_DT,
        "save_every_integration_steps": int(round(ANALYSIS_SAVE_DT / INTEGRATION_DT)),
        "ordinal_order": ORDINAL_ORDER,
        "ordinal_delay_samples": ORDINAL_DELAY_SAMPLES,
        "ordinal_delay_seconds": ORDINAL_DELAY_SAMPLES * ANALYSIS_SAVE_DT,
        "ordinal_window_span_seconds": (ORDINAL_ORDER - 1) * ORDINAL_DELAY_SAMPLES * ANALYSIS_SAVE_DT,
        "scenario_set": CURRENT_SCENARIO_SET,
        "feature_trials": args.feature_trials,
        "n_scenarios": len(SCENARIOS),
    }
    (outdir / "TIME_SCALE_AUDIT.json").write_text(json.dumps(audit, indent=2))


def _icc_two_way_random_absolute(ratings: np.ndarray) -> Dict[str, float]:
    """Return Shrout-Fleiss/McGraw-Wong ICC(2,1) and ICC(2,k).

    Rows are targets/scenarios and columns are raters. Missing values are not
    accepted because balanced raw rater data are required for this ANOVA form.
    """
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ICC requires at least two scenarios and two raters.")
    if not np.isfinite(x).all():
        raise ValueError("ICC input contains missing or non-finite ratings.")
    n, k = x.shape
    grand = x.mean()
    target_means = x.mean(axis=1)
    rater_means = x.mean(axis=0)
    ss_targets = k * np.sum((target_means - grand) ** 2)
    ss_raters = n * np.sum((rater_means - grand) ** 2)
    ss_error = np.sum((x - target_means[:, None] - rater_means[None, :] + grand) ** 2)
    ms_targets = ss_targets / (n - 1)
    ms_raters = ss_raters / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denom_single = ms_targets + (k - 1) * ms_error + k * (ms_raters - ms_error) / n
    denom_average = ms_targets + (ms_raters - ms_error) / n
    return {
        "n_scenarios": int(n), "n_raters": int(k),
        "MS_scenarios": float(ms_targets), "MS_raters": float(ms_raters),
        "MS_error": float(ms_error),
        "ICC_2_1_absolute_single": float((ms_targets - ms_error) / denom_single) if denom_single else np.nan,
        "ICC_2_k_absolute_average": float((ms_targets - ms_error) / denom_average) if denom_average else np.nan,
    }


def run_icc_analysis(csv_path: Path, outdir: Path) -> pd.DataFrame:
    """Compute VAD inter-rater reliability from balanced raw ratings.

    Required long-format columns: scenario, rater, V, A, D. The file must hold
    repeated ratings of all 25 scenarios in the active scenario set by at least
    two raters. Aggregated scenario means cannot estimate inter-rater reliability.
    """
    data = pd.read_csv(csv_path.expanduser().resolve())
    required = {"scenario", "rater", "V", "A", "D"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise KeyError("ICC ratings CSV is missing: " + ", ".join(missing))
    if data.duplicated(["scenario", "rater"]).any():
        raise ValueError("Each scenario-rater pair must occur exactly once.")
    expected = {s[0] for s in SCENARIOS}
    observed = set(data["scenario"].astype(str))
    if observed != expected:
        absent, extra = sorted(expected - observed), sorted(observed - expected)
        raise ValueError(f"ICC file must contain the 25 scenarios in {CURRENT_SCENARIO_SET!r}. Missing={absent}; extra={extra}")
    rows = []
    for dimension in ("V", "A", "D"):
        wide = data.pivot(index="scenario", columns="rater", values=dimension).reindex(sorted(expected))
        result = _icc_two_way_random_absolute(wide.to_numpy())
        rows.append({"dimension": dimension, **result})
    output = pd.DataFrame(rows)
    icc_stem = "new_rater_scenarios_ICC" if CURRENT_SCENARIO_SET == "new-rater" else "original_scenarios_ICC"
    output.to_csv(outdir / f"{icc_stem}.csv", index=False)
    (outdir / f"{icc_stem}.json").write_text(
        json.dumps(output.to_dict(orient="records"), indent=2))
    return output


# =============================================================================
# 7. TOP-LEVEL WORKFLOW
# =============================================================================

def make_output_directory(root: Path, mode: str, scenario_set: str = "original") -> Path:
    scenario_tag = "" if scenario_set == "original" else "_new_rater_scenarios_external_raters"
    outdir = root / "Results" / (datetime.now().strftime(f"%Y%m%d_%H%M%S_master_{mode}") + scenario_tag)
    outdir.mkdir(parents=True, exist_ok=False)
    return outdir


def run_representative_scenarios(trials: int, n_per: int, lam: float,
                                 cintra: float, outdir: Path) -> None:
    total_examples = len(EXAMPLE_SCENARIOS)
    for example_i, (domain, scenario_name) in enumerate(EXAMPLE_SCENARIOS.items(), 1):
        scenario_index = next(i for i, s in enumerate(SCENARIOS) if s[0] == scenario_name)
        _, v, a, d, _ = SCENARIOS[scenario_index]
        records = []
        for trial in range(trials):
            records.append({"result": simulate(v, a, d, n_per=n_per,
                                                seed=trial * 1009 + 23,
                                                lam=lam, cintra=cintra)})
        plot_scenario(records, scenario_name, outdir)
        print(f"Representative scenarios: {example_i}/{total_examples} "
              f"({100*example_i/total_examples:.1f}%)", flush=True)


def run_full_workflow(args: argparse.Namespace, outdir: Path) -> None:
    # Use the final selected values by default. The optional search can replace
    # them within this run and writes its full audit trail.
    lam, cintra = SELECTED_LAMBDA, SELECTED_CINTRA
    if args.run_criticality:
        chosen = criticality_search(
            args.nper, args.critical_trials, args.jobs, outdir,
            args.coarse_step, args.fine_radius, args.fine_step,
            args.dynamical_noise,
            T=args.critical_T, warm=args.critical_warm,
            fine_trials=args.critical_fine_trials,
            confirmation_trials=args.critical_confirmation_trials,
            confirmation_candidates=args.critical_confirmation_candidates,
            accuracy_floor=args.critical_accuracy_floor,
            domain_floor=args.critical_domain_floor,
            macro_accuracy_floor=args.critical_macro_accuracy_floor,
            sync_low=args.critical_sync_low,
            sync_high=args.critical_sync_high,
            degenerate_fraction_max=args.critical_degenerate_max,
            neighbor_fraction_min=args.critical_neighbor_fraction,
        )
        lam, cintra = chosen["lambda"], chosen["cintra"]
    else:
        chosen = {"lambda": lam, "cintra": cintra, "source": "final selected constants"}
        (outdir / "criticality_selected.json").write_text(json.dumps(chosen, indent=2))

    plot_coupling_matrix(outdir, cintra=cintra)
    run_representative_scenarios(args.scenario_trials, args.nper, lam, cintra, outdir)

    n_values = tuple(args.n_values)
    validation = run_validation(args.validation_trials, n_values, lam, cintra,
                                args.dynamical_noise, args.jobs)
    validation.to_csv(outdir / "validation_and_process_metrics_raw.csv", index=False)
    plot_process_signatures(validation, outdir, n_per=args.nper)

    baselines = compute_vad_baselines()
    baselines.to_csv(outdir / "vad_only_baselines.csv", index=False)

    robustness = run_robustness(args.robust_trials, n_values, lam, cintra,
                                args.dynamical_noise, args.jobs)
    robustness.to_csv(outdir / "robustness_raw.csv", index=False)

    vad = run_vad_grid_across_sizes(args.vad_step, args.vad_trials, n_values,
                                    lam, cintra, args.jobs)
    vad.to_csv(outdir / "vad_parameter_sweep_raw.csv", index=False)
    plot_robustness_and_vad(validation, robustness, vad, baselines, outdir)
    print("Combined robustness/VAD figure: complete", flush=True)

    features = run_feature_trials(args.feature_trials, args.nper, lam, cintra,
                                  args.dynamical_noise, args.jobs)
    features.to_csv(outdir / "features_N20_raw.csv", index=False)
    scored, heat, audit = add_phenomenological_indices(features)
    scored.to_csv(outdir / "phenomenological_indices_raw.csv", index=False)
    heat.to_csv(outdir / "phenomenological_profile_domain_means.csv")
    (outdir / "phenomenological_diagonal_audit.json").write_text(json.dumps(audit, indent=2))
    plot_phenomenology(heat, outdir)
    plot_entropy_complexity(features, outdir)
    if args.phenom_perturbations > 0:
        run_phenomenological_weight_perturbation(
            features, outdir, args.phenom_perturbations,
            args.phenom_perturbation_fraction, args.phenom_perturbation_seed)

    ablation_summary, _ = run_ablation(args.ablation_trials, args.nper, args.ablation_T,
                                      args.ablation_warm, lam, cintra, args.dynamical_noise,
                                      args.jobs, outdir)
    if CURRENT_SCENARIO_SET == "new-rater" and args.original_summary is not None:
        original_source = pd.read_csv(args.original_summary.expanduser().resolve())
        plot_external_minus_original(ablation_summary, original_source, outdir)

    summary = {
        "completed": True, "scenario_set": CURRENT_SCENARIO_SET,
        "selected_lambda": lam, "selected_cintra": cintra,
        "phenomenological_diagonal_dominant": audit["diagonal_dominant"],
        "n_scenarios": len(SCENARIOS), "network_names": NETWORK_NAMES,
    }
    (outdir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))


def run_robustness_vad_only(args: argparse.Namespace, outdir: Path) -> None:
    """Run only Figure 5 inputs and the combined robustness/VAD figure."""
    lam, cintra = SELECTED_LAMBDA, SELECTED_CINTRA
    n_values = tuple(args.n_values)
    validation = run_validation(args.validation_trials, n_values, lam, cintra,
                                args.dynamical_noise, args.jobs)
    validation.to_csv(outdir / "validation_and_process_metrics_raw.csv", index=False)
    baselines = compute_vad_baselines()
    baselines.to_csv(outdir / "vad_only_baselines.csv", index=False)
    robustness = run_robustness(args.robust_trials, n_values, lam, cintra,
                                args.dynamical_noise, args.jobs)
    robustness.to_csv(outdir / "robustness_raw.csv", index=False)
    vad = run_vad_grid_across_sizes(args.vad_step, args.vad_trials, n_values,
                                    lam, cintra, args.jobs)
    vad.to_csv(outdir / "vad_parameter_sweep_raw.csv", index=False)
    plot_robustness_and_vad(validation, robustness, vad, baselines, outdir)
    summary = {
        "completed": True, "analysis": "robustness_vad_only",
        "scenario_set": CURRENT_SCENARIO_SET,
        "N_G_values": list(n_values),
        "validation_trials": args.validation_trials,
        "robustness_trials": args.robust_trials,
        "vad_trials": args.vad_trials,
        "vad_step": args.vad_step,
    }
    (outdir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))

def _write_bundle_metadata(outdir: Path, args: argparse.Namespace) -> None:
    """Write an auditable record for one scenario-set rerun bundle."""
    payload = {
        "scenario_set": CURRENT_SCENARIO_SET,
        "figure_suffix": FIGURE_SUFFIX,
        "integration_dt_seconds": INTEGRATION_DT,
        "analysis_save_dt_seconds": ANALYSIS_SAVE_DT,
        "n_per_network": args.nper,
        "n_values": list(args.n_values),
        "validation_trials": args.validation_trials,
        "robustness_trials": args.robust_trials,
        "vad_trials": args.vad_trials,
        "vad_step": args.vad_step,
        "feature_trials": args.feature_trials,
        "scenario_trials": args.scenario_trials,
        "ablation_trials": args.ablation_trials,
        "ablation_T": args.ablation_T,
        "ablation_warm": args.ablation_warm,
        "phenomenology_recomputed": False,
    }
    (outdir / "BUNDLE_CONFIG.json").write_text(json.dumps(payload, indent=2))
    pd.DataFrame(SCENARIOS, columns=["scenario", "V", "A", "D", "domain"]).to_csv(
        outdir / "scenario_set_used.csv", index=False)


def run_one_reanalysis_bundle(args: argparse.Namespace, outdir: Path) -> pd.DataFrame:
    """Efficiently rerun every requested non-phenomenology numerical analysis.

    Validation simulations are computed once and reused for process signatures
    and the unperturbed side of the robustness/VAD figure. Feature simulations
    are computed once and reused for entropy-complexity and corrected dwell/time
    metrics. The representative examples and A0/A/B/C ablation require their own
    trajectories because they use different outputs or model conditions.
    """
    outdir.mkdir(parents=True, exist_ok=False)
    _write_bundle_metadata(outdir, args)
    plot_coupling_matrix(outdir)
    run_representative_scenarios(
        args.scenario_trials, args.nper, SELECTED_LAMBDA, SELECTED_CINTRA, outdir)

    n_values = tuple(args.n_values)
    validation = run_validation(
        args.validation_trials, n_values, SELECTED_LAMBDA, SELECTED_CINTRA,
        args.dynamical_noise, args.jobs)
    validation.to_csv(outdir / "validation_and_process_metrics_raw.csv", index=False)
    plot_process_signatures(validation, outdir, n_per=args.nper)

    baselines = compute_vad_baselines()
    baselines.to_csv(outdir / "vad_only_baselines.csv", index=False)
    robustness = run_robustness(
        args.robust_trials, n_values, SELECTED_LAMBDA, SELECTED_CINTRA,
        args.dynamical_noise, args.jobs)
    robustness.to_csv(outdir / "robustness_raw.csv", index=False)
    vad = run_vad_grid_across_sizes(
        args.vad_step, args.vad_trials, n_values, SELECTED_LAMBDA,
        SELECTED_CINTRA, args.jobs)
    vad.to_csv(outdir / "vad_parameter_sweep_raw.csv", index=False)
    plot_robustness_and_vad(validation, robustness, vad, baselines, outdir)

    features = run_feature_trials(
        args.feature_trials, args.nper, SELECTED_LAMBDA, SELECTED_CINTRA,
        args.dynamical_noise, args.jobs)
    features.to_csv(outdir / "features_time_metrics_raw.csv", index=False)
    plot_entropy_complexity(features, outdir)
    plot_time_scale_metrics(features, outdir)

    summary, _ = run_ablation(
        args.ablation_trials, args.nper, args.ablation_T, args.ablation_warm,
        SELECTED_LAMBDA, SELECTED_CINTRA, args.dynamical_noise, args.jobs, outdir)
    (outdir / "SUMMARY.json").write_text(json.dumps({
        "completed": True,
        "analysis": "non_phenomenology_reanalysis_bundle",
        "scenario_set": CURRENT_SCENARIO_SET,
        "phenomenology_recomputed": False,
    }, indent=2))
    return summary


def run_both_scenario_sets(args: argparse.Namespace, outdir: Path) -> None:
    """Run the optimized bundle for original and new-rater sets, then compare ablations."""
    summaries = {}
    try:
        for scenario_set, folder_name in (("original", "original"),
                                          ("new-rater", "new_raters")):
            activate_scenario_set(scenario_set)
            target = outdir / folder_name
            print(f"\n=== Reanalysis bundle: {scenario_set} ===", flush=True)
            summaries[scenario_set] = run_one_reanalysis_bundle(args, target)
        comparison = outdir / "original_vs_new_raters"
        comparison.mkdir(parents=True, exist_ok=False)
        plot_external_minus_original(
            summaries["new-rater"], summaries["original"], comparison)
        (comparison / "COMPARISON_NOTE.json").write_text(json.dumps({
            "comparison": "new-rater minus original",
            "type": "descriptive ablation-domain comparison",
            "source": "A0ABC domain summaries generated in this same paired bundle",
        }, indent=2))
    finally:
        activate_scenario_set(args.scenario_set)



# =============================================================================
# 8. ORGANIZED, CACHE-AWARE PUBLICATION WORKFLOW
# =============================================================================
SUITE_TESTS = (
    "criticality", "icc", "coupling", "examples", "process",
    "robustness-vad", "time-metrics", "phenomenology", "ablation",
    "comparisons",
)
TEST_ALIASES = {
    "lambda-cgg": "criticality", "lambda_cgg": "criticality",
    "metastability": "process", "process-signatures": "process",
    "robust-vad": "robustness-vad", "robustness": "robustness-vad",
    "vad": "robustness-vad", "entropy": "time-metrics",
    "complexity": "time-metrics", "dwell": "time-metrics",
    "phenom": "phenomenology", "compare": "comparisons",
}


def _safe_name(value: str) -> str:
    return value.replace("new-rater", "new_raters").replace("-", "_").replace(" ", "_")


def _suite_root(output_root: Path, run_name: str | None) -> Path:
    label = run_name.strip().replace(" ", "_") if run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    root = output_root.expanduser().resolve() / "Results" / f"TPM_publication_{label}"
    root.mkdir(parents=True, exist_ok=False)
    for folder in ("00_metadata", "01_model_selection", "02_original",
                   "03_new_raters", "04_comparisons", "05_cache"):
        (root / folder).mkdir()
    return root


def _scenario_root(root: Path, scenario_set: str) -> Path:
    return root / ("02_original" if scenario_set == "original" else "03_new_raters")


def _stage_folder(root: Path, scenario_set: str, test: str) -> Path:
    folder = _scenario_root(root, scenario_set) / _safe_name(test)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _organize_stage(folder: Path) -> None:
    """Sort a finished stage into GitHub-friendly raw/figure/metadata folders."""
    destinations = {
        ".csv": "raw_data", ".pdf": "figures", ".png": "figures", ".tif": "figures",
        ".json": "metadata", ".txt": "metadata",
    }
    for child in list(folder.iterdir()):
        if child.is_dir():
            continue
        name = destinations.get(child.suffix.lower(), "other")
        target = folder / name
        target.mkdir(exist_ok=True)
        shutil.move(str(child), str(target / child.name))


def _config_fingerprint(payload: Mapping[str, object]) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _cache_paths(root: Path, scenario_set: str, family: str, payload: Mapping[str, object]) -> Tuple[Path, Path]:
    cache = root / "05_cache" / _safe_name(scenario_set)
    cache.mkdir(parents=True, exist_ok=True)
    stem = f"{family}_{_config_fingerprint(payload)}"
    return cache / f"{stem}.csv", cache / f"{stem}.json"


def _load_or_compute_dataframe(csv_path: Path, meta_path: Path, payload: Mapping[str, object],
                               compute, label: str, reuse: bool) -> pd.DataFrame:
    if reuse and csv_path.exists() and meta_path.exists():
        print(f"CACHE HIT -> {label}: {csv_path.name}", flush=True)
        return pd.read_csv(csv_path)
    print(f"CACHE MISS -> {label}; computing", flush=True)
    frame = compute()
    frame.to_csv(csv_path, index=False)
    meta_path.write_text(json.dumps(dict(payload), indent=2, default=str))
    return frame


def _copy_cached_table(frame: pd.DataFrame, folder: Path, filename: str) -> None:
    frame.to_csv(folder / filename, index=False)


def _write_stage_metadata(folder: Path, test: str, scenario_set: str,
                          args: argparse.Namespace, extra: Mapping[str, object] | None = None) -> None:
    payload = {
        "test": test, "scenario_set": scenario_set,
        "integration_dt_seconds": INTEGRATION_DT,
        "analysis_save_dt_seconds": ANALYSIS_SAVE_DT,
        "selected_lambda": SELECTED_LAMBDA,
        "selected_C_GG": SELECTED_CGG,
        "N_G": args.nper, "jobs": args.jobs,
    }
    if extra:
        payload.update(extra)
    (folder / "RUN_METADATA.json").write_text(json.dumps(payload, indent=2, default=str))


def _normalize_tests(values: Sequence[str]) -> List[str]:
    requested = []
    for value in values:
        value = value.strip().lower()
        value = TEST_ALIASES.get(value, value)
        if value == "all":
            return list(SUITE_TESTS)
        if value not in SUITE_TESTS:
            raise ValueError(f"Unknown suite test {value!r}. Choose from: {', '.join(SUITE_TESTS)}")
        if value not in requested:
            requested.append(value)
    return requested


def _plot_difference_panels(diff: pd.DataFrame, metrics: Sequence[Tuple[str, str, str]],
                            outdir: Path, stem: str, title: str) -> None:
    order = (LABELS[2], LABELS[1], LABELS[0], LABELS[3], LABELS[4])
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.9))
        for ax, (metric, panel_title, ylabel) in zip(axes.flat, metrics):
            z = diff.set_index("domain").reindex(order)
            ax.bar(range(5), z[metric], color=[COLORS[d] for d in order],
                   edgecolor="#333", alpha=.75)
            ax.axhline(0, color="#666", ls="--", lw=.8)
            ax.set_xticks(range(5), [SHORT[d] for d in order], rotation=25, ha="right")
            ax.set_title(panel_title, pad=7); ax.set_ylabel(ylabel)
            ax.spines[["top", "right"]].set_visible(False)
        add_panel_labels(axes, "ABCD", x=-.11, y=1.035, fontsize=10)
        fig.suptitle(title, fontsize=12, fontweight="bold", y=.985)
        fig.subplots_adjust(left=.10, right=.985, bottom=.12, top=.90,
                            wspace=.27, hspace=.46)
        save_figure(fig, outdir, stem)


def _compare_process(original: pd.DataFrame, new: pd.DataFrame, outdir: Path, n_per: int) -> None:
    metrics = ["mean_network_synchrony", "mean_network_metastability", "dwell_balance", "switch_rate"]
    def summarize(frame):
        return (frame[frame.N_G == n_per].groupby("domain", as_index=False)[metrics].mean())
    a, b = summarize(original), summarize(new)
    merged = b.merge(a, on="domain", suffixes=("_new", "_original"))
    for metric in metrics:
        merged[f"{metric}_difference"] = merged[f"{metric}_new"] - merged[f"{metric}_original"]
    merged.to_csv(outdir / "new_raters_minus_original_process_metrics.csv", index=False)
    display = merged[["domain"] + [f"{m}_difference" for m in metrics]].rename(
        columns={f"{m}_difference": m for m in metrics})
    specs = (("mean_network_synchrony", "Mean synchrony", "New - original"),
             ("mean_network_metastability", "Mean metastability", "New - original"),
             ("dwell_balance", "DMN-FPN dwell balance", "New - original"),
             ("switch_rate", "Switch rate", "New - original (Hz)"))
    _plot_difference_panels(display, specs, outdir, "process_metrics_new_minus_original",
                            "Process metrics: new raters minus original")


def _compare_time_metrics(original: pd.DataFrame, new: pd.DataFrame, outdir: Path) -> None:
    metrics = ["H", "C", "switch_rate", "mean_dwell"]
    def summarize(frame):
        return frame.groupby("domain", as_index=False)[metrics].mean()
    a, b = summarize(original), summarize(new)
    merged = b.merge(a, on="domain", suffixes=("_new", "_original"))
    for metric in metrics:
        merged[f"{metric}_difference"] = merged[f"{metric}_new"] - merged[f"{metric}_original"]
    merged.to_csv(outdir / "new_raters_minus_original_time_metrics.csv", index=False)
    display = merged[["domain"] + [f"{m}_difference" for m in metrics]].rename(
        columns={f"{m}_difference": m for m in metrics})
    specs = (("H", "Permutation entropy", "New - original"),
             ("C", "Statistical complexity", "New - original"),
             ("switch_rate", "Switch rate", "New - original (Hz)"),
             ("mean_dwell", "Mean dwell", "New - original (s)"))
    _plot_difference_panels(display, specs, outdir, "time_metrics_new_minus_original",
                            "Entropy, complexity, and cycling: new raters minus original")


def _compare_robustness(original_validation: pd.DataFrame, new_validation: pd.DataFrame,
                        original_robust: pd.DataFrame, new_robust: pd.DataFrame,
                        original_vad: pd.DataFrame, new_vad: pd.DataFrame, outdir: Path) -> None:
    def val_summary(frame):
        return frame.groupby(["N_G", "trial"])["correct"].mean().groupby("N_G").mean()
    def robust_summary(frame):
        return frame.groupby("N_G")["accuracy"].mean()
    def vad_summary(frame):
        return frame.groupby("N_G")["correct"].mean()
    rows=[]
    for analysis, oa, na in (("unperturbed", val_summary(original_validation), val_summary(new_validation)),
                              ("robustness", robust_summary(original_robust), robust_summary(new_robust)),
                              ("vad_expected_range", vad_summary(original_vad), vad_summary(new_vad))):
        for n in sorted(set(oa.index).intersection(na.index)):
            rows.append({"analysis": analysis, "N_G": int(n), "original": float(oa.loc[n]),
                         "new_raters": float(na.loc[n]), "difference": float(na.loc[n]-oa.loc[n])})
    table=pd.DataFrame(rows)
    table.to_csv(outdir / "new_raters_minus_original_accuracy_comparison.csv", index=False)
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        styles={"unperturbed":"o-", "robustness":"s-", "vad_expected_range":"^-"}
        for analysis, z in table.groupby("analysis"):
            ax.plot(z.N_G, z.difference, styles[analysis], label=analysis.replace("_", " "))
        ax.axhline(0, color="#666", ls="--", lw=.8)
        ax.set_xlabel(r"$N_G$"); ax.set_ylabel("Accuracy difference (new - original)")
        ax.set_title("Accuracy comparisons: new raters minus original", pad=9)
        ax.legend(frameon=False, ncol=3, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        save_figure(fig, outdir, "accuracy_new_minus_original")


def _compare_icc(original: pd.DataFrame, new: pd.DataFrame, outdir: Path) -> None:
    merged = new.merge(original, on="dimension", suffixes=("_new", "_original"))
    for metric in ("ICC_2_1_absolute_single", "ICC_2_k_absolute_average"):
        merged[f"{metric}_difference"] = merged[f"{metric}_new"] - merged[f"{metric}_original"]
    merged.to_csv(outdir / "new_raters_minus_original_ICC.csv", index=False)


def run_publication_suite(args: argparse.Namespace) -> Path:
    global SELECTED_LAMBDA, SELECTED_CGG, SELECTED_CINTRA
    tests = _normalize_tests(args.tests)
    scenario_sets = ["original", "new-rater"] if "both" in args.scenario_sets else list(args.scenario_sets)
    root = _suite_root(args.output_root, args.run_name)
    original_active = args.scenario_set
    manifest = {
        "created": datetime.now().isoformat(), "tests": tests,
        "scenario_sets": scenario_sets, "code_file": Path(__file__).name,
        "integration_dt_seconds": INTEGRATION_DT,
        "analysis_save_dt_seconds": ANALYSIS_SAVE_DT,
        "initial_lambda": SELECTED_LAMBDA, "initial_C_GG": SELECTED_CGG,
        "classifier_version": "activation_rank_v2_rules_A2_B_C",
        "classifier_thresholds": POST_THRESHOLDS,
        "cache_reuse": bool(args.reuse_cache),
    }
    (root / "00_metadata" / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    (root / "00_metadata" / "README_RESULTS.md").write_text(
        "# TPM publication results\n\n"
        "Outputs are separated by scenario set and test. Each test contains `raw_data`, "
        "`figures`, and `metadata` subfolders when applicable. Cached heavy simulation "
        "tables are in `05_cache`. New-rater figures include `(new raters)` in titles.\n")
    shutil.copy2(Path(__file__).resolve(), root / "00_metadata" / Path(__file__).name)

    results: Dict[str, Dict[str, object]] = {s: {} for s in scenario_sets}
    original_selected_constants = (SELECTED_LAMBDA, SELECTED_CGG, SELECTED_CINTRA)
    active_lambda, active_cintra = SELECTED_LAMBDA, SELECTED_CINTRA
    try:
        # Primary model selection is performed once on the original scenarios.
        # The resulting frozen pair is then used unchanged for both scenario sets.
        if "criticality" in tests:
            if "original" not in scenario_sets:
                raise ValueError(
                    "Primary criticality selection requires --scenario-sets original or both. "
                    "The new-rater set is reserved for external generalization."
                )
            activate_scenario_set("original")
            folder = root / "01_model_selection" / "original" / "lambda_CGG_selection"
            folder.mkdir(parents=True, exist_ok=True)
            _write_stage_metadata(
                folder, "criticality", "original", args,
                {"critical_trials": args.critical_trials,
                 "selection_role": "primary model selection",
                 "application": "frozen pair used for original and new-rater analyses"}
            )
            winner = criticality_search(
                args.nper, args.critical_trials, args.jobs, folder,
                args.coarse_step, args.fine_radius, args.fine_step,
                args.dynamical_noise,
                T=args.critical_T, warm=args.critical_warm,
                fine_trials=args.critical_fine_trials,
                confirmation_trials=args.critical_confirmation_trials,
                confirmation_candidates=args.critical_confirmation_candidates,
                accuracy_floor=args.critical_accuracy_floor,
                domain_floor=args.critical_domain_floor,
                macro_accuracy_floor=args.critical_macro_accuracy_floor,
                sync_low=args.critical_sync_low,
                sync_high=args.critical_sync_high,
                degenerate_fraction_max=args.critical_degenerate_max,
                neighbor_fraction_min=args.critical_neighbor_fraction,
            )
            active_lambda = float(winner["lambda"])
            active_cintra = float(winner["cintra"])
            results.setdefault("original", {})["criticality"] = winner
            _organize_stage(folder)
            manifest["production_lambda"] = active_lambda
            manifest["production_C_GG"] = active_cintra
            manifest["selection_scenario_set"] = "original"
            (root / "00_metadata" / "RUN_MANIFEST.json").write_text(
                json.dumps(manifest, indent=2)
            )
            (root / "00_metadata" / "FROZEN_OPERATING_POINT.json").write_text(
                json.dumps({"lambda": active_lambda, "C_GG": active_cintra,
                            "source": "criticality_selected_v2.json",
                            "applied_to": scenario_sets}, indent=2)
            )

        for set_i, scenario_set in enumerate(scenario_sets, 1):
            activate_scenario_set(scenario_set)
            print(f"\n{'='*72}\nSCENARIO SET {set_i}/{len(scenario_sets)}: {scenario_set}\n{'='*72}", flush=True)
            pd.DataFrame(SCENARIOS, columns=["scenario", "V", "A", "D", "domain"]).to_csv(
                _scenario_root(root, scenario_set) / "scenario_set_used.csv", index=False)

            if "icc" in tests:
                csv_path = args.icc_original_csv if scenario_set == "original" else args.icc_new_csv
                if csv_path is None:
                    raise ValueError(f"ICC selected but no CSV supplied for {scenario_set}. Use "
                                     f"--icc-{'original' if scenario_set=='original' else 'new'}-csv.")
                folder = _stage_folder(root, scenario_set, "02_ICC")
                _write_stage_metadata(folder, "icc", scenario_set, args, {"ratings_csv": str(csv_path)})
                icc = run_icc_analysis(csv_path, folder)
                results[scenario_set]["icc"] = icc
                _organize_stage(folder)

            if "coupling" in tests:
                folder = _stage_folder(root, scenario_set, "03_coupling")
                _write_stage_metadata(folder, "coupling", scenario_set, args)
                plot_coupling_matrix(folder, cintra=active_cintra)
                _organize_stage(folder)

            if "examples" in tests:
                folder = _stage_folder(root, scenario_set, "04_representative_examples")
                _write_stage_metadata(folder, "examples", scenario_set, args,
                                      {"scenario_trials": args.scenario_trials})
                run_representative_scenarios(args.scenario_trials, args.nper,
                                             active_lambda, active_cintra, folder)
                _organize_stage(folder)

            needs_validation = any(t in tests for t in ("process", "robustness-vad"))
            validation = None
            if needs_validation:
                payload = {"family":"validation", "scenario_set":scenario_set,
                           "trials":args.validation_trials, "n_values":list(args.n_values),
                           "lambda":active_lambda, "C_GG":active_cintra,
                           "noise":args.dynamical_noise, "dt":INTEGRATION_DT,
                           "save_dt":ANALYSIS_SAVE_DT}
                cp, mp = _cache_paths(root, scenario_set, "validation", payload)
                validation = _load_or_compute_dataframe(
                    cp, mp, payload,
                    lambda: run_validation(args.validation_trials, tuple(args.n_values),
                                           active_lambda, active_cintra,
                                           args.dynamical_noise, args.jobs),
                    f"validation/{scenario_set}", args.reuse_cache)
                results[scenario_set]["validation"] = validation

            if "process" in tests:
                folder = _stage_folder(root, scenario_set, "05_process_signatures")
                _write_stage_metadata(folder, "process", scenario_set, args,
                                      {"validation_trials":args.validation_trials,
                                       "n_values":list(args.n_values)})
                _copy_cached_table(validation, folder, "validation_and_process_metrics_raw.csv")
                plot_process_signatures(validation, folder, n_per=args.nper)
                _organize_stage(folder)

            if "robustness-vad" in tests:
                folder = _stage_folder(root, scenario_set, "06_robustness_VAD")
                _write_stage_metadata(folder, "robustness-vad", scenario_set, args,
                                      {"robust_trials":args.robust_trials,
                                       "vad_trials":args.vad_trials, "vad_step":args.vad_step,
                                       "n_values":list(args.n_values)})
                baselines = compute_vad_baselines()
                robust_payload = {"family":"robustness", "scenario_set":scenario_set,
                                  "trials":args.robust_trials, "n_values":list(args.n_values),
                                  "lambda":active_lambda, "C_GG":active_cintra,
                                  "noise":args.dynamical_noise}
                cp, mp = _cache_paths(root, scenario_set, "robustness", robust_payload)
                robust = _load_or_compute_dataframe(
                    cp, mp, robust_payload,
                    lambda: run_robustness(args.robust_trials, tuple(args.n_values),
                                           active_lambda, active_cintra,
                                           args.dynamical_noise, args.jobs),
                    f"robustness/{scenario_set}", args.reuse_cache)
                vad_payload = {"family":"vad_grid", "scenario_set":scenario_set,
                               "step":args.vad_step, "trials":args.vad_trials,
                               "n_values":list(args.n_values), "lambda":active_lambda,
                               "C_GG":active_cintra}
                cp, mp = _cache_paths(root, scenario_set, "vad_grid", vad_payload)
                vad = _load_or_compute_dataframe(
                    cp, mp, vad_payload,
                    lambda: run_vad_grid_across_sizes(args.vad_step, args.vad_trials,
                                                      tuple(args.n_values), active_lambda,
                                                      active_cintra, args.jobs),
                    f"VAD grid/{scenario_set}", args.reuse_cache)
                _copy_cached_table(validation, folder, "validation_and_process_metrics_raw.csv")
                robust.to_csv(folder / "robustness_raw.csv", index=False)
                vad.to_csv(folder / "vad_parameter_sweep_raw.csv", index=False)
                baselines.to_csv(folder / "vad_only_baselines.csv", index=False)
                plot_robustness_and_vad(validation, robust, vad, baselines, folder)
                results[scenario_set].update({"robustness":robust, "vad":vad})
                _organize_stage(folder)

            needs_features = any(t in tests for t in ("time-metrics", "phenomenology"))
            features = None
            if needs_features:
                payload = {"family":"features", "scenario_set":scenario_set,
                           "trials":args.feature_trials, "N_G":args.nper,
                           "lambda":active_lambda, "C_GG":active_cintra,
                           "noise":args.dynamical_noise, "dt":INTEGRATION_DT,
                           "save_dt":ANALYSIS_SAVE_DT}
                cp, mp = _cache_paths(root, scenario_set, "features", payload)
                features = _load_or_compute_dataframe(
                    cp, mp, payload,
                    lambda: run_feature_trials(args.feature_trials, args.nper,
                                               active_lambda, active_cintra,
                                               args.dynamical_noise, args.jobs),
                    f"features/{scenario_set}", args.reuse_cache)
                results[scenario_set]["features"] = features

            if "time-metrics" in tests:
                folder = _stage_folder(root, scenario_set, "07_entropy_complexity_dwell")
                _write_stage_metadata(folder, "time-metrics", scenario_set, args,
                                      {"feature_trials":args.feature_trials,
                                       "ordinal_delay_seconds":ORDINAL_DELAY_SAMPLES*ANALYSIS_SAVE_DT,
                                       "ordinal_window_span_seconds":(ORDINAL_ORDER-1)*ORDINAL_DELAY_SAMPLES*ANALYSIS_SAVE_DT})
                _copy_cached_table(features, folder, "features_time_metrics_raw.csv")
                plot_entropy_complexity(features, folder)
                plot_time_scale_metrics(features, folder)
                _organize_stage(folder)

            if "phenomenology" in tests:
                folder = _stage_folder(root, scenario_set, "08_phenomenology")
                _write_stage_metadata(folder, "phenomenology", scenario_set, args,
                                      {"feature_trials":args.feature_trials,
                                       "weight_perturbations":args.phenom_perturbations,
                                       "perturbation_fraction":args.phenom_perturbation_fraction})
                scored, heat, audit = add_phenomenological_indices(features)
                scored.to_csv(folder / "phenomenological_indices_unperturbed.csv", index=False)
                heat.to_csv(folder / "phenomenological_profile_unperturbed.csv")
                (folder / "phenomenological_unperturbed_audit.json").write_text(json.dumps(audit, indent=2))
                plot_phenomenology(heat, folder, stem="phenomenological_profile_unperturbed",
                                   title="Phenomenological profiles")
                if args.phenom_perturbations > 0:
                    run_phenomenological_weight_perturbation(
                        features, folder, args.phenom_perturbations,
                        args.phenom_perturbation_fraction, args.phenom_perturbation_seed)
                _organize_stage(folder)

            if "ablation" in tests:
                folder = _stage_folder(root, scenario_set, "09_ablation")
                _write_stage_metadata(folder, "ablation", scenario_set, args,
                                      {"ablation_trials":args.ablation_trials,
                                       "T":args.ablation_T, "warm":args.ablation_warm})
                summary, contrasts = run_ablation(
                    args.ablation_trials, args.nper, args.ablation_T, args.ablation_warm,
                    active_lambda, active_cintra, args.dynamical_noise, args.jobs, folder)
                results[scenario_set].update({"ablation_summary":summary, "ablation_contrasts":contrasts})
                _organize_stage(folder)

        if "comparisons" in tests and set(scenario_sets) == {"original", "new-rater"}:
            comp_root = root / "04_comparisons"
            if "icc" in tests:
                folder=comp_root/"01_ICC"; folder.mkdir(exist_ok=True)
                _compare_icc(results["original"]["icc"], results["new-rater"]["icc"], folder)
                _organize_stage(folder)
            if "process" in tests:
                folder=comp_root/"02_process_signatures"; folder.mkdir(exist_ok=True)
                _compare_process(results["original"]["validation"], results["new-rater"]["validation"], folder, args.nper)
                _organize_stage(folder)
            if "robustness-vad" in tests:
                folder=comp_root/"03_robustness_VAD"; folder.mkdir(exist_ok=True)
                _compare_robustness(results["original"]["validation"], results["new-rater"]["validation"],
                                    results["original"]["robustness"], results["new-rater"]["robustness"],
                                    results["original"]["vad"], results["new-rater"]["vad"], folder)
                _organize_stage(folder)
            if "time-metrics" in tests:
                folder=comp_root/"04_entropy_complexity_dwell"; folder.mkdir(exist_ok=True)
                _compare_time_metrics(results["original"]["features"], results["new-rater"]["features"], folder)
                _organize_stage(folder)
            if "ablation" in tests:
                folder=comp_root/"05_ablation"; folder.mkdir(exist_ok=True)
                plot_external_minus_original(results["new-rater"]["ablation_summary"],
                                             results["original"]["ablation_summary"], folder)
                _organize_stage(folder)
        elif "comparisons" in tests:
            print("Comparisons selected but both scenario sets were not selected; comparisons skipped.", flush=True)

        (root / "00_metadata" / "COMPLETED.json").write_text(json.dumps({
            "completed": True, "tests": tests, "scenario_sets": scenario_sets,
            "finished": datetime.now().isoformat(),
        }, indent=2))
        return root
    finally:
        activate_scenario_set(original_active)
        SELECTED_LAMBDA, SELECTED_CGG, SELECTED_CINTRA = original_selected_constants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone TPM master model, analysis, ablation, and figure suite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("quick", "full", "suite", "coupling", "ablation", "features", "time-metrics", "icc", "phenom-unperturbed", "phenom-perturbed", "robust-vad", "rerun-both", "compare-ablation"), default="quick")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--scenario-set", choices=("original", "new-rater"), default="original",
                        help="Use the original paper scenarios or the new external-rater scenarios.")
    parser.add_argument("--jobs", type=int, default=1, help="Worker processes; use 1 in Spyder, or set to a physical-core count in a terminal.")
    parser.add_argument("--nper", type=int, default=20, help="Oscillators per network.")
    parser.add_argument("--n-values", type=int, nargs="+", default=list(range(5, 51, 5)))
    parser.add_argument("--dynamical-noise", action="store_true")
    parser.add_argument("--run-criticality", action="store_true", help="Re-run the expensive search instead of using 2.3/2.1.")
    parser.add_argument("--coarse-step", type=float, default=.5)
    parser.add_argument("--fine-radius", type=float, default=.5)
    parser.add_argument("--fine-step", type=float, default=.1)
    parser.add_argument("--critical-trials", type=int, default=15,
                        help="Trials per scenario for the coarse criticality grid.")
    parser.add_argument("--critical-fine-trials", type=int, default=30)
    parser.add_argument("--critical-confirmation-trials", type=int, default=100)
    parser.add_argument("--critical-confirmation-candidates", type=int, default=8)
    parser.add_argument("--critical-T", type=float, default=130.0)
    parser.add_argument("--critical-warm", type=float, default=35.0)
    parser.add_argument("--critical-accuracy-floor", type=float, default=.90)
    parser.add_argument("--critical-domain-floor", type=float, default=.75)
    parser.add_argument("--critical-macro-accuracy-floor", type=float, default=.90)
    parser.add_argument("--critical-sync-low", type=float, default=.30)
    parser.add_argument("--critical-sync-high", type=float, default=.70)
    parser.add_argument("--critical-degenerate-max", type=float, default=.25)
    parser.add_argument("--critical-neighbor-fraction", type=float, default=.60)
    parser.add_argument("--validation-trials", type=int, default=1000)
    parser.add_argument("--robust-trials", type=int, default=1000)
    parser.add_argument("--vad-trials", type=int, default=100)
    parser.add_argument("--vad-step", type=float, default=.1)
    parser.add_argument("--feature-trials", type=int, default=1000)
    parser.add_argument("--features-csv", type=Path, default=None, help="Existing features_N20_raw.csv for phenomenology-only modes.")
    parser.add_argument("--icc-csv", type=Path, default=None,
                        help="Long-format raw ratings CSV with scenario,rater,V,A,D for ICC mode.")
    parser.add_argument("--phenom-perturbations", type=int, default=0,
                        help="Number of +/- phenomenological-weight perturbations; 0 skips the test.")
    parser.add_argument("--phenom-perturbation-fraction", type=float, default=.25)
    parser.add_argument("--phenom-perturbation-seed", type=int, default=1)
    parser.add_argument("--scenario-trials", type=int, default=25)
    parser.add_argument("--ablation-trials", type=int, default=1000)
    parser.add_argument("--ablation-T", type=float, default=150.0)
    parser.add_argument("--ablation-warm", type=float, default=40.0)
    parser.add_argument("--new-summary", type=Path, default=None,
                        help="External A0ABC domain/scenario summary for compare-ablation mode.")
    parser.add_argument("--original-summary", type=Path, default=None,
                        help="Original A0ABC domain/scenario summary for compare-ablation mode.")
    parser.add_argument("--tests", nargs="+", default=["all"],
                        help="Suite tests: all, criticality, icc, coupling, examples, process, robustness-vad, time-metrics, phenomenology, ablation, comparisons.")
    parser.add_argument("--scenario-sets", nargs="+", choices=("original", "new-rater", "both"), default=["both"],
                        help="Scenario sets for suite mode.")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Stable name for the organized publication result folder.")
    parser.add_argument("--reuse-cache", action="store_true",
                        help="Reuse matching cached heavy simulation tables within the suite folder.")
    parser.add_argument("--icc-original-csv", type=Path, default=None)
    parser.add_argument("--icc-new-csv", type=Path, default=None)
    return parser.parse_args()


def apply_quick_defaults(args: argparse.Namespace) -> None:
    """Make ``--mode quick`` finish rapidly while exercising every pipeline."""
    args.jobs = 1
    args.n_values = [20]
    args.validation_trials = min(args.validation_trials, 1)
    args.robust_trials = min(args.robust_trials, 1)
    args.vad_trials = min(args.vad_trials, 1)
    args.vad_step = max(args.vad_step, .5)
    args.feature_trials = min(args.feature_trials, 1)
    args.phenom_perturbations = min(args.phenom_perturbations, 2)
    args.scenario_trials = min(args.scenario_trials, 1)
    args.ablation_trials = min(args.ablation_trials, 1)
    args.ablation_T = min(args.ablation_T, 50.0)
    args.ablation_warm = min(args.ablation_warm, 15.0)
    args.run_criticality = False


def main() -> None:
    args = parse_args()
    if args.mode == "quick":
        apply_quick_defaults(args)
    activate_scenario_set(args.scenario_set)
    if args.mode == "suite":
        root = run_publication_suite(args)
        print(f"DONE -> {root}")
        return
    outdir = make_output_directory(args.output_root, args.mode, args.scenario_set)
    config = vars(args).copy()
    config["output_root"] = str(config["output_root"])
    for path_key in ("features_csv", "icc_csv", "new_summary", "original_summary", "icc_original_csv", "icc_new_csv"):
        if config.get(path_key) is not None:
            config[path_key] = str(config[path_key])
    config.update({
        "scenario_set": CURRENT_SCENARIO_SET,
        "figure_suffix": FIGURE_SUFFIX,
        "selected_lambda": SELECTED_LAMBDA, "selected_cintra": SELECTED_CINTRA,
        "base_frequencies_hz": BASE_FREQ_HZ.tolist(),
        "network_coupling": NETWORK_COUPLING.tolist(),
        "vad_coefficients": VAD_COEFFICIENTS,
        "cycling_parameters": asdict(CYCLING),
        "integration_dt_seconds": INTEGRATION_DT,
        "analysis_save_dt_seconds": ANALYSIS_SAVE_DT,
        "ordinal_order": ORDINAL_ORDER,
        "ordinal_delay_samples": ORDINAL_DELAY_SAMPLES,
        "ordinal_delay_seconds": ORDINAL_DELAY_SAMPLES * ANALYSIS_SAVE_DT,
        "ordinal_window_span_seconds": (ORDINAL_ORDER - 1) * ORDINAL_DELAY_SAMPLES * ANALYSIS_SAVE_DT,
        "phenomenological_index_weights": INDEX_WEIGHTS,
        "classifier_version": "activation_rank_v2_rules_A2_B_C",
        "classifier_thresholds": POST_THRESHOLDS,
    })
    (outdir / "CONFIG.json").write_text(json.dumps(config, indent=2))
    pd.DataFrame(SCENARIOS, columns=["scenario", "V", "A", "D", "domain"]).to_csv(
        outdir / "scenario_set_used.csv", index=False)
    print(f"Scenario set -> {CURRENT_SCENARIO_SET}{FIGURE_SUFFIX}")
    print(f"Results -> {outdir}")

    if args.mode == "rerun-both":
        run_both_scenario_sets(args, outdir)
    elif args.mode == "icc":
        if args.icc_csv is None:
            raise ValueError("icc mode requires --icc-csv with raw scenario-by-rater VAD ratings")
        results = run_icc_analysis(args.icc_csv, outdir)
        print(results.to_string(index=False))
    elif args.mode == "time-metrics":
        run_time_metrics_only(args, outdir)
    elif args.mode == "compare-ablation":
        if args.new_summary is None or args.original_summary is None:
            raise ValueError("compare-ablation requires --new-summary and --original-summary")
        new_source = pd.read_csv(args.new_summary.expanduser().resolve())
        original_source = pd.read_csv(args.original_summary.expanduser().resolve())
        plot_external_minus_original(new_source, original_source, outdir)
    elif args.mode == "robust-vad":
        run_robustness_vad_only(args, outdir)
    elif args.mode == "coupling":
        plot_coupling_matrix(outdir)
    elif args.mode == "ablation":
        plot_coupling_matrix(outdir)
        run_ablation(args.ablation_trials, args.nper, args.ablation_T,
                     args.ablation_warm, SELECTED_LAMBDA, SELECTED_CINTRA,
                     args.dynamical_noise, args.jobs, outdir)
    elif args.mode in ("phenom-unperturbed", "phenom-perturbed"):
        if args.features_csv is not None:
            features = pd.read_csv(args.features_csv.expanduser().resolve())
        else:
            features = run_feature_trials(args.feature_trials, args.nper,
                                          SELECTED_LAMBDA, SELECTED_CGG,
                                          args.dynamical_noise, args.jobs)
        features.to_csv(outdir / "features_N20_raw.csv", index=False)
        scored, heat, audit = add_phenomenological_indices(features)
        scored.to_csv(outdir / "phenomenological_indices_unperturbed.csv", index=False)
        heat.to_csv(outdir / "phenomenological_profile_unperturbed.csv")
        (outdir / "phenomenological_unperturbed_audit.json").write_text(json.dumps(audit, indent=2))
        plot_phenomenology(heat, outdir, stem="phenomenological_profile_unperturbed",
                           title="Phenomenological profiles")
        if args.mode == "phenom-perturbed":
            if args.phenom_perturbations <= 0:
                raise ValueError("Use --phenom-perturbations with a positive value.")
            result = run_phenomenological_weight_perturbation(
                features, outdir, args.phenom_perturbations,
                args.phenom_perturbation_fraction, args.phenom_perturbation_seed)
            print(json.dumps(result, indent=2))
    elif args.mode == "features":
        plot_coupling_matrix(outdir)
        features = run_feature_trials(args.feature_trials, args.nper,
                                      SELECTED_LAMBDA, SELECTED_CINTRA,
                                      args.dynamical_noise, args.jobs)
        features.to_csv(outdir / "features_N20_raw.csv", index=False)
        scored, heat, audit = add_phenomenological_indices(features)
        scored.to_csv(outdir / "phenomenological_indices_raw.csv", index=False)
        heat.to_csv(outdir / "phenomenological_profile_domain_means.csv")
        (outdir / "phenomenological_diagonal_audit.json").write_text(json.dumps(audit, indent=2))
        plot_phenomenology(heat, outdir)
        plot_entropy_complexity(features, outdir)
        if args.phenom_perturbations > 0:
            run_phenomenological_weight_perturbation(
                features, outdir, args.phenom_perturbations,
                args.phenom_perturbation_fraction, args.phenom_perturbation_seed)
    else:
        run_full_workflow(args, outdir)
    print(f"DONE -> {outdir}")


if __name__ == "__main__":
    # Required for safe process spawning on Windows and packaged executables.
    freeze_support()
    plt.ioff()
    main()
    plt.close("all")
