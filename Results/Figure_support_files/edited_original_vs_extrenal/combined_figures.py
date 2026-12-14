# -*- coding: utf-8 -*-
"""TPM master replotter: combined original and new-rater publication figures.

Place this ONE file beside the Results folder, open in Spyder, and press F5.
No other helper Python files are required. No simulations are rerun.

Outputs combined Figures 3-7 from saved CSVs:
  Figure 3: 2x2 process signatures, paired original/new-rater bars.
  Figure 4: 2x2 A0/A/B/C ablation, paired original/new-rater bars.
  Figure 5: 2x2 entropy-complexity, original top, new raters bottom.
  Figure 6: 1x2 perturbed phenomenological profiles.
  Figure 7: 1x2 robustness/VAD; organized panel A, duplicate-free panel B.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ============================== SETTINGS =====================================
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "Results"
RUN_FOLDER_NAME = None  # Set to exact TPM_publication_* folder if >1 run exists.
SHOW_FIGURES = True
DPI = 600
FONT = "Arial"
STYLE = {
    "font.family": FONT, "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 9.0, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
}
LABELS = (
    "Devotional-Relational", "Doctrinal-Reflective", "Mystical-Unitive",
    "Visionary-Dream/Presence", "Charismatic-Prophetic",
)
ORDER = (LABELS[2], LABELS[1], LABELS[0], LABELS[3], LABELS[4])
SHORT = {LABELS[0]:"Devotional", LABELS[1]:"Doctrinal", LABELS[2]:"Mystical",
         LABELS[3]:"Visionary", LABELS[4]:"Charismatic"}
COLORS = {LABELS[0]:"#55A868", LABELS[1]:"#8172B2", LABELS[2]:"#4C72B0",
          LABELS[3]:"#CCB974", LABELS[4]:"#C44E52"}
VERSIONS = ("A0", "A", "B", "C")
VERSION_COLORS = {"A0":"#8C8C8C", "A":"#4C72B0", "B":"#55A868", "C":"#C44E52"}
INDEX_ORDER = ("I_Dev", "I_Doc", "I_Mys", "I_Vis", "I_Char")
INDEX_LABELS = (r"$I_{\mathrm{Dev}}$", r"$I_{\mathrm{Doc}}$", r"$I_{\mathrm{Mys}}$",
                r"$I_{\mathrm{Vis}}$", r"$I_{\mathrm{Char}}$")

# ============================== HELPERS ======================================
def locate_run():
    if not RESULTS_DIR.exists():
        raise FileNotFoundError(f"Results folder not found:\n{RESULTS_DIR}")
    if RUN_FOLDER_NAME:
        candidates = [RESULTS_DIR / RUN_FOLDER_NAME]
    else:
        candidates = sorted({p.parent for p in RESULTS_DIR.rglob("02_original")
                             if (p.parent / "03_new_raters").is_dir()})
    candidates = [p for p in candidates if (p/"02_original").is_dir() and
                  (p/"03_new_raters").is_dir()]
    if len(candidates) != 1:
        found = "\n".join(f"  - {p}" for p in candidates) or "  (none)"
        raise RuntimeError("Expected exactly one run with 02_original and 03_new_raters.\n"
                           f"Found:\n{found}\nSet RUN_FOLDER_NAME at the top.")
    return candidates[0]

RUN = locate_run()
ORIGINAL = RUN / "02_original"
NEW = RUN / "03_new_raters"
OUT = RUN / "04_comparisons" / "combined_publication_figures_final"
OUT.mkdir(parents=True, exist_ok=True)

def read(root, filename, stage, index_col=None):
    matches = sorted((root/stage).rglob(filename)) if (root/stage).exists() else []
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} below {root/stage}; found {len(matches)}")
    print("Reading:", matches[0])
    return pd.read_csv(matches[0], index_col=index_col)

def save(fig, stem):
    for ext in ("png", "pdf", "tif"):
        kw = {"bbox_inches":"tight", "pad_inches":0.10}
        if ext != "pdf": kw["dpi"] = DPI
        if ext == "tif": kw["pil_kwargs"] = {"compression":"tiff_lzw"}
        fig.savefig(OUT/f"{stem}.{ext}", **kw)

def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", lw=.5, alpha=.35)
    ax.set_axisbelow(True)

def panel(ax, text, x=-.105, y=1.04):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold",
            ha="left", va="bottom", clip_on=False)

# ============================== FIGURE 3 =====================================
def figure3():
    orig = read(ORIGINAL,"process_signature_N20_scenario_means.csv","05_process_signatures")
    new = read(NEW,"process_signature_N20_scenario_means.csv","05_process_signatures")
    sets = (("Original",orig),("External-raters",new)); x=np.arange(5); width=.34
    offsets={"Original":-width/2,"External-raters":width/2}
    specs=(("mean_network_synchrony",r"Mean temporal network synchrony, $\bar{S}$"),
           ("mean_network_metastability",r"Mean network metastability, $\bar{M}$"),
           ("dwell_balance",r"DMN--FPN dwell balance, $B_{\mathrm{DF}}$"),
           ("switch_rate",r"DMN--FPN switch rate, $s_r$ (Hz)"))
    with plt.rc_context(STYLE):
        fig,axs=plt.subplots(2,2,figsize=(10,7.5)); rng=np.random.default_rng(0)
        for k,(ax,(metric,ylabel)) in enumerate(zip(axs.flat,specs)):
            for name,data in sets:
                means=[data.loc[data.domain==d,metric].mean() for d in ORDER]
                sds=[data.loc[data.domain==d,metric].std(ddof=1) for d in ORDER]
                ax.bar(x+offsets[name],means,width,yerr=sds,capsize=3,
                       color=[COLORS[d] for d in ORDER],
                       alpha=.86 if name=="Original" else .42,
                       edgecolor="black",linewidth=.8,
                       hatch="" if name=="Original" else "//",zorder=2)
                for i,d in enumerate(ORDER):
                    vals=data.loc[data.domain==d,metric].to_numpy(float)
                    ax.scatter(i+offsets[name]+rng.uniform(-.045,.045,len(vals)),vals,s=15,
                               color=COLORS[d],marker="o" if name=="Original" else "s",
                               edgecolor="black",linewidth=.45,zorder=4)
            ax.set_xticks(x,[SHORT[d] for d in ORDER],rotation=25,ha="right")
            ax.set_ylabel(ylabel)
            if metric=="dwell_balance":
                ax.axhline(0,color="#666",ls="--",lw=.9); ax.set_ylim(-1.05,1.05)
            else: ax.set_ylim(bottom=0)
            clean(ax); panel(ax,chr(65+k))
        handles=[Patch(fc="#777",ec="black",alpha=.86,label="Original"),
                 Patch(fc="#777",ec="black",alpha=.42,hatch="//",label="External-raters")]
        # Centered over panel A only, clear of panel B letter.
        axs[0,0].legend(handles=handles,title="Scenario set",frameon=False,ncol=2,
                        loc="lower center",bbox_to_anchor=(.5,1.08),fontsize=7.0,
                        title_fontsize=7.4,handlelength=1.8,columnspacing=1.2)
        fig.suptitle(r"Domain-level process signatures at $N_G=20$",
                     fontsize=14,fontweight="bold",y=.992)
        fig.subplots_adjust(left=.095,right=.985,bottom=.10,top=.84,wspace=.25,hspace=.42)
        save(fig,"combined_Figure_3_process_signatures"); return fig

# ============================== FIGURE 4 =====================================
def figure4():
    orig=read(ORIGINAL,"A0ABC_domain_summary.csv","09_ablation")
    new=read(NEW,"A0ABC_domain_summary.csv","09_ablation")
    sets=(("Original",orig),("External-raters",new)); x=np.arange(5)
    vw=.19; sw=.085; vo=dict(zip(VERSIONS,(-1.5*vw,-.5*vw,.5*vw,1.5*vw)))
    so={"Original":-sw/2,"External-raters":sw/2}
    specs=(("switch_rate",r"DMN--FPN switch rate, $s_r$ (Hz)"),
           ("dwell_balance",r"DMN--FPN dwell balance, $B_{\mathrm{DF}}$"),
           ("dmn_mean_dwell",r"Mean DMN-led dwell, $\mu_{\mathrm{DMN}}$ (s)"),
           ("fpn_mean_dwell",r"Mean FPN-led dwell, $\mu_{\mathrm{FPN}}$ (s)"))
    with plt.rc_context(STYLE):
        fig,axs=plt.subplots(2,2,figsize=(10.8,7.7))
        for k,(ax,(metric,ylabel)) in enumerate(zip(axs.flat,specs)):
            for version in VERSIONS:
                for name,data in sets:
                    z=data[data.version==version].set_index("domain").reindex(ORDER)
                    ax.bar(x+vo[version]+so[name],z[f"{metric}_mean"],sw,
                           yerr=z[f"{metric}_ci95"],capsize=1.6,
                           color=VERSION_COLORS[version],
                           alpha=.92 if name=="Original" else .46,
                           edgecolor="black",linewidth=.6,
                           hatch="" if name=="Original" else "//")
            ax.set_xticks(x,[SHORT[d] for d in ORDER],rotation=25,ha="right")
            ax.set_ylabel(ylabel)
            if metric=="dwell_balance":
                ax.axhline(0,color="#666",ls="--",lw=.9); ax.set_ylim(-1.05,1.05)
            else: ax.set_ylim(bottom=0)
            clean(ax); panel(ax,chr(65+k))
        vh=[Patch(fc=VERSION_COLORS[v],ec="black",label=v) for v in VERSIONS]
        sh=[Patch(fc="#777",ec="black",alpha=.92,label="Original"),
            Patch(fc="#777",ec="black",alpha=.46,hatch="//",label="External-raters")]
        leg=fig.legend(handles=vh,title="Model version",frameon=False,ncol=4,
                       loc="upper center",bbox_to_anchor=(.37,.95)); fig.add_artist(leg)
        fig.legend(handles=sh,title="Scenario set",frameon=False,ncol=2,
                   loc="upper center",bbox_to_anchor=(.76,.95))
        fig.suptitle("A0/A/B/C cycling ablation",fontsize=14,fontweight="bold",y=.993)
        fig.subplots_adjust(left=.09,right=.985,bottom=.10,top=.86,wspace=.25,hspace=.42)
        save(fig,"combined_Figure_4_ablation"); return fig

# ============================== FIGURE 5 =====================================
def figure5():
    def load(root):
        return (read(root,"entropy_complexity_scenario_means.csv","07_entropy_complexity_dwell"),
                read(root,"entropy_complexity_trial_domain_centroids.csv","07_entropy_complexity_dwell"),
                read(root,"entropy_complexity_continuum_curve.csv","07_entropy_complexity_dwell"),
                read(root,"features_time_metrics_raw.csv","07_entropy_complexity_dwell"))
    sets=(("Original scenarios",load(ORIGINAL)),("External-rater scenarios",load(NEW)))
    allh=np.concatenate([x[1][3].H.to_numpy() for x in sets]); allc=np.concatenate([x[1][3].C.to_numpy() for x in sets])
    hp=.04*np.ptp(allh); cp=.06*np.ptp(allc)
    with plt.rc_context(STYLE):
        fig,axs=plt.subplots(2,2,figsize=(8.3,7.2))
        for row,(name,(scenario,centroids,curve,raw)) in enumerate(sets):
            ax=axs[row,0]
            for d in LABELS:
                z=centroids[centroids.domain==d]; zs=scenario[scenario.domain==d]
                ax.errorbar(z.H.mean(),z.C.mean(),xerr=1.96*z.H.sem(),yerr=1.96*z.C.sem(),
                            fmt="o",ms=5,capsize=2.5,color=COLORS[d],label=SHORT[d])
                ax.scatter(zs.H,zs.C,s=23,facecolors="none",edgecolors=COLORS[d],linewidth=.8)
            ax.set_title(f"{name}: domain centroids"); ax.set_xlabel(r"Permutation entropy, $H$"); ax.set_ylabel(r"Statistical complexity, $C$")
            ax.legend(frameon=False,ncol=2,fontsize=6.4); clean(ax)
            ax=axs[row,1]; ordered=raw.sort_values("H")
            ax.scatter(ordered.H,ordered.C,c=ordered.H,cmap="viridis",s=3,alpha=.12,rasterized=True)
            ax.plot(curve.H,curve.C,color="black",lw=1.6,label="30-bin continuum")
            ax.set_title(f"{name}: trial-level continuum"); ax.set_xlabel(r"Permutation entropy, $H$"); ax.set_ylabel(r"Statistical complexity, $C$")
            ax.legend(frameon=False,loc="lower left"); clean(ax)
            # Use common H-axis limits across all panels.
            for k, ax in enumerate(axs.flat):
                ax.set_xlim(allh.min() - hp, allh.max() + hp)
                panel(ax, chr(65 + k), x=-0.12)
            
            # Full trial-level C range for Panels B and D.
            axs[0, 1].set_ylim(allc.min() - cp, allc.max() + cp)
            axs[1, 1].set_ylim(allc.min() - cp, allc.max() + cp)
            
            # Gather the values displayed in centroid Panels A and C.
            centroid_c_values = []
            
            for _, (scenario, centroids, curve, raw) in sets:
                centroid_c_values.extend(
                    scenario["C"].dropna().to_numpy(float)
                )
                centroid_c_values.extend(
                    centroids["C"].dropna().to_numpy(float)
                )
            
            centroid_c_values = np.asarray(centroid_c_values)
            
            c_min = centroid_c_values.min()
            c_max = centroid_c_values.max()
            c_range = c_max - c_min
            c_padding = max(0.15 * c_range, 0.00005)
            
            centroid_ylim = (
                c_min - c_padding,
                c_max + c_padding,
            )
            
            # Apply identical tighter limits to panels A and C.
            axs[0, 0].set_ylim(*centroid_ylim)
            axs[1, 0].set_ylim(*centroid_ylim)
        fig.suptitle("Entropy-complexity organization",fontsize=14,fontweight="bold",y=.985)
        fig.subplots_adjust(left=.105,right=.985,bottom=.09,top=.91,wspace=.28,hspace=.44)
        save(fig,"combined_Figure_5_entropy_complexity"); return fig

# ============================== FIGURE 6 =====================================
def figure6():
    sets=(("Original scenarios",read(ORIGINAL,"phenomenological_profile_perturbed_mean.csv","08_phenomenology",0)),
          ("External-rater scenarios",read(NEW,"phenomenological_profile_perturbed_mean.csv","08_phenomenology",0)))
    matrices=[x[1].reindex(LABELS)[list(INDEX_ORDER)].to_numpy(float) for x in sets]
    vmax=max(max(np.nanmax(np.abs(m)) for m in matrices),.05)
    with plt.rc_context(STYLE):
        fig,axs=plt.subplots(1,2,figsize=(10.2,4.7),constrained_layout=True)
        for k,(ax,(name,_),m) in enumerate(zip(axs,sets,matrices)):
            im=ax.imshow(m,cmap="RdBu_r",vmin=-vmax,vmax=vmax,aspect="auto",interpolation="nearest")
            ax.set_xticks(np.arange(5),INDEX_LABELS); ax.set_yticks(np.arange(5),[SHORT[d] for d in LABELS])
            ax.set_xlabel("Phenomenological index"); ax.set_ylabel("RSE domain")
            ax.set_title(name,fontsize=11,fontweight="bold",pad=10); panel(ax,chr(65+k),x=-.09)
        cb=fig.colorbar(im,ax=axs,fraction=.035,pad=.035); cb.set_label("Normalized mean z-scored index",labelpad=11)
        fig.suptitle("Phenomenological profiles under index-weight perturbation",fontsize=14,fontweight="bold")
        save(fig,"combined_Figure_6_phenomenological_profiles"); return fig

# ============================== FIGURE 7 =====================================
def load7(root):
    val=read(root,"validation_and_process_metrics_raw.csv","06_robustness_VAD")
    rob=read(root,"robustness_raw.csv","06_robustness_VAD")
    vad=read(root,"vad_parameter_sweep_raw.csv","06_robustness_VAD")
    base=read(root,"vad_only_baselines.csv","06_robustness_VAD")
    trials=val.groupby(["N_G","trial"]).correct.mean().rename("accuracy").reset_index()
    vs=trials.groupby("N_G").accuracy.agg(["mean","sem"]); rs=rob.groupby("N_G").accuracy.agg(["mean","sem"])
    ex=vad.assign(domain=vad.eligible_domains.fillna("").str.split("|")).explode("domain"); ex=ex[ex.domain.isin(LABELS)]
    vd=ex.groupby(["N_G","domain"]).correct.mean().unstack(); vo=vad.groupby("N_G").correct.mean()
    return vs,rs,vd,vo,base,vad

def figure7():
    orig=load7(ORIGINAL); new=load7(NEW); sets=(("Original",orig),("External-raters",new))
    styles={"Original":("-","o"),"External-raters":("--","s")}; cond={"Unperturbed":"#0072B2","±30%":"#D55E00"}
    with plt.rc_context(STYLE):
        fig,axs=plt.subplots(1,2,figsize=(9.4,3.8)); ax=axs[0]
        for name,(vs,rs,vd,vo,base,vad) in sets:
            ls,mk=styles[name]
            ax.errorbar(vs.index,vs["mean"],yerr=1.96*vs["sem"],color=cond["Unperturbed"],ls=ls,marker=mk,lw=1.8,ms=4,capsize=2)
            ax.errorbar(rs.index,rs["mean"],yerr=1.96*rs["sem"],color=cond["±30%"],ls=ls,marker=mk,lw=1.8,ms=4,capsize=2)
            y=float(base.loc[base.model!="Chance","loocv_accuracy"].max())
            ax.axhline(y,color="#188977",ls=ls,lw=1.1)
            # Align all reference labels in one vertical column and place them below the lines.
            reference_label_x = 38
            label_offset = 0.018
            ax.text(reference_label_x,y-label_offset,f"{name} VAD-only",
                    ha="left",va="top",fontsize=6.4,color="#146b5d",
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.78,pad=.30),
                    zorder=6)
        chance=float(orig[4].loc[orig[4].model=="Chance","loocv_accuracy"].iloc[0])
        ax.axhline(chance,color="#777",ls=":",lw=1.1)
        ax.text(reference_label_x,chance-label_offset,"Chance",
                ha="left",va="top",fontsize=6.4,color="#666666",
                bbox=dict(facecolor="white",edgecolor="none",alpha=.78,pad=.30),
                zorder=6)
        ax.set_title("Robustness and baselines"); ax.set_xlabel(r"$N_G$"); ax.set_ylabel("Accuracy")
        ax.set_xlim(3,52); ax.set_ylim(.15,1.02)
        h1=[Line2D([0],[0],color=cond[c],lw=2,label=c) for c in cond]
        h2=[Line2D([0],[0],color="#444",ls=styles[s][0],marker=styles[s][1],lw=1.4,label=s) for s in styles]
        # Small legends in empty vertical gap between green baseline and dashed curves.
        # Lower, larger legends with increased line spacing.
        legend_y = 0.515
        lg=ax.legend(handles=h1,title="Condition",frameon=False,loc="center left",
                     bbox_to_anchor=(.08,legend_y),fontsize=6.6,title_fontsize=7.0,
                     handlelength=2.4,handletextpad=.65,labelspacing=.55,
                     borderaxespad=0,borderpad=.20)
        ax.add_artist(lg)
        ax.legend(handles=h2,title="Scenario set",frameon=False,loc="center left",
                  bbox_to_anchor=(.37,legend_y),fontsize=6.6,title_fontsize=7.0,
                  handlelength=2.4,handletextpad=.65,labelspacing=.65,
                  borderaxespad=0,borderpad=.20)
        clean(ax)
        # Panel B unchanged conceptually: one copy because original/new curves coincide.
        ax=axs[1]; vd,vo=orig[2],orig[3]
        for d in LABELS:
            if d in vd.columns: ax.plot(vd.index,vd[d],color=COLORS[d],marker="o",ms=3,lw=1.25,label=SHORT[d])
        ax.plot(vo.index,vo.values,color="black",marker="^",ms=4.2,lw=1.8,label="Overall")
        ax.set_title("VAD expected-range accuracy"); ax.set_xlabel(r"$N_G$"); ax.set_ylabel("Accuracy"); ax.set_ylim(.78,1.01)
        ax.legend(frameon=False,loc="lower left",ncol=2,fontsize=6.6); clean(ax)
        ticks=sorted(set(orig[5].N_G).union(new[5].N_G))
        for k,a in enumerate(axs): panel(a,chr(65+k)); a.set_xticks(ticks)
        fig.subplots_adjust(left=.08,right=.985,bottom=.18,top=.86,wspace=.22)
        save(fig,"combined_Figure_7_robustness_VAD"); return fig

# ================================ RUN ========================================
print("Using run:",RUN)
figures=[figure3(),figure4(),figure5(),figure6(),figure7()]
print("\nAll combined figures saved to:\n",OUT)
if SHOW_FIGURES: plt.show()
else:
    for fig in figures: plt.close(fig)
