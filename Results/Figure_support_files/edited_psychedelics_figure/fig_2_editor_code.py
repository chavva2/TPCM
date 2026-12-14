# -*- coding: utf-8 -*-
"""Standalone Psychedelics representative figure, styled like edited Mindfulness.
Run in Spyder (F5). Does not import the TPM master or require results CSVs.
The only layout departure from the Mindfulness reference is placing the two
legends ABOVE their respective axes, away from the plotted trajectories.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

N_TRIALS=25
N_G=20
LAMBDA=2.3
C_GG=2.1
T,WARM,DT,SAVE_DT=130.,35.,.02,.04
SHOW_FIGURE=True
OUT=Path(__file__).resolve().parent/'edited_psychedelics_figure'
COLORS=('#0072B2','#E69F00','#009E73','#CC79A7')
NAMES=('DMN','FPN','SN','VN')
COUPLING=np.array([[0,-.4,-.5,-.2],[-.4,0,.3,-.1],[-.5,.3,0,.4],[-.2,-.4,.5,0]])

def simulate(seed):
    v,a,d=.700,.675,.175
    rng=np.random.default_rng(seed)
    shifts=np.array([.9*v-.4*a+.3*d+.2*v*v-.2*abs(v)*a,
                     .4*v*v-.2*a+.8*d+.4*d*d,
                     .7*a+.3*abs(v)+.2*d+.2*v*v,
                     .8*a+.3*abs(v)*a+.5*v*a+.2*d+.1*d*d])
    freq=2*np.pi*(np.array([.4,.2,.2,.2])+shifts)
    n=4*N_G
    groups=[np.arange(i*N_G,(i+1)*N_G) for i in range(4)]
    inter=np.zeros((n,n)); intra=np.zeros((n,n))
    for i in range(4):
        for j in range(4):
            if i==j: intra[np.ix_(groups[i],groups[j])]=C_GG
            else: inter[np.ix_(groups[i],groups[j])]=LAMBDA*COUPLING[i,j]
    np.fill_diagonal(inter,0); np.fill_diagonal(intra,0)
    omega=np.concatenate([rng.normal(freq[i],.1*2*np.pi,N_G) for i in range(4)])
    theta=rng.uniform(0,2*np.pi,n)
    RD,RF=.62,.42; xD,xF=RD,RF; E=0.; previous=1; pulsed=False
    biasD=.9*(.5-d); biasF=.9*(d-.5); competition=LAMBDA*abs(COUPLING[0,1])/2
    tonic=.7*max(a-.58,0.)
    tlist=[]; A=[[] for _ in range(4)]; R=[[] for _ in range(4)]
    mult=np.ones(n)
    for step in range(int(T/DT)):
        t=step*DT
        for i,gain in enumerate((RD/.6,RF/.6,1.,1.)):
            mult[groups[i]]=np.clip(gain,.4,1.6)
        K=inter+intra*mult[:,None]
        st,ct=np.sin(theta),np.cos(theta)
        dtheta=omega+(ct*(K@st)-st*(K@ct))/n
        theta+=DT*dtheta
        if not pulsed and t>=WARM:
            E+=1.15*(a+.3*abs(v)); pulsed=True
        e=1/(1+np.exp(-(E-.42)/.06))
        aD=(LAMBDA/2)*(1-e*1.15*xD)
        aF=(LAMBDA/2)*(1-e*1.15*xF)
        dRD=RD*(-.30+aD*(1-RD**2))-competition*RF*RD+biasD
        dRF=RF*(-.30+aF*(1-RF**2))-competition*RD*RF+biasF
        # Preserve the master code's random-number draws with noise disabled.
        RD=np.clip(RD+DT*dRD+0.*np.sqrt(DT)*rng.standard_normal(),0.,1.2)
        RF=np.clip(RF+DT*dRF+0.*np.sqrt(DT)*rng.standard_normal(),0.,1.2)
        xD+=DT*(-xD+RD)/4; xF+=DT*(-xF+RF)/4
        leader=1 if RD>=RF else -1
        E=max(E+DT*(tonic-.022*E)-.010*float(leader!=previous),0.)
        previous=leader
        if t>=WARM and step%int(round(SAVE_DT/DT))==0:
            tlist.append(t-WARM)
            for i,group in enumerate(groups):
                R[i].append(abs(np.mean(np.exp(1j*theta[group]))))
                A[i].append(np.mean(np.abs(dtheta[group])))
    return np.asarray(tlist),np.asarray(A),np.asarray(R)

def main():
    results=[]
    for k in range(N_TRIALS):
        results.append(simulate(k*1009+23))
        print(f'Psychedelics: {k+1}/{N_TRIALS} trials',end='\r',flush=True)
    print()
    t=results[0][0]
    with plt.rc_context({'font.family':'Arial','font.size':11,'axes.labelsize':13,
                         'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11,
                         'axes.linewidth':1.,'mathtext.fontset':'dejavusans',
                         'pdf.fonttype':42,'ps.fonttype':42}):
        fig,axes=plt.subplots(3,1,figsize=(9,9),sharex=True)
        for i,name in enumerate(NAMES):
            color=COLORS[i]
            aa=np.stack([z[1][i] for z in results]); rr=np.stack([z[2][i] for z in results])
            for trace in aa: axes[0].plot(t,trace,color=color,alpha=.06,lw=.55,zorder=1)
            for trace in rr: axes[1].plot(t,trace,color=color,alpha=.06,lw=.55,zorder=1)
            for ax,series in ((axes[0],aa),(axes[1],rr)):
                ax.plot(t,series.mean(axis=0),color=color,lw=2.2,
                        label=rf'$\mathrm{{{name}}}$',zorder=3)
        dd=np.stack([z[2][0]-z[2][1] for z in results])
        for trace in dd: axes[2].plot(t,trace,color='#888888',alpha=.06,lw=.55,zorder=1)
        axes[2].plot(t,dd.mean(axis=0),color='black',lw=2.2,zorder=3)
        axes[2].axhline(0,color='#666666',ls='--',lw=1.2,zorder=2)
        axes[0].set_ylabel(r'Activation, $A_G(t)$')
        axes[1].set_ylabel(r'Order parameter, $R_G(t)$')
        axes[2].set_ylabel(r'Leadership, $d(t)$')
        axes[2].set_xlabel(r'Time after warm-up, $t$ (s)')
        for ax in axes[:2]:
            ax.legend(frameon=False,ncol=4,loc='lower center',
                      bbox_to_anchor=(.5,1.035),borderaxespad=0,
                      handlelength=2.5,columnspacing=1.3)
        for letter,ax in zip('ABC',axes):
            ax.text(-.10,1.04,letter,transform=ax.transAxes,fontsize=15,
                    fontweight='bold',ha='left',va='bottom',clip_on=False)
            ax.tick_params(direction='out',length=4,width=1)
            ax.margins(x=0)
        fig.suptitle('Psychedelics: simulated network dynamics',fontsize=16,
                     fontweight='bold',y=.985)
        fig.subplots_adjust(left=.15,right=.985,bottom=.09,top=.86,hspace=.39)
        OUT.mkdir(exist_ok=True)
        stem=OUT/'scenario_psychedelics_dynamics_edited'
        fig.savefig(stem.with_suffix('.png'),dpi=600,bbox_inches='tight',pad_inches=.08)
        fig.savefig(stem.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.08)
        fig.savefig(stem.with_suffix('.tif'),dpi=600,bbox_inches='tight',pad_inches=.08,
                    pil_kwargs={'compression':'tiff_lzw'})
        print('Saved:',stem)
        if SHOW_FIGURE: plt.show()
        else: plt.close(fig)

if __name__=='__main__': main()
