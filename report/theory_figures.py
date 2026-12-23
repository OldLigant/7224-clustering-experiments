"""Rebuild Figures 1, 2, 4, 5 and 11 from exact calculations and saved experiment tables."""
from pathlib import Path
from itertools import permutations, product
from math import factorial, log, prod
from collections import Counter
from fractions import Fraction
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
DATA = ROOT.parent / "Newman-2020" / "results"
ink, sea, red, blue = "#182F42", "#076A68", "#B6532B", "#3866A8"
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":12,
                     "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold",
                     "axes.titlesize":13,"axes.titlepad":10,"legend.fontsize":10.8,
                     "legend.frameon":False,"pdf.fonttype":42})

def save(fig, name):
    fig.savefig(OUT/name, bbox_inches="tight", pad_inches=.05, dpi=200)
    plt.close(fig)

def panels(width=11, height=3.45, n=2):
    fig, axes=plt.subplots(1,n,figsize=(width,height),layout="constrained")
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D5DFE6',lw=.7)
    return fig,axes

def roadmap():
    fig,ax=plt.subplots(figsize=(11,4.85))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,11),ylim=(0,4.85))
    ax.axis('off')
    def box(x,y,w,h,title,lines,c):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=.09',
                                   lw=1.3,edgecolor=c,facecolor='#F6F9FA'))
        mid=x+w/2
        ax.text(mid,y+h-.3,title,weight='bold',size=13,ha='center',va='center',color=c)
        for j,t in enumerate(lines):
            ax.text(mid,y+h-.68-j*.32,t,ha='center',va='center',size=11.7)
    box(.05,1.39,2.58,2.05,'Vinh et al. (2010)',
        ['How much agreement','arises by chance?','Normalized distances','and adjusted similarity'],ink)
    for y,label,c in [(4.65,"Permutation scores and selection",sea), (2.1,"Information and the cost of coding a table",red)]:
        ax.text(3.22,y,label,weight='bold',color=c,size=13,va='center')
    box(3.22,2.65,3.54,1.7,'Romano et al. (2016)',
        [r'Tsallis entropy links AMI and ARI.',r'Standardization accounts for',r'differences in score dispersion.'],sea)
    box(7.28,2.65,3.64,1.7,'Klede et al. (2023)',
        ['Permutation ranks and ties',r'Mean rank $1/2$ under the null',r'Finite-sample checks in Section 3.3'],sea)
    box(3.22,.06,3.54,1.7,'Newman et al. (2020)',
        [r'Uniform code for feasible tables',r'Cost per object $\ln\Omega/N$',r'$\mathrm{RMI}=I_0-\ln\Omega/N$'],red)
    box(7.28,.06,3.64,1.7,'Permutation code',
        [r'Table probability $Q_T$',r'Expected cost $H(Q)/N=\mathbb{E}_Q[I_0]$',r'AMI uses $\mathbb{E}_Q[I]$ instead.'],red)
    for y,c in [(3.5,sea),(.91,red)]:
        for x0,y0,x1 in [(2.65,2.42,3.19),(6.79,y,7.25)]:
            ax.annotate('',(x1,y),(x0,y0),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.5))
    save(fig,'fig_roadmap.pdf')

def means(n,k):
    freq=Counter([n//k+int(i<n%k) for i in range(k)])
    emi=bound=0
    for a,f in freq.items():
        for b,g in freq.items():
            v=np.arange(1,min(a,b)+1)
            emi+=f*g*np.sum(hypergeom.pmf(v,n,a,b)*v/n*np.log(n*v/(a*b)))
            bound+=f*g*a*b/n**2*log(n*(a-1)*(b-1)/((n-1)*a*b)+n/(a*b))
    return emi,bound,log(1+(k-1)**2/(n-1)),sum(f*a/n*log(n/a) for a,f in freq.items())

def vinh():
    fig,(a,b)=panels()
    ks=np.arange(2,21)
    e,t,l,h=np.array([means(100,int(k)) for k in ks]).T
    a.plot(ks,h,':',color=ink,label='Marginal entropy')
    a.plot(ks,l,'--',color=red,lw=2,label='Simple bound')
    a.plot(ks,t,':',color=blue,lw=2,label='Bound using margins')
    a.plot(ks,e,'o-',ms=4,color=sea,label=r'Expected MI')
    a.set(title=r'(a) Mutual information at $N=100$',xlabel='Clusters per partition ($K$)',ylabel='Nats',xticks=ks[::2],ylim=(0,3.1))
    a.legend()
    x=[5,10,15,20,30,50,75,100,150,200]
    for k,c in [(5,ink),(10,sea)]:
        y=np.array([means(n*k,k) for n in x])
        b.plot(x,y[:,0]/log(k),'o-',ms=4,color=c,label=rf'Expected NMI$_{{\max}}$, $K={k}$')
        b.plot(x,y[:,2]/log(k),'--',color=c,label=rf'Simple bound, $K={k}$')
    b.set(title=r'(b) Random similarity at fixed $K$',xlabel=r'Objects per cluster ($N/K$)',ylabel=r'Fraction of $\ln K$',ylim=(0,.64))
    b.legend()
    save(fig,'fig_vinh_bounds.pdf')

def pairs(a,b):
    return sum(m*(m-1)//2 for m in Counter(zip(a,b)).values())

def pmi(a,b,q):
    # At fixed margins, the product of n_ij**n_ij orders Shannon scores exactly.
    def stat(u):
        if q==2:
            return pairs(u,b)
        return prod(m**m for m in Counter(zip(u,b)).values())
    obs=stat(a)
    return Fraction(sum(2*(obs>x)+(obs==x) for x in map(stat,permutations(a))),2*factorial(len(a)))

def klede():
    a=(0,1,1,0)
    for q in (1,2):
        v,w=([pmi(a,b,q) for b in product(range(k),repeat=4)
              if list(dict.fromkeys(b))==list(range(k))] for k in (2,3))
        assert len(v)==7 and len(w)==6
        assert sum(v)/7==sum(w)/6==Fraction(1,2)
        assert (sum(i>j for i,j in product(v,w)),sum(i==j for i,j in product(v,w)))==(20,10)
        mass=[[float(Counter(z)[i]/len(z)) for i in (Fraction(1,3),Fraction(1,2),Fraction(5,6))] for z in (v,w)]
        assert np.allclose(mass,[[2/7,4/7,1/7],[4/6,0,2/6]])
    a=(0,1,2,1,2,0)
    counts=[]
    for b in [(1,0,1,2,2,2),(3,0,1,2,2,2)]:
        assert pairs(a,b)==0 and pmi(a,b,2)==Fraction(1,5)
        values=Counter(pairs(u,b) for u in permutations(a))
        counts.append([values[i] for i in range(3)])
    assert counts==[[288,288,144],[288,432,0]]
    fig,axes=panels(height=3.25)
    for ax,data,title,leg,labels,xlab,ylab,ymax in [
        (axes[0],mass,r'(a) Same mean, different ranks ($N=4$)',('Two clusters','Three clusters'),
         [r'$1/3$',r'$1/2$',r'$5/6$'],'Permutation rank','Probability',.87),
        (axes[1],counts,r'(b) A perfect split with a tied rank ($N=6$)',('Before split','After split'),
         ['0','1','2'],'Pairs together in both partitions','Permutations',565)]:
        for j,(z,c) in enumerate(zip(data,[sea,red])):
            bars=ax.bar(np.arange(3)+(j-.5)*.36,z,width=.34,color=c,label=leg[j])
            ax.bar_label(bars,labels=[str(Fraction(t).limit_denominator(7)) for t in z],padding=3,fontsize=11)
        ax.set_xticks(range(3),labels)
        ax.set(title=title,xlabel=xlab,ylabel=ylab,ylim=(0,ymax))
        ax.legend(loc='upper center',ncol=2)
    save(fig,'fig_type12_monotonicity.pdf')

def newman():
    data=pd.read_csv(DATA/'exp3_penalty_scaling.csv')
    row=data.query('N==100 and K<=15')
    fig,(a,b)=panels(height=3.6)
    a.axis('off')
    a.set_title('(a) Describing the same labels with two codes')
    for y,t,labels in [(.81,r'$H_2$   Without the reference',['Sizes','Labels given sizes']),
                       (.45,r'$H_4$   With the reference',['Sizes','Table','Labels given table'])]:
        a.text(.02,y,t,fontsize=12.5,weight='bold',transform=a.transAxes)
        for i,lab in enumerate(labels):
            x=[.02,.23,.44][i]
            w=.19 if i<len(labels)-1 else .98-x
            c=ink if i==0 else red if lab=='Table' else sea
            a.add_patch(plt.Rectangle((x,y-.21),w,.16,color=c,transform=a.transAxes))
            a.text(x+w/2,y-.13,lab,va='center',ha='center',color='white',transform=a.transAxes)
    a.text(.5,.07,r'$H_2-H_4=I_0-\ln\Omega/N$',ha='center',transform=a.transAxes,size=15)
    b.plot(row.K,row.DE_penalty_bits*log(2),'s-',ms=4,color=red,label=r'Uniform code (estimated)')
    b.plot(row.K,row.E_I0_bits*log(2),'o-',ms=4,color=sea,label=r'Permutation code $H(Q)/N$')
    b.plot(row.K,[means(100,k)[0] for k in row.K],'--',lw=2,color=blue,label=r'Shannon baseline $\mathbb{E}_Q[I]$')
    b.set(title=r'(b) Expected cost and Shannon baseline ($N=100$)',xlabel='Clusters per partition ($K$)',ylabel='Nats per object',ylim=(0,1.65))
    b.legend(loc='upper left')
    save(fig,'fig_coding_scheme.pdf')
    fig,axes=panels(15,4.25,3)
    a,b,c=axes
    for n,style in [(100,'-'),(500,'--')]:
        r=data[data.N==n]
        for key,col,label in [('DE_penalty_bits',red,'Uniform (est.)'),('E_I0_bits',sea,'Permutation')]:
            a.plot(r.K,r[key],style,color=col,label=f'{label}, $N={n}$',lw=2)
    a.set(title='(a) Table code lengths',xlabel='Clusters per partition ($K$)',ylabel='Bits per object')
    r=pd.read_csv(DATA/'exp3_random_baselines.csv')
    for name,col in zip(['I_0','RMI','AMI','ARI'],[blue,red,ink,sea]):
        b.plot(r.K,r[name+'_mean'],color=col,label={'I_0':r'$I_0$ (bits)','RMI':'RMI (est., bits)'}.get(name,name),
               ls='--' if name=='ARI' else '-',lw=1.8)
    b.set(title=r'(b) Random candidates ($N=100$, $K_{\rm ref}=5$)',xlabel='Candidate clusters ($K$)',ylabel='Mean score')
    r=pd.read_csv(DATA/'exp3_omega_accuracy.csv').query("regime=='2xS_N40'")
    for key,col,name,style in [('exact',ink,'Exact','o-'),('DE',red,'Diaconis–Efron','--'),('Bekessy',blue,'Békéssy',':')]:
        c.plot(r.S,r[key+'_log2_Omega']/40,style,color=col,label=name,lw=2,ms=4)
    c.set(title=r'(c) Table costs ($2\times S$, $N=40$)',xlabel=r'Columns ($S$)',ylabel=r'$\log_2\Omega/N$ (bits)')
    for ax in axes: ax.legend()
    save(fig,'newman_theory.png')

if __name__=='__main__':
    roadmap()
    vinh()
    klede()
    newman()
