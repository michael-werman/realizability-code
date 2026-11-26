import os; os.makedirs('figures', exist_ok=True)
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'font.family':'STIXGeneral','mathtext.fontset':'stix','pdf.fonttype':42,'axes.unicode_minus':False})
AEQ,CPO=60268.,54364.
def kpred(latdeg,D):
    lat=np.radians(latdeg); O=np.array([D*np.cos(lat),0,D*np.sin(lat)]); L=np.array([AEQ**-2,AEQ**-2,CPO**-2])
    s=(O**2*L).sum()-1; u=O*L; M=np.diag(s*L)-np.outer(u,u); ev=np.sort(np.linalg.eigvalsh(M)); ev=ev[ev>0]; return np.sqrt(ev[1]/ev[0])
# Figure: Cassini
lats=np.linspace(-20,30,200); D=3.0e6
fig,ax=plt.subplots(figsize=(3.4,2.1))
ax.plot(lats,[kpred(l,D) for l in lats],'k-',lw=1,label='predicted (1-bar spheroid)')
ax.axhline(AEQ/CPO,color='#c0392b',ls='--',lw=0.9,label=r'bound $a/c=1.1086$')
meas=[(-3.65,1.1112,0.0004),(-5.25,1.1133,0.0004),(-12.31,1.1001,0.0004)]
Ds=[2985260,3493339,None]
for l,k,sd in meas: ax.errorbar(l,k,yerr=2*sd,fmt='o',color='#1f5fb4',ms=4,capsize=2)
ax.plot([],[],'o',color='#1f5fb4',ms=4,label='measured, Cassini')
ax.set_xlabel('planetocentric latitude of the viewpoint (deg)'); ax.set_ylabel(r'$\kappa$')
ax.set_xlim(-20,30); ax.set_ylim(1.07,1.12); ax.legend(fontsize=7,frameon=False,loc='lower left')
for sp in ['top','right']: ax.spines[sp].set_visible(False)
fig.savefig('figures/fig_cassini.pdf',bbox_inches='tight'); plt.close(fig)
# Figure: what one outline says (lower bound distribution), f known and f free
true=[1.2,1.5,2.0,3.0]; cands=[1.2,1.5,2.0,3.0]
fk={1.2:[100,0,0,0],1.5:[24,76,0,0],2.0:[10,28,62,0],3.0:[9,15,26,50]}
ff={1.2:[100,0,0,0],1.5:[40,60,0,0],2.0:[27,28,44,0],3.0:[15,26,25,34]}
cols=['#d9d9d9','#a6bddb','#3690c0','#034e7b']
fig,ax=plt.subplots(figsize=(3.4,1.9)); w=0.36
for i,t in enumerate(true):
    for j,(d,off) in enumerate([(fk,-w/2-0.01),(ff,w/2+0.01)]):
        b=0
        for c,v in enumerate(d[t]):
            ax.bar(i+off,v,w,bottom=b,color=cols[c],edgecolor='white',lw=0.4); b+=v
        ax.text(i+off,102,'known' if j==0 else 'free',ha='center',fontsize=6)
ax.set_xticks(range(4)); ax.set_xticklabels([f'true {t:g}' for t in true]); ax.set_ylabel('% of outlines'); ax.set_ylim(0,112)
for c,v in enumerate(cands): ax.bar(0,0,color=cols[c],label=f'lower bound {v:g}')
ax.legend(fontsize=6,ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.28))
for sp in ['top','right']: ax.spines[sp].set_visible(False)
fig.savefig('figures/fig_nesting.pdf',bbox_inches='tight'); plt.close(fig)
print('ok', [round(kpred(l,D),4) for l in (-3.65,-5.25,-12.31)])
