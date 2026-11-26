import numpy as np
exec(open('nesting_partial.py').read().split("f = F_PX/W\nprint('(A)")[0])
f=F_PX/W
def fit_sigma(ctr,ax,V,sigma):
    t=rng.uniform(0,2*np.pi,120); pts=ctr+(V@np.vstack([ax[0]*np.cos(t),ax[1]*np.sin(t)])).T+rng.normal(scale=sigma,size=(120,2)); return fit(pts/W)
for sigma in (1.0,2.0):
    row=[]
    for true in (1.5,2.0,3.0):
        acc=rej=0
        for _ in range(200):
            k=kap_f(fit_sigma(*sample_outline(true),sigma),f); acc+=k<=true; rej+=k>1.2
        row.append(f'{true}: {acc/2:.1f}%/{rej/2:.1f}%')
    print('sigma',sigma,'  '.join(row))
