"""PRL experiments: (A) what one outline can tell about the shape (nesting), (B) partial outlines."""
import numpy as np
exec(open('certified.py').read().split('res={r:[]')[0])   # helpers: rand_rot, outline_conic, norm_sign, ellipse_params, kappa, fit
rng = np.random.default_rng(20)
CANDS = [1.2, 1.5, 2.0, 3.0]
def sample_outline(ratio):
    while True:
        a, c = ratio, 1.0; b = np.exp(rng.uniform(np.log(c), np.log(a)))
        R = rand_rot(); Z = rng.uniform(8, 20); xy = rng.uniform(-0.35, 0.35, 2)*Z
        Cn = norm_sign(outline_conic((a, b, c), R, np.array([xy[0], xy[1], Z]), F_PX))
        try: ctr, ax, V = ellipse_params(Cn)
        except Exception: continue
        if np.all(np.isfinite(ax)) and not np.any(np.abs(ctr) + ax.max() > W/2) and ax.min() >= 15:
            return ctr, ax, V
def kap_f(Ch, f): pos, _ = kappa(Ch, f); return np.sqrt(pos[1]/pos[0])
def kmin(Ch):
    fs = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 400)); return min(kap_f(Ch, f) for f in fs)
def fit_points(ctr, ax, V, frac=1.0):
    t0 = rng.uniform(0, 2*np.pi); t = t0 + rng.uniform(0, 2*np.pi*frac, 120)
    pts = ctr + (V @ np.vstack([ax[0]*np.cos(t), ax[1]*np.sin(t)])).T + rng.normal(scale=0.5, size=(120, 2))
    return fit(pts/W)
f = F_PX/W
print('(A) nesting: smallest consistent candidate (lower bound on a/c), f known and f free')
for true in CANDS:
    lbk, lbf = [], []
    for _ in range(200):
        Ch = fit_points(*sample_outline(true))
        k = kap_f(Ch, f); km = kmin(Ch)
        lbk.append(min([r for r in CANDS if k <= r], default=np.inf)); lbf.append(min([r for r in CANDS if km <= r], default=np.inf))
    lbk, lbf = np.array(lbk), np.array(lbf)
    print(f' true {true}: f known  ' + '  '.join(f'{r}:{np.mean(lbk==r)*100:.0f}%' for r in CANDS) + f'  none:{np.mean(np.isinf(lbk))*100:.1f}%'
          + f' | f free  ' + '  '.join(f'{r}:{np.mean(lbf==r)*100:.0f}%' for r in CANDS))
print('(B) partial outlines, f known: true shape accepted / a/c=1.2 rejected')
for frac in (1.0, 0.75, 0.5):
    row = []
    for true in (1.5, 2.0, 3.0):
        acc = rej = 0
        for _ in range(200):
            Ch = fit_points(*sample_outline(true), frac=frac)
            try: k = kap_f(Ch, f)
            except Exception: k = np.inf
            acc += k <= true; rej += k > 1.2
        row.append(f'{true}: {acc/2:.1f}% / {rej/2:.1f}%')
    print(f' arc {int(frac*100)}%  ' + '   '.join(row))
