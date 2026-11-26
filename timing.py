import numpy as np, time
rng=np.random.default_rng(1)
# ratio test: one 3x3 eigen-decomposition
C=rng.normal(size=(3,3)); C=C+C.T; K=np.diag([800.,800.,1.])
t=time.perf_counter(); N=20000
for _ in range(N): np.linalg.eigvalsh(K@C@K)
t_ratio=(time.perf_counter()-t)/N
# scanning the parameter of Theorem 1 of Gaudilliere et al. (20,001 values)
a,b,c=3.,2.,1.; lA=np.array([1/a**2,1/b**2,1/c**2]); MA=np.vstack([np.ones(3),lA,lA**2]); Bp=np.diag([-1.,2.,1.])
d=np.cbrt(np.prod(lA)/np.linalg.det(Bp)); ms=-np.exp(np.linspace(np.log(1e-4),np.log(1e4),20001))
t=time.perf_counter(); M=200
for _ in range(M):
    V=np.vstack([np.sum(1/lA)-np.trace(np.linalg.inv(Bp))*ms/d,1-ms**3,np.trace(Bp)*d*ms**2-lA.sum()*ms**3]); D2=np.linalg.solve(MA,V); np.any(np.all(D2>=0,axis=0))
t_scan=(time.perf_counter()-t)/M
print(f"ratio test {t_ratio*1e6:.1f} us; parameter scan {t_scan*1e6:.0f} us; speedup {t_scan/t_ratio:.0f}x")
