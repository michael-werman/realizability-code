import os; os.makedirs('figures', exist_ok=True)
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
plt.rcParams.update({'font.size':8,'font.family':'STIXGeneral','mathtext.fontset':'stix','pdf.fonttype':42})
def rot(ax,ang):
    ax=np.array(ax,float); ax/=np.linalg.norm(ax); K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+np.sin(ang)*K+(1-np.cos(ang))*K@K
abc=np.array([1.6,1.05,0.55]); R=rot([1,0.4,0.3],0.9); X0=np.array([2.0,0.9,-2.0]); O=np.array([0.,0.,2.6])  # camera center at height f=2 above the image plane z=0
A=R@np.diag(1/abc**2)@R.T; L=R@np.diag(abc)@R.T                     # A = L^{-2}
w=O-X0; g=np.linalg.inv(L)@w
# contour generator: s on unit sphere with s.g/|g|^2 ... (plane s.g = 1)
n=g/np.linalg.norm(g); e1=np.cross(n,[0,0,1.]); e1/=np.linalg.norm(e1); e2=np.cross(n,e1); r=np.sqrt(1-1/np.dot(g,g))
ph=np.linspace(0,2*np.pi,240); S=(g/np.dot(g,g))[:,None]+r*(np.outer(e1,np.cos(ph))+np.outer(e2,np.sin(ph)))
Cg=X0[:,None]+L@S                                                   # contour generator on the ellipsoid
t=O[2]/(O[2]-Cg[2]); E=O[:,None]+t*(Cg-O[:,None])                    # image ellipse on z=0
# ellipsoid surface
u=np.linspace(0,2*np.pi,60); v=np.linspace(0,np.pi,30); U,V=np.meshgrid(u,v)
Sp=np.stack([np.cos(U)*np.sin(V),np.sin(U)*np.sin(V),np.cos(V)]); Xs=X0[:,None,None]+np.einsum('ij,jkl->ikl',L,Sp)
fig=plt.figure(figsize=(3.4,3.0)); ax=fig.add_subplot(111,projection='3d')
ax.plot_surface(*Xs,color='#f39c4a',alpha=0.55,linewidth=0,shade=True)
P=np.array([[-1.2,-1.6,0],[3.6,-1.6,0],[3.6,2.8,0],[-1.2,2.8,0]]); ax.add_collection3d(Poly3DCollection([P],alpha=0.12,facecolor='#5b8bd0',edgecolor='#5b8bd0'))
for k in range(0,240,20): ax.plot([O[0],Cg[0,k]],[O[1],Cg[1,k]],[O[2],Cg[2,k]],color='0.45',lw=0.5)
ax.plot(*Cg,color='#c0392b',lw=1.2); ax.plot(*E,color='#1f5fb4',lw=1.8)
ax.scatter(*O,color='k',s=12); ax.plot([0,0],[0,0],[0,O[2]],'k--',lw=0.8); ax.scatter(0,0,0,color='k',s=8)
ax.text(O[0]-0.2,O[1],O[2]+0.25,'camera center $O$',fontsize=8)
ax.text(-0.3,0,O[2]/2,'$f$',fontsize=9); ax.text(-0.45,-0.3,-0.25,'$p$',fontsize=8)
ax.text(E[0].max()+0.6,E[1].mean()+0.6,0.15,'outline $E$',color='#1f5fb4',fontsize=8)
ax.text(*(X0+np.array([1.0,-1.6,-1.2])),'ellipsoid $a\\geq b\\geq c$',color='#a04a00',fontsize=8)
ax.text(3.0,-1.5,0.0,'image plane',color='#3a6ab0',fontsize=7)
ax.view_init(elev=14,azim=-62); ax.set_box_aspect((1,0.9,1.15)); ax.set_axis_off()
ax.set_xlim(-1.2,3.6); ax.set_ylim(-1.6,2.8); ax.set_zlim(-3.3,2.9)
# inset: cross-section of the cone
M=np.dot(w,A@w)-1; Mm=M*A-np.outer(A@w,A@w); ev,Vv=np.linalg.eigh(Mm); pos=np.sort(ev[ev>0]); kap=np.sqrt(pos[1]/pos[0])
ia=fig.add_axes([0.64,0.66,0.3,0.24]); th=np.linspace(0,2*np.pi,200); aa,bb=1.0,1/kap
ia.plot(aa*np.cos(th),bb*np.sin(th),color='0.3',lw=1); ia.plot([-aa,aa],[0,0],'k-',lw=0.6); ia.plot([0,0],[-bb,bb],'k-',lw=0.6)
ia.set_aspect('equal'); ia.axis('off'); ia.set_title('cone cross-section',fontsize=7,pad=1)
ia.text(0,-bb-0.55,r'$\kappa=$long/short$\;\leq a/c$',ha='center',fontsize=7)
fig.savefig('figures/fig_schematic.pdf',bbox_inches='tight',pad_inches=0.02); print('kappa',kap.round(3),'a/c',abc[0]/abc[2])
