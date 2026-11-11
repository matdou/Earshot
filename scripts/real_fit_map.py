import json,sys,numpy as np,pandas as pd
sys.path.insert(0,'/home/user/Earshot/scripts'); sys.path.insert(0,'/home/user/Earshot')
from earshot import locate as L
from earshot.adsb import flights, load_box, engine_class
from earshot.audio import Spectrogram
from earshot.score import predict_curve
from earshot.terrain import elevation
from earshot.traffic import project
from earshot.trackscore import _brightness
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S='/tmp/claude-0/-home-user-Earshot/d324435d-4da7-5cf6-9fda-310808a717e6/scratchpad/real'
esid,hx,t0=int(sys.argv[1]),sys.argv[2],float(sys.argv[3])
s=json.load(open(f'{S}/out_{esid}/search/tbd.json')); b=sorted(s['all'],key=lambda r:-r['score'])[0]
site=pd.read_csv('results/eclipse_pilot/sites.csv').set_index('esid').loc[esid]
sp=Spectrogram.load(f'{S}/ESID_{esid}/spec.npz'); logpow=np.log(np.maximum(sp.W,1e-3)); dur=sp.t[-1]
g=float(elevation(site.lat,site.lon))
segs=flights(load_box('data/adsb_20240408_conus_low.parquet',site.lat,site.lon,20.0,t0-600,t0+dur+600),site.lat,site.lon,20.0,t0-600,t0+dur+600,ground_m=g,keep=("prop","rotor","unknown","jet"))
x,y=project(np.array([b['lat']]),np.array([b['lon']]),site.lat,site.lon); Ob=np.array([x[0],y[0],1.5])
seg=min([q for q in segs if q.hex==hx],key=lambda q:np.linalg.norm(q.xyz-Ob,axis=1).min())
print('pieces of',hx,[(len(q.t),round(float(np.linalg.norm(q.xyz-Ob,axis=1).min()))) for q in segs if q.hex==hx])
sh=np.arange(-10,11,2.0); G=np.arange(-1500,1501,100.0); Z=np.full((len(G),len(G)),np.nan); R=Z.copy(); best=(-9,None)
for i,dy in enumerate(G):
    for j,dx in enumerate(G):
        O=Ob+[dx,dy,0]
        zs,r,_=L.flight_zs(sp,logpow,L.trim(seg,O),O,b['start'],shifts=sh)
        if np.isfinite(zs).any():
            Z[i,j]=np.nanmax(zs); R[i,j]=r
            if Z[i,j]>best[0]: best=(Z[i,j],(dx,dy,r,float(sh[int(np.nanargmax(zs))])))
print('search result: %.0f m from the reported coordinates'%np.hypot(x[0],y[0]))
print('max z within +-1.5 km of it: %.1f at dx,dy=%s, range %.0f m, shift %+.0f s; share of positions with z>4: %.0f%%; z percentiles 50/90/99: %s'%(best[0],best[1][:2],best[1][2],best[1][3],100*np.nanmean(Z>4),np.nanpercentile(Z,[50,90,99]).round(1)))
O=Ob+[best[1][0],best[1][1],0]; st=b['start']+best[1][3]
lr,r=predict_curve(seg,O,st,sp.t,c=L.C); k=int(np.nanargmin(r)); tc=sp.t[k]; m=(sp.t>tc-60)&(sp.t<tc+60)
fig,ax=plt.subplots(1,2,figsize=(18,7))
M=np.log(np.maximum(sp.W[:,m],1e-3)); v=np.percentile(M,[50,99.7])
ax[0].imshow(M,origin='lower',aspect='auto',extent=[sp.t[m][0],sp.t[m][-1],sp.f[0],sp.f[-1]],vmin=v[0],vmax=v[1],cmap='magma')
mm=np.isfinite(lr)&(r<max(1500,2*np.nanmin(r))); f0s=np.arange(55,160,0.5)
bs=[_brightness(logpow,sp,sp.t[mm],lr[mm],np.array([f])) for f in f0s]; f0=f0s[int(np.argmax(bs))]
for h in (1,2,3,4): ax[0].plot(sp.t[m],h*f0*np.exp(lr[m]),'c--',lw=0.8)
ax[0].set_ylim(sp.f[0],sp.f[-1]); ax[0].set_title(f'{seg.type} {hx} from the best-fitting position: r={np.nanmin(r):.0f} m, f0={f0:.1f} Hz, z={best[0]:.1f}')
im=ax[1].imshow(Z,origin='lower',extent=[-1550,1550,-1550,1550],cmap='viridis'); plt.colorbar(im,ax=ax[1]); ax[1].set_title('z of this aircraft by microphone position (m from the search result); red = its track')
tr=seg.xyz[:,:2]-Ob[:2]; ax[1].plot(tr[:,0],tr[:,1],'r-',lw=1); ax[1].set_xlim(-1550,1550); ax[1].set_ylim(-1550,1550)
fig.tight_layout(); fig.savefig(f'{S}/fit_{esid}.png',dpi=70); print('saved',f'{S}/fit_{esid}.png')
