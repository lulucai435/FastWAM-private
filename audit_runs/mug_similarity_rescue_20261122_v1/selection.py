"""Deterministic offline window selection; receives only raw similarities."""
import numpy as np

def select_windows(values):
 v=np.asarray(values,dtype=float)
 assert v.ndim==1 and len(v)>=12 and np.isfinite(v).all()
 # Zero-based centers2..N-2 => plan3..N-1, keeping room for a three-plan window.
 centers=np.arange(2,len(v)-1)
 threshold=float(np.quantile(v[centers],.2));median=float(np.median(v[centers]))
 eligible=[int(i) for i in centers if v[i]<=threshold and v[i]<=v[i-1] and v[i]<=v[i+1]]
 valley=eligible[0] if eligible else int(centers[np.argmin(v[centers])])
 disjoint=[int(i) for i in centers if abs(i-valley)>2]
 normal=[i for i in disjoint if v[i]>=median]
 third=lambda i:min(2,3*i//len(v))
 same=[i for i in normal if third(i)==third(valley)]
 pool=same or normal
 if pool:ordinary=min(pool,key=lambda i:(abs(i-valley),i))
 else:ordinary=min(disjoint,key=lambda i:(-v[i],abs(i-valley),i))
 assert abs(valley-ordinary)>2
 windows=[('valley_single',valley,1),('before_valley_single',valley-1,1),('ordinary_single',ordinary,1),('valley_three',valley-1,3),('ordinary_three',ordinary-1,3)]
 assert all(start>=0 and start+width<=len(v) for _,start,width in windows)
 return dict(valley_plan1=valley+1,ordinary_plan1=ordinary+1,valley_similarity=float(v[valley]),ordinary_similarity=float(v[ordinary]),threshold20=threshold,median=median,local_minimum_found=bool(eligible),ordinary_same_third=third(valley)==third(ordinary),ordinary_at_least_median=bool(v[ordinary]>=median),windows=windows)
