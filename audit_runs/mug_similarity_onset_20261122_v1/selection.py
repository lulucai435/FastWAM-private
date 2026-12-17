import numpy as np

def select_onset(values,valley_plan1):
 v=np.asarray(values,float);valley=valley_plan1-1
 assert v.ndim==1 and np.isfinite(v).all() and 3<=valley<len(v)-1
 start=max(2,valley-12);peak=start+int(np.argmax(v[start:valley]))
 candidates=[i for i in range(peak+1,valley+1) if v[peak]-v[i]>=.005]
 assert candidates,'No qualifying onset; do not silently substitute a window'
 onset=candidates[0];duration=valley-onset+1
 assert duration>=3,'No distinct duration arm; revise protocol before launch if necessary'
 stable=[]
 for i in range(2,onset-duration+1):
  w=v[i:i+duration]
  if w.mean()>=v[onset]+.005 and np.ptp(w)<=.015 and np.max(np.abs(np.diff(w)))<=.006:stable.append(i)
 assert stable,'No qualified stable control; no postfailure fallback'
 normal=stable[-1]
 windows=[('onset_single',onset,1),('onset_three',onset,3),('onset_through_valley',onset,duration),('stable_single',normal,1),('stable_three',normal,3),('stable_duration_matched',normal,duration)]
 assert normal+duration<=onset
 return dict(peak_plan1=peak+1,onset_plan1=onset+1,valley_plan1=valley+1,duration=duration,stable_start_plan1=normal+1,stable_end_plan1=normal+duration,onset_similarity=float(v[onset]),stable_mean=float(v[normal:normal+duration].mean()),stable_range=float(np.ptp(v[normal:normal+duration])),stable_max_change=float(np.max(np.abs(np.diff(v[normal:normal+duration])))),windows=windows)
