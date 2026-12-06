import numpy as np,time,pickle,sys
from bench import info,feval
from algos import *
FES=30000;RUNS=30
ALG={ 'HS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,0,False,False,False,False,0,0,0.0),
 'IHS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,1,False,False,False,False,0,0,0.0),
 'GHS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,2,False,False,False,False,0,0,0.0),
 'PSO':lambda f,D,l,u,s:pso_run(f,D,l,u,FES,s),
 'GWO':lambda f,D,l,u,s:gwo_run(f,D,l,u,FES,s),
 'WOA':lambda f,D,l,u,s:woa_run(f,D,l,u,FES,s),
 'SH-HS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,True,True,True,True),
 'A1:no-adapt':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,False,True,True,True),
 'A2:no-spread':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,True,False,True,True),
 'A3:no-gbest':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,True,True,False,True),
 'A4:no-levy':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,True,True,True,False)}
fids=list(range(1,24))+[101,102,103]
import os
R=pickle.load(open('res.pkl','rb')) if os.path.exists('res.pkl') else {}
for fid in fids:
    if (fid,'SH-HS') in R and (fid,'A4:no-levy') in R: continue
    D,l,u=info(fid)
    for a,fn in ALG.items():
        vals=[];cv=[];tm=[]
        for s in range(RUNS):
            t0=time.perf_counter();b,c=fn(fid,D,l,u,1000+s);tm.append(time.perf_counter()-t0)
            vals.append(b);cv.append(c)
        R[(fid,a)]=(np.array(vals),np.array(cv),np.mean(tm))
    print(fid,flush=True)
    pickle.dump(R,open('res.pkl','wb'))
print('DONE')
