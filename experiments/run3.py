import numpy as np,time,pickle
from bench import info
from algos import *
FES=30000;RUNS=30
NEW={'SH-HS':(True,True,True,True,50,0.15),'A1:no-adapt':(False,True,True,True,50,0.15),'A2:no-spread':(True,False,True,True,50,0.15),'A3:no-gbest':(True,True,False,True,50,0.15),'A4:no-levy':(True,True,True,False,50,0.15),'A5:no-restart':(True,True,True,True,0,0.15)}
R={}
def go(fid,a,fn):
    D,l,u=info(fid);v=[];c=[];tm=[]
    for s in range(RUNS):
        t0=time.perf_counter();b,cc=fn(fid,D,l,u,1000+s);tm.append(time.perf_counter()-t0);v.append(b);c.append(cc)
    R[(fid,a)]=(np.array(v),np.array(c),np.mean(tm))
base={'HS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,0,False,False,False,False,0,0,0.0),'IHS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,1,False,False,False,False,0,0,0.0),'GHS':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,2,False,False,False,False,0,0,0.0),'PSO':lambda f,D,l,u,s:pso_run(f,D,l,u,FES,s),'GWO':lambda f,D,l,u,s:gwo_run(f,D,l,u,FES,s),'WOA':lambda f,D,l,u,s:woa_run(f,D,l,u,FES,s),'A6:no-refine':lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,True,True,True,True,50,0,0.0)}
for fid in list(range(1,24))+[101,102,103,211,212,213,214]:
    for a,(ad,sp,gb,lv,rs,ls) in NEW.items(): go(fid,a,lambda f,D,l,u,s:hs_run(f,D,l,u,FES,s,3,ad,sp,gb,lv,rs,0,ls))
    if fid>200:
        for a,fn in base.items(): go(fid,a,fn)
    print(fid,flush=True);pickle.dump(R,open('res3.pkl','wb'))
print('DONE')
