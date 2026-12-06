import numpy as np,time,pickle
from bench import info
from algos import *
FES=30000;RUNS=30
ALG={'SH-HS':(True,True,True,True),'A1:no-adapt':(False,True,True,True),'A2:no-spread':(True,False,True,True),'A3:no-gbest':(True,True,False,True),'A4:no-levy':(True,True,True,False)}
R={}
for fid in list(range(1,24))+[101,102,103]:
    D,l,u=info(fid)
    for a,(ad,sp,gb,lv) in ALG.items():
        v=[];c=[];tm=[]
        for s in range(RUNS):
            t0=time.perf_counter();b,cc=hs_run(fid,D,l,u,FES,1000+s,3,ad,sp,gb,lv,50,0,0.0);tm.append(time.perf_counter()-t0);v.append(b);c.append(cc)
        R[(fid,a)]=(np.array(v),np.array(c),np.mean(tm))
    print(fid,flush=True);pickle.dump(R,open('res2.pkl','wb'))
print('DONE')
