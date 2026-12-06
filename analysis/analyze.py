import numpy as np,pickle,scipy.stats as st
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R=pickle.load(open('res.pkl','rb'))
fids=sorted({k[0] for k in R});main=['HS','IHS','GHS','PSO','GWO','WOA','SH-HS'];abl=['SH-HS','A1:no-adapt','A2:no-spread','A3:no-gbest','A4:no-levy','A5:no-restart','A6:no-refine']
name=lambda f:f'F{f}' if f<100 else {101:'Spring',102:'PVessel',103:'Weld',211:'SR-Ellip',212:'SR-Rastr',213:'SR-Ackley',214:'SR-Rosen'}[f]
M={(f,a):R[(f,a)][0] for f,a in R}
def table(algs):
    rows=[];
    for f in fids:
        rows.append([name(f)]+[(np.mean(M[(f,a)]),np.std(M[(f,a)])) for a in algs])
    return rows
def ranks(algs):
    mm=np.array([[np.mean(M[(f,a)]) for a in algs] for f in fids])
    rk=np.array([st.rankdata(r) for r in mm]);return rk
out={}
for nm,algs in (('main',main),('abl',abl)):
    rk=ranks(algs);mr=rk.mean(0)
    chi,p=st.friedmanchisquare(*[rk[:,i] for i in range(len(algs))])
    out[nm]=dict(algs=algs,mr=mr,chi=chi,p=p,rows=table(algs))
# wilcoxon rank-sum SH-HS vs each (per function): +: SH-HS significantly better, -: worse, =: no diff
wl={}
for a in main[:-1]+abl[1:]:
    w=l=e=0;ps=[]
    for f in fids:
        x,y=M[(f,'SH-HS')],M[(f,a)]
        if np.array_equal(x,y): e+=1;ps.append(1.0);continue
        p=st.ranksums(x,y).pvalue;ps.append(p)
        if p<0.05:
            if np.mean(x)<np.mean(y): w+=1
            else: l+=1
        else: e+=1
    wl[a]=(w,e,l,ps)
out['wl']=wl
out['time']={a:np.mean([R[(f,a)][2] for f in fids]) for a in set(main+abl)}
out['hit']={a:np.mean([np.mean(M[(f,a)]) for f in fids]) for a in main}
pickle.dump(out,open('out.pkl','wb'))
for nm in('main','abl'):
    o=out[nm];print(nm,dict(zip(o['algs'],np.round(o['mr'],2))),'chi',round(o['chi'],2),'p',o['p'])
for a,(w,e,l,_) in wl.items():print(a,'W/T/L',w,e,l)
print(out['time'])
for r in out['main']['rows']:print(r[0],' '.join(f'{m:.3g}±{s:.2g}' for m,s in r[1:]))
# figures
sel=[1,5,9,10,12,8,20,23,101,102,103]
sel=[1,5,9,10,11,13,'Spring','Weld'] 
selids=[1,5,9,12,23,101,103,212]
col=dict(zip(main,['gray','tab:blue','tab:green','tab:orange','tab:purple','tab:brown','red']))
fig,ax=plt.subplots(2,4,figsize=(16,7))
for a_,f in zip(ax.ravel(),selids):
    for a in main:
        c=R[(f,a)][1].copy()
        for i in range(c.shape[0]):
            for j in range(1,101):
                if np.isnan(c[i,j]):c[i,j]=c[i,j-1]
        m=np.nanmean(c[:,1:],0);yy=m if f==23 else np.maximum(m,1e-20)
        a_.plot(np.arange(1,101),yy,color=col[a],label=a,lw=2 if a=='SH-HS' else 1)
    a_.set_title(name(f));a_.set_xlabel('% of FEs');
    if f<100 and f not in (23,): a_.set_yscale('log')
    elif f==23: pass
    else: a_.set_yscale('log')
ax[0,0].legend(fontsize=7);plt.tight_layout();plt.savefig('conv.png',dpi=300);plt.close()
fig,ax=plt.subplots(2,4,figsize=(16,7))
for a_,f in zip(ax.ravel(),selids):
    a_.boxplot([M[(f,a)] for a in main],tick_labels=main);a_.set_title(name(f));a_.tick_params(axis='x',rotation=60)
    if f<100 and f!=23 and min(min(M[(f,a)]) for a in main)>1e-300: a_.set_yscale('log')
plt.tight_layout();plt.savefig('box.png',dpi=300);plt.close()
