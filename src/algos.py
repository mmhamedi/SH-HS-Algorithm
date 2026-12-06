import numpy as np
from numba import njit
from bench import feval
HMS=30
@njit
def levy():
    # Mantegna, beta=1.5
    return np.random.randn()*0.6966/abs(np.random.randn())**(1/1.5)
@njit
def hs_run(fid,D,lb,ub,maxfes,seed,mode,adapt,spread,gbest,lev,rs,dif,lsf):
    np.random.seed(seed)
    rng=ub-lb
    HM=np.empty((HMS,D));F=np.empty(HMS)
    for i in range(HMS):
        HM[i]=lb+np.random.rand(D)*rng;F[i]=feval(fid,HM[i])
    fes=HMS;conv=np.full(101,np.nan)
    ib=np.argmin(F);iw=np.argmax(F)
    MH=0.9;MP=0.5;MS=0.5;MF=0.3;MS2=0.3
    spf=np.zeros(HMS);ss2=np.zeros(HMS);sfu=np.zeros(HMS)
    sh=np.zeros(HMS);sp=np.zeros(HMS);ss=np.zeros(HMS);sw=np.zeros(HMS);cnt=0
    sd=np.zeros(D);k=0
    gb=np.inf;prev=np.inf;stag=0;gbx=np.zeros(D);maxm=int(maxfes*(1-lsf))
    x=np.empty(D)
    while fes<maxm:
        t=fes/maxm
        if k%HMS==0:
            if rs>0:
                cur=F[ib]
                if prev-cur<=1e-6*abs(prev): stag+=1
                else: stag=0
                prev=cur
                if stag>=rs and maxfes-fes>1500:
                    if cur<gb:
                        gb=cur;gbx=HM[ib].copy()
                    for i in range(HMS):
                        HM[i]=lb+np.random.rand(D)*rng;F[i]=feval(fid,HM[i])
                    fes+=HMS;ib=np.argmin(F);iw=np.argmax(F)
                    MH=0.9;MP=0.5;MS=0.5;MF=0.3;MS2=0.3;cnt=0;stag=0;prev=np.inf
            for j in range(D):
                m=0.0
                for i in range(HMS): m+=HM[i,j]
                m/=HMS;v=0.0
                for i in range(HMS): v+=(HM[i,j]-m)**2
                sd[j]=np.sqrt(v/HMS)
            if adapt and cnt>0:
                sw_=0.0;nh=0.0;dh=0.0;np_=0.0;dp=0.0;ns=0.0;ds=0.0
                for c in range(cnt):
                    w=sw[c];sw_+=w
                    nh+=w*sh[c]**2;dh+=w*sh[c]
                    np_+=w*sp[c]**2;dp+=w*sp[c]
                    ns+=w*ss[c]**2;ds+=w*ss[c]
                if sw_>0:
                    MH=0.9*MH+0.1*nh/dh;MP=0.9*MP+0.1*np_/dp;MS=0.9*MS+0.1*ns/ds
                    if dif==4:
                        nf=0.0;df=0.0;n2=0.0;d2=0.0
                        for c in range(cnt):
                            w=sw[c];nf+=w*spf[c]**2;df+=w*spf[c]
                            if sfu[c]>0.5:
                                n2+=w*ss2[c]**2;d2+=w*ss2[c]
                        MF=0.9*MF+0.1*nf/df
                        if d2>0: MS2=0.9*MS2+0.1*n2/d2
            cnt=0
        k+=1
        bwmax=0.05;bwmin=1e-4
        if mode==0:
            hmcr=0.9;par=0.3;s=0.0
        elif mode==1 or mode==2:
            hmcr=0.95 if mode==1 else 0.9;par=0.01+0.98*t;s=bwmax*np.exp(np.log(bwmin/bwmax)*t)
        else:
            if adapt:
                hmcr=min(1.0,max(0.5,MH+0.1*np.random.randn()))
                par=min(1.0,max(0.01,MP+0.1*np.tan(np.pi*(np.random.rand()-0.5))))
                s=min(1.5,max(0.05,MS+0.1*np.tan(np.pi*(np.random.rand()-0.5))))
                if dif==4:
                    pf=min(0.95,max(0.05,MF+0.1*np.random.randn()))
                    s2=min(1.5,max(0.02,MS2+0.1*np.tan(np.pi*(np.random.rand()-0.5))))
                    full=np.random.rand()<pf
            else:
                hmcr=0.95;par=0.01+0.98*t;s=0.5
        r2=int(np.random.rand()*HMS);r3=int(np.random.rand()*HMS)
        full=(dif==2 and np.random.rand()<0.5) or (dif==3 and np.random.rand()<0.25)
        pf=0.3;s2=0.3
        for j in range(D):
            if full: xj=HM[ib,j]+(s2 if dif==4 else s)*sd[j]*np.random.randn()
            elif np.random.rand()<hmcr:
                xj=HM[int(np.random.rand()*HMS),j]
                if np.random.rand()<par:
                    if mode==0: xj+= (2*np.random.rand()-1)*0.01*rng[j]
                    elif mode==1: xj+=(2*np.random.rand()-1)*s*rng[j]
                    elif mode==2: xj=HM[ib,int(np.random.rand()*D)]
                    else:
                        if spread: bw=s*sd[j]
                        else: bw=bwmax*np.exp(np.log(bwmin/bwmax)*t)*rng[j]
                        if dif==1:
                            base=HM[ib,j] if (gbest and np.random.rand()<0.5) else xj
                            xj=base+s*(HM[r2,j]-HM[r3,j])
                        elif gbest and np.random.rand()<0.5: xj=HM[ib,j]+bw*np.random.randn()
                        else: xj=xj+bw*np.random.randn()
                if mode==3 and lev and np.random.rand()<0.02:
                    xj=HM[ib,j]+0.01*rng[j]*levy()
            else:
                xj=lb[j]+np.random.rand()*rng[j]
            x[j]=min(ub[j],max(lb[j],xj))
        fn=feval(fid,x);fes+=1
        if fn<F[iw]:
            if mode==3 and cnt<HMS:
                sh[cnt]=hmcr;sp[cnt]=par;ss[cnt]=s;sw[cnt]=F[iw]-fn;spf[cnt]=pf;ss2[cnt]=s2;sfu[cnt]=1.0 if full else 0.0;cnt+=1
            HM[iw]=x;F[iw]=fn
            ib=np.argmin(F);iw=np.argmax(F)
        conv[min(100,int(fes*100/maxfes))]=min(gb,F[ib])
    bx=HM[ib].copy();bf=F[ib]
    if gb<bf:
        bx=gbx.copy();bf=gb
    if lsf>0:
        m=np.mean(sd)
        sig=m if m>0 else 1e-3
        sc=np.ones(D)
        if m>0: sc=sd/m
        while fes<maxfes:
            y=np.empty(D)
            for j in range(D): y[j]=min(ub[j],max(lb[j],bx[j]+sig*sc[j]*np.random.randn()))
            fn=feval(fid,y);fes+=1
            if fn<bf:
                bf=fn;bx=y;sig*=1.22
            else: sig*=0.95
            conv[min(100,int(fes*100/maxfes))]=bf
    return bf,conv
@njit
def pso_run(fid,D,lb,ub,maxfes,seed):
    np.random.seed(seed);N=30;rng=ub-lb
    X=np.empty((N,D));V=np.zeros((N,D));F=np.empty(N)
    for i in range(N):
        X[i]=lb+np.random.rand(D)*rng;F[i]=feval(fid,X[i])
    P=X.copy();PF=F.copy();ig=np.argmin(PF);G=P[ig].copy();GF=PF[ig]
    fes=N;T=maxfes//N;conv=np.full(101,np.nan)
    for t in range(1,T):
        w=0.9-0.5*t/T
        for i in range(N):
            for j in range(D):
                V[i,j]=w*V[i,j]+2*np.random.rand()*(P[i,j]-X[i,j])+2*np.random.rand()*(G[j]-X[i,j])
                V[i,j]=min(0.2*rng[j],max(-0.2*rng[j],V[i,j]))
                X[i,j]=min(ub[j],max(lb[j],X[i,j]+V[i,j]))
            f=feval(fid,X[i]);fes+=1
            if f<PF[i]:
                PF[i]=f;P[i]=X[i]
                if f<GF: GF=f;G=X[i].copy()
        conv[int(fes*100/maxfes)]=GF
    return GF,conv
@njit
def gwo_run(fid,D,lb,ub,maxfes,seed):
    np.random.seed(seed);N=30;rng=ub-lb
    X=np.empty((N,D));F=np.empty(N)
    for i in range(N):
        X[i]=lb+np.random.rand(D)*rng;F[i]=feval(fid,X[i])
    fes=N;T=maxfes//N;conv=np.full(101,np.nan);bf=np.min(F)
    for t in range(1,T):
        o=np.argsort(F);L=np.empty((3,D))
        for q in range(3): L[q]=X[o[q]]
        a=2-2*t/T
        for i in range(N):
            for j in range(D):
                s=0.0
                for q in range(3):
                    A=2*a*np.random.rand()-a;C=2*np.random.rand()
                    s+=L[q,j]-A*abs(C*L[q,j]-X[i,j])
                X[i,j]=min(ub[j],max(lb[j],s/3))
            F[i]=feval(fid,X[i]);fes+=1
            if F[i]<bf: bf=F[i]
        conv[int(fes*100/maxfes)]=bf
    return bf,conv
@njit
def woa_run(fid,D,lb,ub,maxfes,seed):
    np.random.seed(seed);N=30;rng=ub-lb
    X=np.empty((N,D));F=np.empty(N)
    for i in range(N):
        X[i]=lb+np.random.rand(D)*rng;F[i]=feval(fid,X[i])
    ib=np.argmin(F);B=X[ib].copy();bf=F[ib]
    fes=N;T=maxfes//N;conv=np.full(101,np.nan)
    for t in range(1,T):
        a=2-2*t/T;a2=-1-t/T
        for i in range(N):
            r1=np.random.rand();r2=np.random.rand()
            A=2*a*r1-a;C=2*r2;p=np.random.rand();l=(a2-1)*np.random.rand()+1
            xr=X[int(np.random.rand()*N)].copy()
            for j in range(D):
                if p<0.5:
                    if abs(A)>=1: v=xr[j]-A*abs(C*xr[j]-X[i,j])
                    else: v=B[j]-A*abs(C*B[j]-X[i,j])
                else:
                    v=abs(B[j]-X[i,j])*np.exp(l)*np.cos(2*np.pi*l)+B[j]
                X[i,j]=min(ub[j],max(lb[j],v))
            F[i]=feval(fid,X[i]);fes+=1
            if F[i]<bf: bf=F[i];B=X[i].copy()
        conv[int(fes*100/maxfes)]=bf
    return bf,conv
