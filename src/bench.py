import numpy as np
from numba import njit
PI=np.pi
def _mk(seed):
    r=np.random.RandomState(seed);q,_=np.linalg.qr(r.randn(30,30));return r.uniform(-80,80,30),q
_a=_mk(7);_b=_mk(8)
SH=np.array([_a[0],_b[0]]);RT=np.array([_a[1],_b[1]])
SA=np.array([[4,1,8,6,3,2,5,8,6,7],[4,1,8,6,7,9,3,1,2,3.6],[4,1,8,6,3,2,5,8,6,7],[4,1,8,6,7,9,3,1,2,3.6]],dtype=np.float64)
SC=np.array([.1,.2,.2,.4,.4,.6,.3,.7,.5,.5])
FX0=np.array([(-32+16*(i%5)) for i in range(25)],dtype=np.float64)
FX1=np.array([(-32+16*(i//5)) for i in range(25)],dtype=np.float64)
KA=np.array([.1957,.1947,.1735,.16,.0844,.0627,.0456,.0342,.0323,.0235,.0246])
KB=1.0/np.array([.25,.5,1,2,4,6,8,10,12,14,16])
H3A=np.array([[3,10,30],[.1,10,35],[3,10,30],[.1,10,35]]);H3C=np.array([1,1.2,3,3.2])
H3P=np.array([[.3689,.117,.2673],[.4699,.4387,.747],[.1091,.8732,.5547],[.03815,.5743,.8828]])
H6A=np.array([[10,3,17,3.5,1.7,8],[.05,10,17,.1,8,14],[3,3.5,1.7,10,17,8],[17,8,.05,10,.1,14]])
H6P=np.array([[.1312,.1696,.5569,.0124,.8283,.5886],[.2329,.4135,.8307,.3736,.1004,.9991],[.2348,.1451,.3522,.2883,.3047,.6650],[.4047,.8828,.8732,.5743,.1091,.0381]])
@njit
def u(x,a,k,m):
    if x>a: return k*(x-a)**m
    if x<-a: return k*(-x-a)**m
    return 0.0
@njit
def shek(x,m):
    s=0.0
    for i in range(m):
        d=0.0
        for j in range(4): d+=(x[j]-SA[j,i])**2
        s-=1.0/(d+SC[i])
    return s
@njit(error_model='numpy')
def feval(fid,x):
    D=x.shape[0]
    if fid==1: return np.sum(x*x)
    if fid==2: return np.sum(np.abs(x))+np.prod(np.abs(x))
    if fid==3:
        s=0.0;c=0.0
        for i in range(D):
            c+=x[i];s+=c*c
        return s
    if fid==4: return np.max(np.abs(x))
    if fid==5:
        s=0.0
        for i in range(D-1): s+=100*(x[i+1]-x[i]**2)**2+(x[i]-1)**2
        return s
    if fid==6: return np.sum(np.floor(x+0.5)**2)
    if fid==7:
        s=0.0
        for i in range(D): s+=(i+1)*x[i]**4
        return s+np.random.rand()
    if fid==8: return -np.sum(x*np.sin(np.sqrt(np.abs(x))))
    if fid==9: return np.sum(x*x-10*np.cos(2*PI*x)+10)
    if fid==10: return -20*np.exp(-0.2*np.sqrt(np.sum(x*x)/D))-np.exp(np.sum(np.cos(2*PI*x))/D)+20+np.e
    if fid==11:
        p=1.0
        for i in range(D): p*=np.cos(x[i]/np.sqrt(i+1.0))
        return np.sum(x*x)/4000-p+1
    if fid==12:
        y=1+(x+1)/4
        s=10*np.sin(PI*y[0])**2
        for i in range(D-1): s+=(y[i]-1)**2*(1+10*np.sin(PI*y[i+1])**2)
        s+=(y[D-1]-1)**2
        s*=PI/D
        for i in range(D): s+=u(x[i],10,100,4)
        return s
    if fid==13:
        s=np.sin(3*PI*x[0])**2
        for i in range(D-1): s+=(x[i]-1)**2*(1+np.sin(3*PI*x[i]+PI)**2)
        s+=(x[D-1]-1)**2*(1+np.sin(2*PI*x[D-1])**2)
        s*=0.1
        for i in range(D): s+=u(x[i],5,100,4)
        return s
    if fid==14:
        s=1/500.0
        for j in range(25):
            s+=1.0/(j+1+(x[0]-FX0[j])**6+(x[1]-FX1[j])**6)
        return 1.0/s
    if fid==15:
        s=0.0
        for i in range(11):
            b=KB[i]
            s+=(KA[i]-x[0]*(b*b+b*x[1])/(b*b+b*x[2]+x[3]))**2
        return s
    if fid==16: return 4*x[0]**2-2.1*x[0]**4+x[0]**6/3+x[0]*x[1]-4*x[1]**2+4*x[1]**4
    if fid==17: return (x[1]-5.1/(4*PI**2)*x[0]**2+5/PI*x[0]-6)**2+10*(1-1/(8*PI))*np.cos(x[0])+10
    if fid==18:
        a=1+(x[0]+x[1]+1)**2*(19-14*x[0]+3*x[0]**2-14*x[1]+6*x[0]*x[1]+3*x[1]**2)
        b=30+(2*x[0]-3*x[1])**2*(18-32*x[0]+12*x[0]**2+48*x[1]-36*x[0]*x[1]+27*x[1]**2)
        return a*b
    if fid==19:
        s=0.0
        for i in range(4):
            e=0.0
            for j in range(3): e+=H3A[i,j]*(x[j]-H3P[i,j])**2
            s-=H3C[i]*np.exp(-e)
        return s
    if fid==20:
        s=0.0
        for i in range(4):
            e=0.0
            for j in range(6): e+=H6A[i,j]*(x[j]-H6P[i,j])**2
            s-=H3C[i]*np.exp(-e)
        return s
    if fid==21: return shek(x,5)
    if fid==22: return shek(x,7)
    if fid==23: return shek(x,10)
    if fid>=201:
        st=0 if fid<210 else 1;t=fid%10
        z=np.dot(RT[st],x-SH[st]);n=z.shape[0]
        if t==1:
            s=0.0
            for i in range(n): s+=1e6**(i/(n-1.0))*z[i]*z[i]
            return s
        if t==2:
            zz=z*0.0512;return np.sum(zz*zz-10*np.cos(2*PI*zz)+10)
        if t==3:
            zz=z*0.32;return -20*np.exp(-0.2*np.sqrt(np.sum(zz*zz)/n))-np.exp(np.sum(np.cos(2*PI*zz))/n)+20+np.e
        zz=z*0.02048+1;s=0.0
        for i in range(n-1): s+=100*(zz[i+1]-zz[i]**2)**2+(zz[i]-1)**2
        return s
    # engineering (static penalty)
    if fid==101:
        d=x[0];Dm=x[1];N=x[2]
        f=(N+2)*Dm*d*d
        g0=1-Dm**3*N/(71785*d**4)
        g1=(4*Dm*Dm-d*Dm)/(12566*(Dm*d**3-d**4))+1/(5108*d*d)-1
        g2=1-140.45*d/(Dm*Dm*N)
        g3=(Dm+d)/1.5-1
        return f+1e7*(max(0.,g0)**2+max(0.,g1)**2+max(0.,g2)**2+max(0.,g3)**2)
    if fid==102:
        Ts=x[0];Th=x[1];R=x[2];L=x[3]
        f=0.6224*Ts*R*L+1.7781*Th*R*R+3.1661*Ts*Ts*L+19.84*Ts*Ts*R
        g=np.array([-Ts+0.0193*R,-Th+0.00954*R,-PI*R*R*L-4/3*PI*R**3+1296000,L-240])
        p=0.0
        for k in range(4): p+=max(0.,g[k])**2
        return f+1e7*p
    if fid==103:
        h=x[0];l=x[1];t=x[2];b=x[3]
        P=6000.;Lb=14.;E=30e6;G=12e6
        f=1.10471*h*h*l+0.04811*t*b*(14+l)
        M=P*(Lb+l/2);R=np.sqrt(l*l/4+((h+t)/2)**2)
        J=2*np.sqrt(2.)*h*l*(l*l/12+((h+t)/2)**2)
        t1=P/(np.sqrt(2.)*h*l);t2=M*R/J
        tau=np.sqrt(t1*t1+2*t1*t2*l/(2*R)+t2*t2)
        sig=6*P*Lb/(b*t*t);dl=4*P*Lb**3/(E*t**3*b)
        Pc=4.013*E*np.sqrt(t*t*b**6/36)/Lb**2*(1-t/(2*Lb)*np.sqrt(E/(4*G)))
        g=np.array([tau-13600,sig-30000,h-b,0.10471*h*h+0.04811*t*b*(14+l)-5,0.125-h,dl-0.25,P-Pc])
        p=0.0
        for k in range(7): p+=max(0.,g[k])**2
        return f+1e7*p
    return 0.0
def info(fid):
    r1=lambda D,l,h:(D,np.full(D,l,float),np.full(D,h,float))
    if fid in (1,3,4,6): return r1(30,-100,100)
    if fid==2: return r1(30,-10,10)
    if fid==5: return r1(30,-30,30)
    if fid==7: return r1(30,-1.28,1.28)
    if fid==8: return r1(30,-500,500)
    if fid==9: return r1(30,-5.12,5.12)
    if fid==10: return r1(30,-32,32)
    if fid==11: return r1(30,-600,600)
    if fid in (12,13): return r1(30,-50,50)
    if fid==14: return r1(2,-65.536,65.536)
    if fid==15: return r1(4,-5,5)
    if fid==16: return r1(2,-5,5)
    if fid==17: return 2,np.array([-5.,0.]),np.array([10.,15.])
    if fid==18: return r1(2,-2,2)
    if fid==19: return r1(3,0,1)
    if fid==20: return r1(6,0,1)
    if fid in (21,22,23): return r1(4,0,10)
    if fid>=201: return r1(30,-100,100)
    if fid==101: return 3,np.array([.05,.25,2.]),np.array([2.,1.3,15.])
    if fid==102: return 4,np.array([.0625,.0625,10.,10.]),np.array([99.,99.,200.,200.])
    if fid==103: return 4,np.array([.1,.1,.1,.1]),np.array([2.,10.,10.,2.])
FSTAR={1:0,2:0,3:0,4:0,5:0,6:0,7:0,8:-12569.487,9:0,10:0,11:0,12:0,13:0,14:0.998004,15:0.0003075,16:-1.0316285,17:0.397887,18:3,19:-3.86278,20:-3.32237,21:-10.1532,22:-10.4029,23:-10.5364,101:0.012665,102:6059.7143,103:1.724852}

for _f in (201,202,203,204,211,212,213,214): FSTAR[_f]=0
