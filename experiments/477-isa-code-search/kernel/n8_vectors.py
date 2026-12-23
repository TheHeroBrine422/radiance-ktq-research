import numpy as np
def S(u,C,su,sw,A,B,D=0):
    u=np.asarray(u,dtype=np.uint64); t=np.full(u.shape,D,dtype=np.int64)
    for j in range(8):
        a=((u>>np.uint64(4*j))&np.uint64(15)).astype(np.int64); c=C>>4*j&15
        if su: a=np.where(a>7,a-16,a)
        if sw and c>7: c-=16
        t+=a*c
    h=((t&0xFFFFFF)*A+B)&0xFFFFFFFF; return sum((h>>8*k)&255 for k in range(4))
def even(m): return 2*int(round(m/2))
for K,(C,su,sw,A,B,D) in {"3":(0x2ec5c,0,0,0x4a138a,0x556a70a1,0x81a2f1),"4":(0xc2fe1,0,0,0x497fa0,0x499bba37,0x568005),"3b":(0x67504,0,1,0x7c7b9f,0x20302,0x150000)}.items():
    u=np.arange(1<<20); s=S(u,C,su,sw,A,B,D); Bf=(B+A*D)&0xFFFFFFFF; ok=(S(u,C,su,sw,A,Bf,0)==s).all(); b=even(s.mean())
    print(K,"bias",b,"mean %.2f rms %.3f min %d max %d"%(s.mean(),s.std(),s.min()-b,s.max()-b),"folded B %08x equal %s"%(Bf,ok),"distinct",len(np.unique(s)))
    print("   vectors u:S4 "," ".join(f"{x:05x}:{int(S([x],C,su,sw,A,B,D)[0])}" for x in (0,1,0x12345,0xabcde,0x80000,0xfffff)))
u=np.arange(1<<20,dtype=np.uint64); h=((u*np.uint64(0xD0474B)+np.uint64(0x2545F491))&np.uint64(0x3F3F3F3F)); q=sum((h>>np.uint64(8*j))&np.uint64(255) for j in range(4)).astype(float); print("mad L20 rms (its own steps) %.3f, in quarter steps %.3f"%(q.std(),4*q.std()))
