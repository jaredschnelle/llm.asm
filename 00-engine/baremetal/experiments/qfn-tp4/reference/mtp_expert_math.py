"""CPU numerical control for Chevron's short-row W4 gate/up and expert down projection."""
import numpy as np

H, GRP = 2560, 128
PARTS = (0, 327680, 337920, 501760, 506880)


def xh_order(k):
    i = np.arange(k)
    return (i & ~63) | (i & 1) | ((i >> 2) & 14) | ((i & 6) << 3)


def unpack_w4_rows(qbuf, n, k):
    words = np.frombuffer(qbuf, "<u4").reshape(n//16,k//64,8,4,4,1)
    nibble = ((words >> (4*np.arange(8,dtype="<u4"))) & 15).astype(np.int8)
    q = nibble.reshape(n//16,k//64,8,4,4,2,2,2).transpose(0,7,2,1,4,6,3,5)
    return q.reshape(n,k).astype("<f4")-8


def matrix(qbuf, sbuf, n, k):
    scales = np.frombuffer(sbuf,"<f2").reshape(n//16,k//128,16).transpose(0,2,1)
    return unpack_w4_rows(qbuf,n,k), scales.reshape(n,k//128).astype("<f4")*16


def chunks(q,s,xh):
    """Four 16-wide MMA steps per half accumulator, with a float scale for every pair of chunks."""
    n,k=q.shape
    x=xh[:,xh_order(k)].astype("<f4")
    dots=np.einsum("rcsl,tcsl->trcs",q.reshape(n,k//64,4,16),x.reshape(-1,k//64,4,16),optimize=False)
    acc=np.zeros(dots.shape[:3],"<f4")
    for j in range(4):
        acc=(acc+dots[...,j]).astype("<f2").astype("<f4")
    return acc,np.repeat(s,2,axis=1)


def accumulate(out,dots,scales,start,stop):
    for c in range(start,stop):
        out[:]=(out.astype("<f8")+dots[:,:,c].astype("<f8")*scales[:,c]).astype("<f4")


def replay(xh_bytes,weights,groups):
    m=weights.shape[1]
    xh=np.frombuffer(xh_bytes,"<f2").reshape(m,H)
    gu=np.empty((len(groups),m,GRP),"<f2")
    down=[np.zeros((m,H),"<f4") for _ in range(8)]
    seq=np.zeros((m,H),"<f4")
    for j,data in enumerate(groups):
        raw=memoryview(data)
        if len(raw)!=PARTS[-1]:
            raise ValueError("Truncated expert group")
        q,s=matrix(raw[:PARTS[1]],raw[PARTS[1]:PARTS[2]],2*GRP,H)
        dots,scales=chunks(q,s,xh)
        split=np.zeros((4,m,2*GRP),"<f4")
        for w in range(4):
            accumulate(split[w],dots,scales,w*10,w*10+10)
        pair=sum(split[1:],split[0]).reshape(m,16,2,8)
        gate,up=pair[:,:,0,:].reshape(m,GRP),pair[:,:,1,:].reshape(m,GRP)
        with np.errstate(over="ignore"):
            act=(gate/(1+np.exp(-gate)))*up*weights[j,:,None]
        gu[j][:,xh_order(GRP)]=(np.clip(act,-2047,2047)/16).astype("<f2")
        q,s=matrix(raw[PARTS[2]:PARTS[3]],raw[PARTS[3]:],H,GRP)
        dots,scales=chunks(q,s,gu[j])
        warp=((j+1)*8-1)//len(groups)
        accumulate(down[warp],dots,scales,0,2)
        accumulate(seq,dots,scales,0,2)
    return gu, sum(down[1:],down[0]), seq


def errors(actual,predicted):
    a=np.asarray(actual,dtype="<f8")
    b=np.asarray(predicted,dtype="<f8")
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.any(a):
        raise ValueError("Invalid expert reference or output")
    diff=a-b
    return dict(relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(a)),
                max_abs=float(np.abs(diff).max()),peak=float(np.abs(a).max()))
