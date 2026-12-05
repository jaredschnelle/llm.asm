"""Replay batched sparse attention with four logical ranks in one GPU context."""
import argparse
import ctypes
import json
from pathlib import Path
import re
import struct

from prompt_schedule_reference import idle, sha
from verify_boundary import Device, U, call


RANKS = range(4)
HEADS, LOCAL, WIDTH = 24, 6, 256
Q_BYTES = (HEADS+4)*WIDTH*4
ATTN_BYTES = HEADS*(WIDTH+2)*4


def plan(rank, stripe=None):
    # Layout of the pinned x86_64 Chevron flash::Plan. The kernels use only
    # scalar fields. The unused std::vector storage stays zero.
    data = bytearray(104)
    struct.pack_into("<2i", data, 0, rank, 4)
    struct.pack_into("<2i", data, 72, rank*LOCAL, (rank+1)*LOCAL)
    struct.pack_into("<3i", data, 88, *(stripe if stripe is not None else (2048, rank*512, 512)))
    return ctypes.create_string_buffer(bytes(data), len(data))


def exchange(device, name, row_width):
    # Two slots, each holding a stripe from each sender. All four pointer
    # sets address one real GPU so the replay can check the reduction arithmetic.
    recv = [device.alloc(f"{name}-recv-{r}", 2*4*512*row_width*4) for r in RANKS]
    flags = [device.alloc(f"{name}-flags-{r}", 16) for r in RANKS]
    records = []
    for r in RANKS:
        controls = [device.alloc(f"{name}-{key}-{r}", n) for key,n in (("seq",4),("done",4),("arrived",16))]
        data = struct.pack("<11Q", *recv, *flags, *controls)
        records.append(ctypes.create_string_buffer(data, len(data)))
    return records


def reset_exchange(device, name):
    for r in RANKS:
        for field,n in (("flags",16),("seq",4),("done",4),("arrived",16)):
            device.put(f"{name}-{field}-{r}", bytes(n))


def check_flags(device, name, rank):
    words = struct.unpack("<4I", device.get(f"{name}-flags-{rank}",16))
    if any(words[r] != 1 for r in RANKS if r != rank):
        raise ValueError(f"{name} rank {rank} incomplete exchange: {words}")


def check(label, actual, expected):
    if len(actual) != len(expected):
        raise ValueError(f"{label}: lengths differ")
    if actual != expected:
        offset = next(i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b)
        raise ValueError(f"{label}: first difference at byte {offset}")


SENDER_STRIDE = 512*LOCAL*(WIDTH+2)*4
COMPACT_ROW = LOCAL*(WIDTH//2+4)*4


def staged_records(device):
    receivers, senders = [], []
    for r in RANKS:
        inbox = device.alloc(f"inbox{r}",4*SENDER_STRIDE)
        outbox = device.alloc(f"outbox{r}",4*512*COMPACT_ROW)
        ctrl = device.alloc(f"ctrl{r}",40)
        for records,bases in ((receivers,[inbox]*4),
                              (senders,[outbox+p*512*COMPACT_ROW-r*SENDER_STRIDE for p in RANKS])):
            record = struct.pack("<11Q",*bases,*([ctrl]*4),ctrl+16,ctrl+20,ctrl+24)
            records.append(ctypes.create_string_buffer(record,len(record)))
    return receivers,senders


def set_staged_control(device, rank, ready=False):
    device.put(f"ctrl{rank}",struct.pack("<10I",*([2 if ready else 0]*4),1,0,0,0,0,0))


def replay(capture, packet, constants, cubin, guest_prep=None, head_copy=None, staged=False):
    fields = json.loads((capture/"sparse-fields.json").read_text())
    schedules = json.loads((capture/"sparse-launches.json").read_text())
    weights = packet.read_bytes()
    if (fields["layer"] != 3 or struct.unpack_from("<8sIIII",weights) != (b"QFNTRNK1",1,3,1,len(weights))
            or any(fields[k]!=schedules[k] for k in ("cli_sha256","library_sha256","launch_sha256"))):
        raise ValueError("layer packet or pinned capture mismatch")
    offset = int(re.search(r"^%define TR_QS_NORM (\d+)$", constants.read_text(),re.M)[1])
    idle()
    call("cuInit",0)
    d = Device("0000:81:00.0")
    d.load(cubin, {"prep":"k_qsa_prepE","qpack":"k_qxlocal16E","attention":"k_qsa_attn_tc2ILi2ELb1E",
                   "send":"k_xsend16E","combine":"k_qsa_comb16E"})
    if guest_prep is not None:
        d.load(guest_prep, {"guest_prep":"bs_prep"})
    if head_copy is not None:
        d.load(head_copy, {"owner_pack":"pack_query_heads","owner_gather":"gather_query_heads"})
        d.alloc("owner-slots",4*512*LOCAL*WIDTH*4)
    call("cuFuncSetAttribute",d.ops["attention"],8,50688)
    d.put("norm",weights[offset:offset+1024])
    if staged:
        qx,ox = staged_records(d)
    else:
        qx = exchange(d,"q",LOCAL*WIDTH)
        ox = exchange(d,"o",LOCAL*(WIDTH+2))
    kvmap = (U*5)()
    for r in RANKS:
        for key,size in (("proj",4096*4),("qb",Q_BYTES),("kc",512),("vc",512),("ks",8),("vs",8),
                         ("attn",ATTN_BYTES),("out",LOCAL*WIDTH*2)):
            d.alloc(f"{key}{r}",512*size+16)
        if guest_prep is not None:
            d.alloc(f"guest-kv{r}",516*(512+512+8+8))
    for case, windows in fields["cases"].items():
        plans = {(p["position"],p["rank"]):p["launches"] for p in schedules["cases"][case] if p["layer"]==3}
        for off in (0,512,1024):
            rows = min(512,1094-off)
            if not staged:
                reset_exchange(d,"q")
                reset_exchange(d,"o")
            d.put("pos",struct.pack("<i",off))
            def data(r,field):
                path = capture/case/f"r{r}-{off}-{field}"
                if sha(path) != windows[str(off)][r]["fields"][field]:
                    raise ValueError(path)
                return path.read_bytes()
            def launch(r,i,op,*args):
                p=plans[off,r][i]
                if p["grid"][2]!=1 or p["block"][1:]!=[1,1]:
                    raise ValueError(f"unsupported stock launch {p}")
                d.kernel(op,tuple(p["grid"][:2]),p["block"][0],*args,shared=p["dynamic_shared"])
            prepared = []
            for r in RANKS:
                d.put(f"proj{r}",data(r,"qkv.f32"))
                launch(r,3,"prep",f"proj{r}",4096,"norm",U(d.mem["norm"]+512),"pos",f"qb{r}",
                       f"kc{r}",f"vc{r}",f"ks{r}",f"vs{r}",plan(r),LOCAL,r*LOCAL,U(0),U(0),U(0),kvmap)
                prepared.append(d.get(f"qb{r}",rows*Q_BYTES))
                if guest_prep is not None:
                    # Match the four live cache regions on the rank owning
                    # these positions, including earlier prompt windows.
                    d.kernel("guest_prep",(LOCAL+4,rows),256,f"proj{r}","norm",f"qb{r}",f"guest-kv{r}",r,off)
                    check(f"{case} {off} rank {r} guest prep",d.get(f"qb{r}",rows*Q_BYTES),prepared[r])
                    valid = max(0,min(512,off+rows-r*512))
                    if valid:
                        for field,size,base in (("kc",512,0),("vc",512,516*512),("ks",8,2*516*512),("vs",8,2*516*512+516*8)):
                            check(f"{case} {off} rank {r} guest {field}",d.get(f"guest-kv{r}",valid*size,base),d.get(f"{field}{r}",valid*size))
                if head_copy is not None:
                    d.kernel("owner_pack",(LOCAL,rows),64,f"qb{r}","owner-slots",r)
            for r in RANKS:
                # Copy the six heads computed by each owner to the equivalent
                # positions on the receiver. Keep that receiver's own K/V rows.
                qb = bytearray(prepared[r])
                for t in range(rows):
                    for owner in RANKS:
                        begin=t*Q_BYTES+owner*LOCAL*WIDTH*4
                        end=begin+LOCAL*WIDTH*4
                        qb[begin:end]=prepared[owner][begin:end]
                check(f"{case} {off} rank {r} gathered Q/K/V",qb,data(r,"prepared.f32"))
                if head_copy is None:
                    d.put(f"qb{r}",bytes(qb))
                else:
                    d.kernel("owner_gather",(HEADS,rows),64,"owner-slots",f"qb{r}")
                    check(f"{case} {off} rank {r} guest query exchange",d.get(f"qb{r}",len(qb)),qb)
                if staged:
                    set_staged_control(d,r)
                launch(r,12,"qpack",f"qb{r}",rows,qx[r],plan(r))
                if staged:
                    flags = struct.pack("<4I",*(0 if rank==r else 2 for rank in RANKS))
                    check("prepared Q flags",d.get(f"ctrl{r}",16),flags)
                else:
                    check_flags(d,"q",r)
                dest=(U*8)(d.mem[f"attn{r}"])
                launch(r,14,"attention",f"qb{r}",f"kc{r}",f"vc{r}",f"ks{r}",f"vs{r}",
                       "pos",dest,plan(r),qx[r],rows,U(0),kvmap)
                check(f"{case} {off} rank {r} attention",d.get(f"attn{r}",rows*ATTN_BYTES),data(r,"attention.f32"))
                if staged:
                    set_staged_control(d,r)
                launch(r,15,"send",f"attn{r}",rows,ox[r],plan(r),0)
            if staged:
                for sender in RANKS:
                    for receiver in RANKS:
                        if sender!=receiver:
                            payload=d.get(f"outbox{sender}",rows*COMPACT_ROW,receiver*512*COMPACT_ROW)
                            d.put(f"inbox{receiver}",payload,sender*SENDER_STRIDE)
            for r in RANKS:
                if staged:
                    set_staged_control(d,r,ready=True)
                else:
                    check_flags(d,"o",r)
                launch(r,17,"combine",f"attn{r}",rows,f"proj{r}",4096,f"out{r}",LOCAL*WIDTH,qx[r] if staged else ox[r],plan(r),LOCAL*WIDTH)
                check(f"{case} {off} rank {r} combined",d.get(f"out{r}",rows*LOCAL*WIDTH*2),data(r,"combined.bf16"))
            print(f"{case} position {off}: {rows} rows, gathered Q/K/V, four local attention outputs and combined rows matched",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("capture","packet","constants","cubin"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--guest-prep",type=Path,help="also replay the standalone guest Q/K/V preparation kernel")
    parser.add_argument("--head-copy",type=Path,help="also run the guest's query packing and gathering kernels")
    parser.add_argument("--staged",action="store_true",help="use the guest's compact sender mailboxes, flags and host transfers")
    args=parser.parse_args()
    replay(args.capture,args.packet,args.constants,args.cubin,args.guest_prep,args.head_copy,args.staged)
