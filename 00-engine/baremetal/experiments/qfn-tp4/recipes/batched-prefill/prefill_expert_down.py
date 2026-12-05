"""Stage native SM86 down-projection kernels and the stock per-partition comparison."""
import hashlib
import struct

from prefill_attention_combine import HEADER

# The paired Linux reference and this guest use the same Flash cubin.
CUBIN = "221759a4708a8acf34cba3fdcd93ac0b6ea440d93cabab6abbfdb397d69ce603"
SYMBOLS = {
    "aq":"_ZN5flash10k_act_to_qEP6__halfi",
    "dn1":"_ZN5flash10k_moe_dn_qILi1EEEvPKNS_5PfJobEPKiPK6__halfNS_7SlotBufE",
    "dn2":"_ZN5flash10k_moe_dn_qILi2EEEvPKNS_5PfJobEPKiPK6__halfNS_7SlotBufE",
    "sum":"_ZN5flash9k_moe_sumENS_7SlotBufEPKiiS2_Pf",
}


def kernels(build, cubin):
    raw = cubin.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CUBIN:
        raise ValueError("Draft down kernel library differs from matched stock")
    offset, = struct.unpack_from("<Q",raw,40)
    stride,count,strings = struct.unpack_from("<HHH",raw,58)
    headers = [struct.unpack_from("<IIQQQQIIQQ",raw,offset+i*stride) for i in range(count)]
    sections = {}
    for entry in headers:
        start = headers[strings][4]+entry[0]
        sections[raw[start:raw.index(0,start)].decode()] = entry[4:6]
    for name,symbol in SYMBOLS.items():
        offset,size = sections[".text."+symbol]
        (build/f"fd_{name}.sass").write_bytes(raw[offset:offset+size])
        if name in ("dn1","dn2"):
            offset,size = sections[".nv.constant2."+symbol]
            if size != 28:
                raise ValueError("Unexpected slot-down constant bank")
            (build/f"fd_{name}_cb2.bin").write_bytes(raw[offset:offset+size]+bytes(4))


def partition(capture, case, report, jobs, token_table, references):
    import numpy as np
    from check_prefill_expert_partials import SAMPLE
    rank,pos,rows = (jobs[k] for k in ("rank","position","rows"))
    folder = capture/f"rank-{case}-prefill-expert-partials"
    def read(field):
        name = f"r{rank}-p{pos}-{field}"
        data = (folder/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != report["prefill_expert_partials"]["file_sha256"][name]:
            raise ValueError(f"Changed draft expert partial {name}")
        return data

    version,r,t,n,mode,tile,activation = struct.unpack("<7i",read("layout"))
    if ((version,r,t,n)!=(1,rank,pos,rows) or mode not in (1,2,3) or (mode==3)!=jobs["inverse_slots"] or
            (mode==3 and (activation!=rows*22 or tile not in (1,2))) or (mode!=3 and (tile or activation))):
        raise ValueError("Down path differs from the validated stock jobs")
    tokens = np.frombuffer(read("tokens"),"<i4").tolist()
    samples = np.frombuffer(read("samples"),SAMPLE)
    if not tokens or tokens!=sorted(set(tokens)) or tokens[0]<pos or tokens[-1]>=pos+rows:
        raise ValueError("Invalid draft partial sample positions")
    for token,row in zip(tokens,samples,strict=True):
        value = row["partial"].tobytes()
        references.extend(HEADER.pack(case,token,87,rank,1,len(value))+value)
    first = len(token_table)
    token_table.extend(tokens)
    return [mode,tile,activation,len(tokens),first,0], tokens
