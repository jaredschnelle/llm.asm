"""Compare the guest's dense attention kernels with observed MTP3 partials and output projections."""
import json
import struct

from verify_mtp_cache import GUARD, RECIPES, equal
from verify_mtp_scores import COMBINED, PART, QB, check_output_projection, owner_queries
from prompt_schedule_reference import sha

MAX_ROWS = 4
MAX_SPLITS = 8
WARPS = 4


def tile_bounds(stripe, position, rows, splits, slots):
    period, first, count = stripe
    if not (0 <= first < first+count <= period and 0 <= position and
            1 <= rows <= MAX_ROWS and 1 <= splits <= MAX_SPLITS and slots >= 1):
        raise ValueError("Invalid dense attention geometry")
    table = bytearray(b"\xff"*(MAX_ROWS*MAX_SPLITS*16))
    for t in range(rows):
        periods, tail = divmod(position+t+1, period)
        keys = periods*count + min(count,max(0,tail-first))
        if keys > slots:
            raise ValueError("Causal attention exceeds the captured KV allocation")
        tiles = (keys+15)//16
        for z in range(splits):
            struct.pack_into("<4i",table,(t*MAX_SPLITS+z)*16, keys,
                             z*tiles//splits,(z+1)*tiles//splits,0)
    return bytes(table)


class DenseReplay:
    def __init__(self, device, dense, combine):
        self.d = device
        expected = json.loads((RECIPES/"mtp/full-score-kernels.json").read_bytes())
        if sha(dense)!=expected["cubin_sha256"]:
            raise ValueError("Unexpected dense attention cubin")
        original=json.loads((RECIPES/"mtp/score-check.json").read_bytes())
        if sha(combine)!=original["kernels"]["candidate"]:
            raise ValueError("Unexpected guest attention combine cubin")
        device.load(dense, {n:n for n in expected["kernels"]})
        device.load(combine, {"guest-combine":"qs_combine"})
        self.capacities={"dense-warps":MAX_ROWS*MAX_SPLITS*WARPS*PART,
                         "dense-splits":MAX_ROWS*MAX_SPLITS*PART,"dense-result":MAX_ROWS*PART}
        for key,size in self.capacities.items():
            device.alloc(key,size+len(GUARD))
        device.alloc("bounds",MAX_ROWS*MAX_SPLITS*16)

    def partial(self,query,cache,stripe,pos,m,splits):
        d=self.d
        slots,rem=divmod(len(cache),1040)
        if len(query)!=m*QB or rem:
            raise ValueError("Invalid gathered query or compact KV byte count")
        bounds=tile_bounds(stripe,pos,m,splits,slots)
        d.put("full-q",query);d.put("kv",cache);d.put("bounds",bounds)
        fills={"dense-warps":m*splits*WARPS*PART,"dense-splits":m*splits*PART if splits>1 else 0,
               "dense-result":m*PART}
        for key,capacity in self.capacities.items():
            d.put(key,b"\xa5"*capacity+GUARD)
        d.kernel("mtp_dense_warps",(2,WARPS*splits,m),32,"full-q","kv","dense-warps",slots,"bounds")
        dest="dense-splits" if splits>1 else "dense-result"
        d.kernel("mtp_dense_merge_warps",(24,splits,m),256,"dense-warps",dest)
        if splits>1:
            d.kernel("mtp_dense_merge_splits",(24,m),256,"dense-splits","dense-result",splits)
        for key,used in fills.items():
            free=self.capacities[key]-used
            equal(d.get(key,free+len(GUARD),used),b"\xa5"*free+GUARD,key+" unused rows and guard")
        return d.get("dense-result",m*PART)

    def run_phase(self,pos,m,ranks):
        from verify_mtp_full_scores import poison_future
        d=self.d
        query,_=owner_queries([v["query"] for v in ranks],m)
        d.put("partials",b"\xff"*(4*MAX_ROWS*PART))
        for rank,entry in enumerate(ranks):
            cache=entry["cache"];stripe=entry["stripe"];splits=entry["splits"]
            got=self.partial(query,cache,stripe,pos,m,splits)
            equal(got,entry["partial"],f"dense rank {rank} at {pos}")
            for t in range(m):
                masked=poison_future(cache,entry["positions"],pos+t)
                one=self.partial(query[t*QB:(t+1)*QB],masked,stripe,pos+t,1,splits)
                equal(one,got[t*PART:(t+1)*PART],f"dense masked rank {rank} at {pos+t}")
            d.put("partials",got,rank*MAX_ROWS*PART)
        for rank,entry in enumerate(ranks):
            d.put("proj",entry["qkv"])
            initial=b"\xa5"*(MAX_ROWS*COMBINED)+GUARD
            d.put("out",initial)
            d.kernel("guest-combine",(6,m),256,"partials","proj","out",rank)
            equal(d.get("out",len(initial)),entry["combined"]+initial[m*COMBINED:],f"dense combine rank {rank}")
            check_output_projection(d,rank,m,entry["output"],f"dense W8 rank {rank} at {pos}")
