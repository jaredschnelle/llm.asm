"""Verify draft cache updates against the four-rank stock capture with one prefix load per request."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from prompt_schedule_reference import idle, sha
from trace_mtp_steps import PROMPT, LIMIT
from verify_mtp_cache import GUARD, QB, RECIPES, equal, norms
from verify_mtp_full_scores import PLANES, phases, verify_trace_binary


def owned_positions(stripe, high):
    period, first, width = stripe
    if not 0 <= first < first+width <= period or not 0 <= high <= LIMIT:
        raise ValueError("Invalid cache stripe or position")
    return [p for p in range(high) if first <= p % period < first+width]


def pad_planes(raw, slots, keep, capacity):
    if not 0 <= keep <= slots <= capacity <= LIMIT or len(raw) != slots*1040:
        raise ValueError("Invalid cache plane lengths")
    data = bytearray()
    start = 0
    for _, width in PLANES:
        data.extend(raw[start:start+keep*width])
        data.extend(b"\xff"*((capacity-keep)*width))
        start += slots*width
    return bytes(data)


def reply_horizon(prompt_length, output_budget):
    if prompt_length < 1 or not 1 <= output_budget <= 512:
        raise ValueError("Unsupported draft request dimensions")
    # Last possible opening with work left: prompt_length + output_budget - 2.
    # Acceptance can advance by four and the two chained calls add two rows.
    return prompt_length + output_budget + 4


def prepare(calls, output_budget=None):
    """Expand compact trace planes to one stable stride per rank for the whole request."""
    if len(calls) != 6 or [m for _,_,m,_ in calls] != [4,1,1,4,1,1] or calls[0][1] != PROMPT:
        raise ValueError("Expected two opening and continuation steps")
    stripes = [entry["stripe"] for entry in calls[0][3]]
    high_water = max(pos+m for _,pos,m,_ in calls)
    if not PROMPT <= high_water <= LIMIT:
        raise ValueError("Captured draft window exceeds the trace bounds")
    horizon = high_water
    if output_budget is not None:
        horizon = reply_horizon(PROMPT, output_budget)
        if high_water > horizon:
            raise ValueError("Captured draft calls exceed the request horizon")
    if len(stripes) != 4 or any(not 0 <= first < first+width <= period
                                for period, first, width in stripes):
        raise ValueError("Invalid draft cache ownership")
    coverage = [[p for p in range(horizon) if first <= p % period < first+width]
                for period, first, width in stripes]
    capacities = [max(1, len(positions)) for positions in coverage]
    if any(cap > LIMIT for cap in capacities):
        raise ValueError("Draft cache exceeds local guest allocation")
    if sorted(p for positions in coverage for p in positions) != list(range(horizon)):
        raise ValueError("Cache ownership must cover every position once")
    high = PROMPT
    seeds = []
    previous = []
    for i,(_,pos,m,ranks) in enumerate(calls):
        if pos < PROMPT or pos > high or len(ranks) != 4:
            raise ValueError("Gap in draft cache history")
        high = max(high,pos+m)
        for rank,(entry,stripe,cap) in enumerate(zip(ranks,stripes,capacities)):
            positions = owned_positions(stripe,high)
            if entry["stripe"] != stripe or entry["positions"] != positions:
                raise ValueError("Rank cache ownership changed")
            n = len(positions)
            raw = entry["cache"]
            if not n:
                equal(raw,b"\xff"*1040,"empty local cache")
            state = pad_planes(raw,max(1,n),n,cap)
            if i == 0:
                seed = pad_planes(raw,max(1,n),len(owned_positions(stripe,PROMPT)),cap)
                seeds.append(seed)
                previous.append(seed)
            first = len(owned_positions(stripe,pos))
            last = len(owned_positions(stripe,pos+m))
            offset = 0
            for name,width in PLANES:
                lo,hi,end = offset+first*width,offset+last*width,offset+cap*width
                equal(state[offset:lo],previous[rank][offset:lo],f"rank {rank} {name} prefix at {pos}")
                equal(state[hi:end],previous[rank][hi:end],f"rank {rank} {name} suffix at {pos}")
                offset = end
            previous[rank] = state
            entry.update(capacity=cap,cache=state)
    return seeds


def capture(args):
    from verify_boundary import Device, call
    digest = sha(args.trace/"manifest.json")
    meta = json.loads((args.trace/"manifest.json").read_bytes())
    verify_trace_binary(args.trace,meta,require_output=True)
    if (meta["environment"] != "stock Linux eager MTP3" or
            [v[-4:] for v in meta["ranks"]] != ["8bb7","8c4c","c77d","d09c"] or
            set(meta["cases"]) != {"rank-0","rank-1"}):
        raise ValueError("Unexpected trace environment or logical rank order")
    pin = json.loads((RECIPES/"mtp/full-cache-kernel.json").read_bytes())
    if sha(args.cubin) != pin["cubin_sha256"]:
        raise ValueError("Unexpected cache update cubin")
    weights = norms(args.model,args.media)
    if meta.get("library_sha256") != "32f03d3f29b273acafa904a7473b4c90a0eab4a35d8ed21dc4444b8ddd5a54ae":
        raise ValueError("Unexpected Chevron reference library")
    schedule = {case:list(phases(args.trace/case,data)) for case,data in meta["cases"].items()}
    seeds = {case:prepare(calls) for case,calls in schedule.items()}
    if args.output.exists():
        raise FileExistsError(args.output)
    idle()
    bdf="0000:81:00.0"
    uuid=subprocess.check_output(["nvidia-smi","-i",bdf,"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    if uuid != meta["ranks"][1]:
        raise ValueError("The reference device does not match the captured 8c4c GPU")
    call("cuInit",0)
    d = Device(bdf)
    d.load(args.cubin,{"update":"mtp_cache_update"})
    d.alloc("norms",len(weights))
    d.put("norms",weights)
    d.alloc("qkv",4*16384)
    d.alloc("queries",4*QB+len(GUARD))
    for rank in range(4):
        d.alloc(f"kv{rank}",max(len(seed[rank]) for seed in seeds.values())+len(GUARD))
    verified = 0
    for case,calls in schedule.items():
        for rank,seed in enumerate(seeds[case]):
            d.put(f"kv{rank}",seed+GUARD)
        for label,pos,m,ranks in calls:
            for rank,entry in enumerate(ranks):
                key = f"kv{rank}"
                d.put("qkv",entry["qkv"])
                d.put("queries",b"\xff"*(4*QB)+GUARD)
                d.kernel("update",(10,m,1),256,"qkv","norms","queries",key,rank,pos,*entry["stripe"],entry["capacity"])
                expected = entry["query"]+b"\xff"*((4-m)*QB)+GUARD
                equal(d.get("queries",len(expected)),expected,f"{case} {label} rank {rank} queries")
                expected = entry["cache"]+GUARD
                equal(d.get(key,len(expected)),expected,f"{case} {label} rank {rank} persistent KV")
                verified += 1
    equal(sha(args.trace/"manifest.json"),digest,"unchanged trace manifest")
    result = dict(execution="CUDA on 8c4c",trace_sha256=digest,cubin_sha256=pin["cubin_sha256"],
                  gpu_uuid=uuid,rank_calls=verified,prefix_uploads=8,physical_uefi_comparison="pending")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path=Path(tmp)/"cache.json"
        path.write_text(json.dumps(result,indent=2)+"\n")
        path.rename(args.output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("trace","cubin","model","media","output"):
        parser.add_argument(name,type=Path)
    capture(parser.parse_args())
