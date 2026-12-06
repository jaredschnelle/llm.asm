"""Bind layer-three live cache snapshots to the independently reconstructed stock prefill."""
import hashlib
import json
from pathlib import Path
import struct

from trace_mtp_steps import FIRST, LIMIT, PROMPT, owned
from verify_mtp_full_scores import source

ROWS=516
WIDTHS=(512,512,8,8)
CACHE=ROWS*sum(WIDTHS)
CASE_NAMES=("rank-0","rank-1")
RECORD_BYTES=4*(6+4)*1024+4*640*4+CACHE
PIN=Path(__file__).resolve().parents[1]/"recipes/mtp/target-sparse-prefix-check.json"


def captured_seeds(trace,cases):
    seeds=bytearray()
    for case in CASE_NAMES:
        hashes=cases[case]["file_sha256"]
        for r in range(4):
            key=f"s0-r{r}-qsa3-"
            plan=struct.unpack("<4i",source(trace/case,hashes,key+"layout",16))
            if plan[:3]!=(2048,512*r,512) or plan[3] not in (0,1):
                raise ValueError("Wrong target cache owner layout")
            count=sum(owned(plan,p) for p in range(PROMPT))
            for name,width in zip(("k","v","ks","vs"),WIDTHS):
                seeds.extend(source(trace/case,hashes,key+"prefix-"+name,count*width))
                seeds.extend(bytes((ROWS-count)*width))
    if hashlib.sha256(seeds).hexdigest()!=json.loads(PIN.read_bytes())["sha256"]:
        raise ValueError("Captured target KV differs from the archived prepared keys and values")
    return seeds


def pack(seeds,trace,cases):
    if len(seeds)!=8*CACHE or hashlib.sha256(seeds).hexdigest()!=json.loads(PIN.read_bytes())["sha256"]:
        raise ValueError("Unexpected target layer-three KV seed")
    if trace and captured_seeds(trace,cases)!=seeds:
        raise ValueError("Target cache seed mismatch")
    refs=bytearray();positions=[]
    for prompt,case in enumerate(CASE_NAMES):
        high=PROMPT
        caches=[bytearray(seeds[i*CACHE:(i+1)*CACHE]) for i in range(prompt*4,prompt*4+4)]
        for step in (0,1):
            if not trace:
                positions.append(0)
                refs.extend(bytes(4*RECORD_BYTES))
                continue
            hashes=cases[case]["file_sha256"]
            p,=struct.unpack("<i",source(trace/case,hashes,f"s{step}-r0-qsa3-position",4))
            if not PROMPT<=p<=high or p+4>LIMIT:raise ValueError("Invalid target cache position")
            high=max(high,p+4);positions.append(p)
            for r,cache in enumerate(caches):
                key=f"s{step}-r{r}-qsa3-"
                def read(field,n):return source(trace/case,hashes,key+field,n)
                if struct.unpack("<i",read("position",4))!=(p,):raise ValueError("Rank position mismatch")
                for t in range(4):
                    refs.extend(read(f"p0-prepared-q-{t}",6*1024))
                    refs.extend(read(f"p0-prepared-kv-{t}",4*1024))
                refs.extend(read("p0-index-projection",4*640*4))
                plan=struct.unpack("<4i",read("layout",16))
                if plan[:3]!=(2048,512*r,512):raise ValueError("Wrong cache stripe")
                indices=[i for i in range(FIRST,high) if owned(plan,i)]
                interleaved=read("p0-kv-out",len(indices)*1040)
                for idx,i in enumerate(indices):
                    slot=(i//2048)*512+i%512
                    offset=idx*1040;base=0
                    for width in WIDTHS:
                        start=base+slot*width
                        row=interleaved[offset:offset+width]
                        if not p<=i<p+4 and row!=cache[start:start+width]:
                            raise ValueError("Unwritten target cache slot changed")
                        cache[start:start+width]=row
                        base+=ROWS*width;offset+=width
                refs.extend(cache)
    return bytes(refs),positions


def forward(fw):
    """Stage the live four-row projection program independently of cache fixtures."""
    build=fw/"build"
    kernels={
        "qsa_w8.sass":"f3e01c3f6bdb2a66873f6c6c3cd8596c305026eb16ce5ef10bb30c79bd252e67",
        "gate.sass":"480a64351c2d018bb5c0c8a5d7d6d9120bbeeb83cdefa147934428fd4c2dcc12",
    }
    for name,digest in kernels.items():
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Unexpected target sparse kernel {name}")
    program=(fw/"drivers/nvidia_ga10x/ga10x_open_sparse.inc").read_bytes()
    if hashlib.sha256(program).hexdigest()!="b5de5308a9cf14e4176dae1f3aec8a230d9493a7bdd55713806c7b029d0feacd":
        raise ValueError("Unexpected four-row sparse projection program")
    code=program.decode().split("    qs_upload HC_W,[qs_mixer]",1)[1].split("    hc_launch qs_prep_code",1)[0]
    code="    qs_upload HC_W,[qs_mixer]"+code
    (fw/"target_sparse_forward.inc").write_text("\n".join(line for line in code.split("\n") if not line.strip().startswith("qs_check ")))


def install(fw,seed_path,trace,cases):
    build=fw/"build"
    if hashlib.sha256((build/"bs_prep.sass").read_bytes()).hexdigest()!="723565522d094b2086dc482629bbb44195fe37d8cf76e09f288e0b3b35cdf3f7":
        raise ValueError("Unexpected target sparse kernel bs_prep.sass")
    forward(fw)
    seeds=seed_path.read_bytes()
    refs,positions=pack(seeds,trace,cases)
    (build/"tq_seeds.bin").write_bytes(seeds)
    (build/"tq_refs.bin").write_bytes(refs)
    (build/"tq_positions.bin").write_bytes(struct.pack("<4I",*positions))
    return dict(reference="matched stock MTP3" if trace else "absent-device control",reference_bytes=len(refs),
                seed_sha256=hashlib.sha256(seeds).hexdigest(),reference_sha256=hashlib.sha256(refs).hexdigest())


def score_record(trace, case, meta, step, rank):

    prefix = f"s{step}-r{rank}-qsa3-"
    def read(field, size):
        return source(trace / case, meta["file_sha256"], prefix + field, size)

    position, = struct.unpack("<i", read("position", 4))
    if position != meta["steps"][step]["position"] or not PROMPT <= position <= LIMIT-4:
        raise ValueError("Target score position differs from the accepted stream")
    splits, partial = read_target_scores(rank, read)
    return position, splits, partial


def read_target_scores(rank, read):
    from verify_mtp_scores import PART

    if struct.unpack("<4i", read("layout", 16))[:3] != (2048, rank*512, 512):
        raise ValueError("Unexpected target score stripe")
    lo, hi, splits, *flags = struct.unpack("<7i", read("p0-score-layout", 28))
    if (lo, hi) != (rank*6, rank*6+6) or flags != [0, 0, 1, 0] or not 1 <= splits <= 8:
        raise ValueError("Unexpected target score layout")
    return splits, read("p0-softmax-part", 4*PART)


def install_scores(build, trace, cases):
    from verify_mtp_dense_scores import tile_bounds
    from verify_mtp_scores import PART

    shapes = bytearray()
    partials = bytearray()
    for case in CASE_NAMES:
        for step in (0, 1):
            for rank in range(4):
                stripe = (2048, rank * 512, 512)
                if trace is None:
                    position, splits = PROMPT + 2 * step, 1
                    partial = bytes(4 * PART)
                else:
                    position, splits, partial = score_record(trace, case, cases[case], step, rank)
                shapes.extend(struct.pack("<4i", splits, *stripe))
                shapes.extend(tile_bounds(stripe, position, 4, splits, ROWS))
                partials.extend(partial)
                partials.extend(bytes([0xa5]) * 16)
    (build / "ts_shapes.bin").write_bytes(shapes)
    (build / "ts_partials.bin").write_bytes(partials)
    return dict(reference="matched stock MTP3" if trace else "absent-device control",
                shape_bytes=len(shapes), partial_bytes=len(partials), local_capacity=ROWS)


def stream_score_policy(shapes):
    """Extract the configured split count and KV stripe for each physical rank."""
    record_bytes=16+512
    if len(shapes)!=16*record_bytes:
        raise ValueError("Expected four openings with four target score shapes each")
    policy=[]
    for slot in range(16):
        rank=slot%4
        entry=struct.unpack_from("<4I",shapes,slot*record_bytes)
        splits,*stripe=entry
        if not 1<=splits<=8 or stripe!=[2048,rank*512,512]:
            raise ValueError("Invalid target score policy")
        if slot<4:
            policy.append(entry)
        elif policy[rank]!=entry:
            raise ValueError("Target score policy changed between openings")
    return b"".join(struct.pack("<4I",*entry) for entry in policy)


def score_inputs(trace, cases):
    packed, positions = pack(captured_seeds(trace, cases), trace, cases)
    for prompt, case in enumerate(CASE_NAMES):
        for step in (0, 1):
            op = 2 * prompt + step
            records = [memoryview(packed)[(op*4+r)*RECORD_BYTES:(op*4+r+1)*RECORD_BYTES] for r in range(4)]
            for rank, record in enumerate(records):
                position, splits, partial = score_record(trace, case, cases[case], step, rank)
                if position != positions[op]:
                    raise ValueError("Score opening differs from the packed KV cache")
                query = bytearray()
                for t in range(4):
                    row = t * 10 * 1024
                    for producer in records:
                        query.extend(producer[row:row+6144])
                    query.extend(record[row+6144:row+10240])
                yield position,rank,splits,bytes(query),bytes(record[-CACHE:]),partial


def replay_scores(dense, inputs, outputs=None):
    from verify_mtp_full_scores import poison_future
    from verify_mtp_scores import PART, QB
    from verify_mtp_cache import equal

    count = 0
    contributions = []
    if outputs is not None and len(outputs)!=4:
        raise ValueError("Expected two target openings for each prompt")
    for pos,rank,splits,query,cache,expected in inputs:
        if rank!=count%4:
            raise ValueError("Target score producers are out of order")
        stripe = (2048, rank*512, 512)
        # Include all 516 physical slots. The last four map into the next period.
        addresses = [(i//512)*2048 + rank*512 + i%512 for i in range(ROWS)]
        full = dense.partial(query,cache,stripe,pos,4,splits)
        equal(full,expected,f"target layer 3 rank {rank} at {pos}")
        for row in range(4):
            masked = poison_future(cache,addresses,pos+row)
            single = dense.partial(query[row*QB:(row+1)*QB],masked,stripe,pos+row,1,splits)
            equal(single,expected[row*PART:(row+1)*PART],f"masked target rank {rank} at {pos+row}")
        if outputs is not None:
            from target_sparse_output import replay_output
            contributions.append(full)
            if rank==3:
                replay_output(dense.d, contributions, outputs[count//4])
                contributions.clear()
        count += 1
    if count != 16:
        raise ValueError("Incomplete target layer-three replay")
    return dict(layer=3,rank_openings=count,masked_rows=4*count,local_capacity=ROWS)
