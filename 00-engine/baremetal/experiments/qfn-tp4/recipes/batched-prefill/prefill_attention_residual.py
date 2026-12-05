"""Stage draft attention reduction spans and the stock post-update endpoints."""
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from prefill_attention_combine import HEADER, _references

HIDDEN_BYTES = 2560 * 4
RESIDUAL_BYTES = 4 * HIDDEN_BYTES
WINDOW = 512
DMA_ROWS = 256


def owner_spans(unit, rank):
    pos, rows = unit["position"], unit["rows"]
    if unit["own_rows"]:
        return pos + rows*rank//4, pos + rows*(rank+1)//4
    return pos, pos+rows


def reduction_plan(case, length, units, mixer_tiles):
    # Only the producing mixer rank has a defined residual and injection for
    # an owned token. The full projection on every rank covers the whole window.
    coverage = [[None]*length for _ in range(4)]
    for tile in mixer_tiles:
        rank, pos, n = (tile[key] for key in ("rank","position","rows"))
        if (rank not in range(4) or pos<0 or n<=0 or pos+n>length or "inj" not in tile["fields"]
                or tile["scope"] not in ("owned","replicated") or any(coverage[rank][pos:pos+n])):
            raise ValueError(f"Missing injection or invalid draft mixer extent at rank {rank}, row {pos}")
        coverage[rank][pos:pos+n] = [tile["scope"]]*n
    consumed = 0
    plan = []
    for unit in units:
        rows = unit["rows"]
        if unit["position"]!=consumed or rows<12 or rows>length-consumed:
            raise ValueError("Invalid fused collective extent")
        scope = "owned" if unit["own_rows"] else "replicated"
        for rank in range(4):
            first, stop = owner_spans(unit,rank)
            if coverage[rank][first:stop] != [scope]*(stop-first):
                raise ValueError(f"Collective and draft mixer ownership differ on rank {rank} at {first}")
            coverage[rank][first:stop] = [None]*(stop-first)
            while first<stop:
                window = first//WINDOW*WINDOW
                n = min(stop-first, window+WINDOW-first, DMA_ROWS)
                plan.append((case,window,rank,first-window,n))
                first += n
        consumed += rows
    if consumed!=length or any(any(rank) for rank in coverage):
        raise ValueError("Incomplete collective and mixer coverage")
    return sorted(plan)


def check_inputs(capture, case_name, report, folder, unit, rank):
    # The collector and mixer take independent stream snapshots of the same
    # tensors. Check every endpoint they have in common before staging a guest.
    first, stop = owner_spans(unit,rank)
    endpoints = (first,stop-1)
    prefix = f"r{rank}-p{unit['position']}-"
    for field, stage, directory, source, width in (
            ("before","prefill_projections","-projections","combined",RESIDUAL_BYTES),
            ("inject","prefill_mixer","-mixer","inj",16)):
        raw = (folder/(prefix+field)).read_bytes()
        matched = set()
        for tile in report[stage]["tiles"]:
            pos, rows = tile["position"], tile["rows"]
            if tile["rank"]!=rank or pos>=stop or pos+rows<=first:
                continue
            key = f"r{rank}-p{pos}-{source}"
            anchor = (capture/(case_name+directory)/key).read_bytes()
            if hashlib.sha256(anchor).hexdigest()!=report[stage]["file_sha256"][key]:
                raise ValueError(f"Changed stock {source} producer at {key}")
            for row, token in enumerate(sorted({pos,pos+rows-1})):
                if token in endpoints:
                    i=endpoints.index(token)
                    if raw[i*width:(i+1)*width]!=anchor[row*width:(row+1)*width]:
                        raise ValueError(f"Stock {field} disagrees with {source} at rank {rank}, token {token}")
                    matched.add(token)
        if matched!=set(endpoints):
            raise ValueError(f"Stock {field} endpoints lack a matching producer on rank {rank}")


def install(build, capture, stock, length):
    from check_prefill_attention_residual import compile_reducer, validate

    if stock.get("prefill_attention_residual_errors"):
        raise ValueError("Stock draft collective capture failed")
    reads, refs, plan = bytearray(), bytearray(), []
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        reducer = compile_reducer(scratch)
        for case in range(2):
            name = f"rank-{case}"
            report = stock["cases"][name]
            folder = capture/(name+"-prefill-attention-residual")
            verified = validate(folder, capture/(name+"-prefill-attention-output"),
                                report["prefill_attention_output"], length, reducer, scratch)
            if verified != report.get("prefill_attention_residual"):
                raise ValueError(f"Changed stock draft residual receipt for {name}")
            plan.extend(reduction_plan(case,length,verified["units"], report["prefill_mixer"]["tiles"]))
            samples = []
            for unit in verified["units"]:
                for rank in range(4):
                    check_inputs(capture,name,report,folder,unit,rank)
                    first, stop = owner_spans(unit,rank)
                    key = f"r{rank}-p{unit['position']}-after"
                    raw = (folder/key).read_bytes()
                    if hashlib.sha256(raw).hexdigest()!=verified["file_sha256"][key]:
                        raise ValueError(f"Changed stock post-update residual: {key}")
                    for i, token in enumerate(sorted({first,stop-1})):
                        window = token//WINDOW*WINDOW
                        descriptor = (case,window,rank,token,72,RESIDUAL_BYTES,(token-window)*RESIDUAL_BYTES)
                        samples.append((descriptor,raw[i*RESIDUAL_BYTES:(i+1)*RESIDUAL_BYTES]))
            for descriptor, data in sorted(samples):
                _, _, rank, token, depth, size, _ = descriptor
                reads.extend(struct.pack("<7I", *descriptor))
                refs.extend(HEADER.pack(case,token,depth,rank,1,size)+data)
    (build/"pr_plan.bin").write_bytes(b"".join(struct.pack("<5I",*span) for span in plan))
    (build/"pr_reads.bin").write_bytes(reads)
    path = build/"pr_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def references(config):
    yield from _references(config,"attention_residual",72,RESIDUAL_BYTES,"draft attention residual",4)
