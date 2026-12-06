"""Compare the first four-row target opening against the captured Chevron heads and cache."""
import hashlib
import struct
from pathlib import Path

HEAD_BYTES = 1024
QUERY_BYTES = 4 * 28 * HEAD_BYTES
INDEX_BYTES = 4 * 512 * 4
PLANE_WIDTHS = (512, 512, 8, 8)
SLOTS = 516
RING = SLOTS * sum(PLANE_WIDTHS)
POOL = RING + 32 * 128 * 4
CACHE_BYTES = POOL + 129 * 256
FIELD_SIZES = (QUERY_BYTES, INDEX_BYTES, CACHE_BYTES)


def owned_count(rank, end):
    whole, tail = divmod(end, 2048)
    return whole * 512 + min(512, max(0, tail - rank * 512))


class OwnedSpans:
    def __init__(self, spans):
        self.spans = tuple(spans)

    def compare(self, actual, expected):
        for label, start, length in self.spans:
            got = actual[start:start+length]
            want = expected[start:start+length]
            if got != want:
                i = next(i for i,(a,b) in enumerate(zip(got,want)) if a!=b)
                return f"{label}, byte {i}, expected 0x{want[i]:02x}, got 0x{got[i]:02x}"
        return None


def head_spans(rank):
    for row in range(4):
        offset = row * 28 * HEAD_BYTES
        yield f"row {row} owned Q", offset + rank*6*HEAD_BYTES, 6*HEAD_BYTES
        yield f"row {row} K/V", offset + 24*HEAD_BYTES, 4*HEAD_BYTES


def cache_spans(rank, end):
    count = owned_count(rank, end)
    offset = 0
    for name, width in zip(("K", "V", "K scale", "V scale"), PLANE_WIDTHS):
        if count:
            yield name, offset, count * width
        offset += SLOTS * width
    yield "index ring", RING, POOL - RING
    yield "index pool", POOL, CACHE_BYTES - POOL


def pack_rank(read, rank, length, *, previous=None, width=0):
    from verify_mtp_cache import update_tail

    if (previous is None and width!=0) or (previous is not None and (width not in range(1,5) or len(previous)!=CACHE_BYTES)):
        raise ValueError("Invalid previous sparse cache or accepted width")
    position=length+width
    if struct.unpack("<i",read("position",4))[0]!=position:
        raise ValueError("Sparse head position differs from the accepted opening")
    if struct.unpack("<4i",read("layout",16))[:3]!=(2048,rank*512,512):
        raise ValueError("Unexpected layer-three KV stripe")
    if owned_count(rank,position+4)>SLOTS:
        raise ValueError("Four-row target KV exceeds the private cache")
    heads = bytearray(QUERY_BYTES)
    for i,(_,offset,size) in enumerate(head_spans(rank)):
        field = "q" if i%2==0 else "kv"
        heads[offset:offset+size] = read(f"p0-prepared-{field}-{i//2}",size)

    before = owned_count(rank,position)
    prior_high = owned_count(rank,length if previous is None else length+4)
    after = owned_count(rank,position+4)
    overlap = owned_count(rank,length-4)
    updates = read("p0-kv-out",(after-overlap)*1040)
    cache = bytearray(CACHE_BYTES) if previous is None else bytearray(previous)
    incoming = None if previous is None else read("p0-kv-in",(prior_high-overlap)*1040)
    base = lane = 0
    for field,width in zip(("k","v","ks","vs"),PLANE_WIDTHS):
        if previous is None:
            cache[base:base+before*width] = read("prefix-"+field,before*width)
        else:
            for slot in range(overlap,prior_high):
                offset = base+slot*width
                index = (slot-overlap)*1040+lane
                if incoming[index:index+width]!=cache[offset:offset+width]:
                    raise ValueError("Incoming target KV differs from the preceding private cache")
        for slot in range(overlap,after):
            index = (slot-overlap)*1040+lane
            row = updates[index:index+width]
            offset = base+slot*width
            if slot<before and row!=cache[offset:offset+width]:
                raise ValueError("Target opening overwrote committed KV")
            cache[offset:offset+width] = row
        base += SLOTS*width
        lane += width

    ring = read("p0-tail-out",POOL-RING)
    ring_in = read("p0-tail-in",POOL-RING)
    if previous is not None and ring_in!=previous[RING:POOL]:
        raise ValueError("Incoming target index ring differs from the preceding private cache")
    if ring!=update_tail(ring_in,read("p0-index-projection",4*640*4),position):
        raise ValueError("Target index ring differs from the four projected keys")
    cache[RING:POOL] = ring
    initial = read("pool-in",(prior_high//4)*256)
    if previous is not None and initial!=previous[POOL:POOL+len(initial)]:
        raise ValueError("Incoming target pool differs from the preceding private cache")
    pool = read("pool-out",(after//4)*256)
    stable = before//4*256
    if pool[:stable]!=initial[:stable]:
        raise ValueError("Target opening overwrote a committed index group")
    cache[POOL:POOL+len(pool)] = pool
    return heads,read("index-query",INDEX_BYTES),cache


def install(build,capture,stock,length):
    from verify_mtp_full_scores import source

    path = build/"s2_target_sparse_prepare.ref"
    with path.open("wb") as out:
        for name in ("rank-0","rank-1"):
            hashes = stock["cases"][name]["file_sha256"]
            for rank in range(4):
                def read(field,size):
                    return source(capture/name,hashes,f"s0-r{rank}-qsa3-"+field,size)
                for buf in pack_rank(read,rank,length):
                    out.write(buf)
    return str(path.resolve()),hashlib.sha256(path.read_bytes()).hexdigest()


def references(config):
    data=Path(config["target_sparse_prepare_file"]).read_bytes()
    if len(data)!=8*sum(FIELD_SIZES) or hashlib.sha256(data).hexdigest()!=config["target_sparse_prepare_sha256"]:
        raise ValueError("Invalid target sparse head and KV references")
    length=config["ffn_length"]
    view=memoryview(data)
    offset=0
    for case in range(2):
        for rank in range(4):
            fields=(("owned heads",OwnedSpans(head_spans(rank))),("index query",4),
                    ("private cache",OwnedSpans(cache_spans(rank,length+4))))
            for depth,(size,(name,item)) in enumerate(zip(FIELD_SIZES,fields),155):
                yield (case,length,depth,rank,1,size),"target sparse "+name,item,view[offset:offset+size]
                offset+=size


def gathered_references(config, *, second=False):
    """Each receiver keeps its four local K/V heads and receives six queries from each owner."""
    source,field,tag = (next_references,271,274) if second else (references,155,158)
    prepared = (record for record in source(config) if record[0][2]==field)
    for case in range(2):
        ranks = []
        for rank in range(4):
            descriptor, _, _, raw = next(prepared)
            ranks.append(raw)
        joined = bytearray(QUERY_BYTES)
        for owner, local in enumerate(ranks):
            for _, offset, size in list(head_spans(owner))[::2]:
                joined[offset:offset+size] = local[offset:offset+size]
        for receiver, local in enumerate(ranks):
            for _, offset, size in list(head_spans(receiver))[1::2]:
                joined[offset:offset+size] = local[offset:offset+size]
            yield (case,descriptor[1],tag,receiver,1,QUERY_BYTES),("second target gathered heads" if second else "target gathered heads"),4,bytes(joined)


NEXT_SIZES = (4*4096*4, 4*640*4, *FIELD_SIZES)
NEXT_NAMES = ("QKV projection", "index projection", "owned heads", "index query", "private cache")


def install_next(build, capture, stock, length):
    from verify_mtp_full_scores import source

    packed = bytearray()
    for case in ("rank-0","rank-1"):
        hashes = stock["cases"][case]["file_sha256"]
        def read(key,size):
            return source(capture/case,hashes,key,size)

        width = int.from_bytes(read("s0-r0-accepted",4),"little")+1
        if width not in range(1,5):
            raise ValueError("Invalid accepted row count for the next sparse opening")
        packed.extend(struct.pack("<I",width))
        replicated_index = None
        for rank in range(4):
            if int.from_bytes(read(f"s0-r{rank}-accepted",4),"little")+1!=width:
                raise ValueError("Ranks disagree on accepted rows for the next sparse opening")
            def opening(field,size):
                return read(f"s0-r{rank}-qsa3-"+field,size)
            def second(field,size):
                return read(f"s1-r{rank}-qsa3-"+field,size)
            _,_,cache = pack_rank(opening,rank,length)
            qkv = second("p0-qkv-projection",NEXT_SIZES[0])
            index = second("p0-index-projection",NEXT_SIZES[1])
            if replicated_index is not None and index!=replicated_index:
                raise ValueError("Second sparse index projection differs across ranks")
            replicated_index = index
            packed.extend(qkv)
            packed.extend(index)
            for field in pack_rank(second,rank,length,previous=cache,width=width):
                packed.extend(field)
    path = build/"s2_next_sparse.ref"
    path.write_bytes(packed)
    return dict(next_sparse_file=str(path.resolve()), next_sparse_sha256=hashlib.sha256(packed).hexdigest())


def next_references(config):
    data=Path(config["next_sparse_file"]).read_bytes()
    if len(data)!=2*(4+4*sum(NEXT_SIZES)) or hashlib.sha256(data).hexdigest()!=config["next_sparse_sha256"]:
        raise ValueError("Invalid second target sparse references")
    length=config["ffn_length"]
    view=memoryview(data)
    offset=0
    for case in range(2):
        width,=struct.unpack_from("<I",view,offset)
        offset+=4
        if width not in range(1,5):
            raise ValueError("Invalid accepted row count in second sparse references")
        for rank in range(4):
            items=(4,4,OwnedSpans(head_spans(rank)),4,OwnedSpans(cache_spans(rank,length+width+4)))
            for depth,(name,size,item) in enumerate(zip(NEXT_NAMES,NEXT_SIZES,items),269):
                yield (case,length,depth,rank,1,size),"second target sparse "+name,item,view[offset:offset+size]
                offset+=size
