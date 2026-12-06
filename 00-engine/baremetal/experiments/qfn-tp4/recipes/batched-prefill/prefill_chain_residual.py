"""Install the independently replayed chained LL16 sum and residual samples."""
import hashlib
from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references

FIELDS=((117,"sum",10240,4),(118,"after",40960,4))


EXPERT_FIELDS=((125,"sum",10240,4),(126,"after",40960,4))


def install(build,capture,stock,length,expert=False,*,second=False):
    from check_prefill_chain_residual import validate
    from check_prefill_expert_residual import checked_file
    key="prefill_chain_expert_residual" if expert else "prefill_chain_residual"
    producer,mixer=("experts","ffn") if expert else ("output","mixer")
    fields=EXPERT_FIELDS if expert else FIELDS
    if stock.get(key+"_errors"):
        raise ValueError("Stock chained reduction failed")
    refs=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-"+key.replace("_","-"))
        report=validate(folder,capture/(name+"-prefill-chain-"+producer),capture/(name+"-prefill-chain-"+mixer),
                        state["prefill_chain_"+producer],state["prefill_chain_"+mixer],
                        previous=state["prefill_chain_residual"] if expert else None)
        if state.get(key)!=report or report["rows"][0]["position"]!=length:
            raise ValueError("Changed chained reduction receipt")
        for pos in range(length,length+1+int(second)):
            for rank in range(4):
                for depth,field,size,_ in fields:
                    raw=checked_file(folder,report,f"r{rank}-p{pos}-{field}")
                    refs.extend(HEADER.pack(case,pos,depth,rank,1,size)+raw)
    path=build/("cx_samples.ref" if expert else "cr_samples.ref")
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from chained_rank_references(config,"chain_residual",FIELDS,"chained attention reduction",
                                       config.get("second_chain_residual",False))


def expert_references(config):
    yield from chained_rank_references(config,"chain_expert_residual",EXPERT_FIELDS,"chained expert reduction",
                                       config.get("second_chain_experts",False))


FOUR_ROW_FIELDS = ((197,"attention-sum",4*10240), (198,"ffn-residual",4*40960))


FFN_FIELDS = ((199,"ffn-inject",4*16), (200,"ffn-x",4*5120), (201,"ffn-xh",4*5120))


FOLLOWUP_FIELDS = ((232,"attention-sum",10240), (233,"ffn-residual",40960),
                   (234,"ffn-inject",16), (235,"ffn-x",5120), (236,"ffn-xh",5120))


def install_accepted(build, capture, stock, length, *, ffn=False, followup=False):
    import struct
    from verify_mtp_full_scores import source

    fields = FOLLOWUP_FIELDS if followup else FFN_FIELDS if ffn else FOUR_ROW_FIELDS
    data=bytearray()
    for case in ("rank-0","rank-1"):
        hashes=stock["cases"][case]["file_sha256"]
        for rank in range(4):
            prefix=f"s0-r{rank}-p{int(followup)}-"
            position=length
            if followup:
                accepted,=struct.unpack("<i",source(capture/case,hashes,f"s0-r{rank}-accepted",4))
                if not 0<=accepted<4:
                    raise ValueError("Invalid opening acceptance for the followup residual")
                position+=accepted+1
            if source(capture/case,hashes,prefix+"pos",4)!=struct.pack("<i",position):
                raise ValueError(f"Wrong opening residual position in {case}, rank {rank}")
            for _,field,size in fields:
                data.extend(source(capture/case,hashes,prefix+field,size))
    path=build/("nx_ffn.ref" if followup else "ad_ffn.ref" if ffn else "ad_residual.ref")
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def accepted_references(config, *, ffn=False, followup=False):
    from pathlib import Path

    fields = FOLLOWUP_FIELDS if followup else FFN_FIELDS if ffn else FOUR_ROW_FIELDS
    key = "followup_ffn" if followup else "accepted_ffn" if ffn else "accepted_residual"
    data=Path(config[key+"_file"]).read_bytes()
    if len(data)!=8*sum(size for _,_,size in fields) or hashlib.sha256(data).hexdigest()!=config[key+"_sha256"]:
        raise ValueError(f"Invalid draft reference for {key}")
    view=memoryview(data)
    if followup:
        stride=sum(size for _,_,size in fields)
        offsets={tag:sum(f[2] for f in fields[:i]) for i,(tag,_,_) in enumerate(fields)}
        for case in range(2):
            for phase in (fields[:2],fields[2:]):
                for rank in range(4):
                    for tag,field,size in phase:
                        start=(case*4+rank)*stride+offsets[tag]
                        width=2 if field in ("ffn-x","ffn-xh") else 4
                        yield (case,config["ffn_length"],tag,rank,1,size),"one-row draft "+field,width,view[start:start+size]
        return
    offset=0
    for case in range(2):
        for rank in range(4):
            for tag,field,size in fields:
                width = 2 if field in ("ffn-x","ffn-xh") else 4
                yield (case,config["ffn_length"],tag,rank,1,size),"four-row draft "+field,width,view[offset:offset+size]
                offset+=size


ACCEPTED_EXPERT_FIELDS = ((205, "ordered expert sum", 4*10240, 4),
                          (206, "post-expert residual", 4*40960, 4))


FOLLOWUP_EXPERT_FIELDS = ((240, "following ordered expert sum", 10240, 4),
                          (241, "following post-expert residual", 40960, 4))


def install_accepted_experts(build, capture, stock, length, *, followup=False):
    import struct
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from verify_mtp_full_residual import compile_reducer
    from verify_mtp_full_scores import source
    from verify_mtp_residual import reduce_rows

    rows = 1 if followup else 4
    fields = FOLLOWUP_EXPERT_FIELDS if followup else ACCEPTED_EXPERT_FIELDS
    records = bytearray()
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        reducer = compile_reducer(scratch)
        for case in range(2):
            folder = capture/f"rank-{case}"
            hashes = stock["cases"][folder.name]["file_sha256"]
            def checked_path(rank, field, size):
                name = f"s0-r{rank}-p{int(followup)}-{field}"
                source(folder, hashes, name, size)
                return folder/name

            partials = [checked_path(rank, "expert-part", rows*10240) for rank in range(4)]
            for rank in range(4):
                expected_position = length
                if followup:
                    accepted, = struct.unpack("<i", source(folder,hashes,f"s0-r{rank}-accepted",4))
                    if not 0 <= accepted < 4:
                        raise ValueError("Invalid opening acceptance for the following expert residual")
                    expected_position += accepted + 1
                position = checked_path(rank, "pos", 4).read_bytes()
                if position != struct.pack("<i", expected_position):
                    raise ValueError("Draft expert partials belong to a different token position")
                output = scratch/f"{case}-{rank}"
                reduce_rows(reducer, rows, checked_path(rank, "ffn-residual", rows*40960),
                            checked_path(rank, "ffn-inject", rows*16), partials, output)
                final = checked_path(rank, "final", rows*40960).read_bytes()
                if (output/"residual.f32").read_bytes() != final:
                    raise ValueError(f"Post-expert residual differs for prompt {case}, rank {rank}")
                values = ((output/"sum.f32").read_bytes(), final)
                for (depth, _, size, _), raw in zip(fields, values, strict=True):
                    records.extend(HEADER.pack(case, length, depth, rank, 1, size))
                    records.extend(raw)
    path = build/("nx_expert_residual.ref" if followup else "ad_expert_residual.ref")
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def accepted_expert_references(config):
    yield from chained_rank_references(config, "accepted_expert_residual", ACCEPTED_EXPERT_FIELDS,
                                       "four-row draft expert residual", False)


def followup_expert_references(config):
    yield from chained_rank_references(config, "followup_expert_residual", FOLLOWUP_EXPERT_FIELDS,
                                       "following draft expert residual", False)
