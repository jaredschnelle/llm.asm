"""Stage the balanced four-rank draft head and its stock endpoint observations."""
import hashlib
import json
import math
from pathlib import Path
import shlex
import struct

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

FIELDS = [(92,"logits",65536,4),(93,"pair",8,4),(94,"gathered",32,4),(95,"id",4,4)]
GEMV = "f3e01c3f6bdb2a66873f6c6c3cd8596c305026eb16ce5ef10bb30c79bd252e67"
ARGMAX = {"head_local.sass":"7da858cdbd82c97cfeb56bab0cb566f24669f47df82314e9b1b60ec5eba330fb",
          "head_final.sass":"77a850da255eafd4f963f55918ac28bc1ee2d797ebc2781388936d6ed33127fe"}


def extent_rows(path):
    return [shlex.split(line) for line in path.read_text().splitlines() if line.startswith("RW ")]


def stage_disk(parent, source, dest):
    prior = extent_rows(parent/"deltanet.vmdk")
    descriptor = source/"draft.vmdk"
    rows = extent_rows(descriptor)
    if rows[:-1] != prior or rows[-1][2:] != ["FLAT","draft-weights.bin","0"]:
        raise ValueError("Draft disk must extend the existing guest expert disk")
    dest.mkdir()
    for name in sorted({row[3] for row in prior}):
        if not (parent/name).samefile(source/name):
            raise ValueError(f"Different backing file for guest extent {name}")
        (dest/name).symlink_to((parent/name).resolve(strict=True))
    name = rows[-1][3]
    backing = source/name
    if backing.stat().st_size < int(rows[-1][1])*512:
        raise ValueError("Truncated draft weight extent")
    (dest/name).symlink_to(backing.resolve(strict=True))
    (dest/"deltanet.vmdk").write_bytes(descriptor.read_bytes())
    return tuple(sum(int(row[1]) for row in table) for table in (prior,rows))


def install(build,capture,stock,source,gemv,length):
    from verify_mtp_head import shards
    from check_prefill_expert_residual import checked_file

    code = gemv.read_bytes()
    if hashlib.sha256(code).hexdigest() != GEMV:
        raise ValueError("Unexpected balanced W8 GEMV kernel")
    (build/"zh_gemv.sass").write_bytes(code)
    for name,pin in ARGMAX.items():
        if hashlib.sha256((build/name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"Unexpected argmax kernel {name}")
    layout = json.loads((source/"draft-layout.json").read_bytes())["fields"]
    extents = bytearray()
    for rank,(weight,mapping) in enumerate(shards(source)):
        prefix = f"MTP-r{rank}-head"
        w = layout[prefix+".w8"]["sector"]
        m = layout[prefix+"-map.bin"]["sector"]
        if (len(weight),len(mapping)) != (42598400,65536) or m != w+len(weight)//512:
            raise ValueError(f"Invalid contiguous head shard on rank {rank}")
        extents.extend(struct.pack("<4I",w,len(weight),m,len(mapping)))
    (build/"zh_extents.bin").write_bytes(extents)
    packed = bytearray()
    for case in range(2):
        name = f"rank-{case}"
        state = stock["cases"][name]
        folder = capture/(name+"-prefill-final-head")
        token = state["prefill_draft_carry"]["token"]
        if token != length-1:
            raise ValueError("Unexpected final head position")
        # The preceding mixer verifies this receipt against the captured stock head.
        receipt = state["prefill_final_head"]
        for group in (FIELDS[:2],FIELDS[2:]):
            for rank in range(4):
                for depth,field,size,_ in group:
                    value = checked_file(folder,receipt,f"r{rank}-{field}")
                    if len(value) != size:
                        raise ValueError(f"Wrong size for balanced head {field}")
                    packed.extend(HEADER.pack(case,token,depth,rank,1,size)+value)
    path = build/"zh_samples.ref"
    path.write_bytes(packed)
    return str(path.resolve()),hashlib.sha256(packed).hexdigest()


def references(config):
    yield from final_references(config,"draft_head",FIELDS,"balanced draft head")


CHAIN_FIELDS=[(depth+38,field,size,item) for depth,field,size,item in FIELDS]


PROPOSALS=(134,"proposals",12,4)


def chain_phases(third):
    return CHAIN_FIELDS[:2], CHAIN_FIELDS[2:]+([PROPOSALS] if third else [])


def install_chained(build,capture,stock,media,length,*,second=False):
    from check_prefill_chain_draft_head import validate
    from check_prefill_expert_residual import checked_file
    if stock.get("prefill_chain_draft_head_errors"):
        raise ValueError("Failed stock chained draft head observation")
    packed=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-prefill-chain-draft-head")
        report=validate(folder,capture/(name+"-prefill-chain-final-mixer"),state["prefill_chain_final_mixer"],
                        capture/(name+"-prefill"),state["prefill_handoff"],media)
        if report!=state.get("prefill_chain_draft_head") or report["rows"][0]["position"]!=length:
            raise ValueError(f"Changed chained draft head receipt for {name}")
        for pos in range(length,length+1+int(second)):
            for group in chain_phases(pos==length+1):
                for rank in range(4):
                    for depth,field,size,_ in group:
                        if field=="proposals":
                            raw=struct.pack("<3i",*state["prefill_handoff"]["proposals"])
                        else:
                            raw=checked_file(folder,report,f"r{rank}-p{pos}-{field}")
                        packed.extend(HEADER.pack(case,pos,depth,rank,1,size)+raw)
    path=build/"ch_samples.ref"
    path.write_bytes(packed)
    return str(path.resolve()),hashlib.sha256(packed).hexdigest()


def chained_references(config):
    length=config["ffn_length"]
    positions=range(length,length+1+int(config.get("second_chain_draft_head",False)))
    rows=final_references(config,"chain_draft_head",CHAIN_FIELDS+[PROPOSALS],"chained balanced draft head",positions)
    for case in range(2):
        for pos in positions:
            for phase in chain_phases(pos==length+1):
                for rank in range(4):
                    for depth,_,size,_ in phase:
                        row=next(rows,None)
                        if row is None or row[0]!=(case,pos,depth,rank,1,size):
                            raise ValueError("Missing or out-of-order chained draft head result")
                        yield row
    if next(rows,None) is not None:
        raise ValueError("Unexpected trailing chained draft head result")

def target_windows(capture,stock,logits,prompt_bytes,length):
    windows=[]
    for case,entry in enumerate(logits["prompts"]):
        name=f"rank-{case}"
        handoff=stock["cases"][name]["prefill_handoff"]
        tail=struct.unpack_from("<2i",prompt_bytes,(case*1536+length-2)*4)
        words=[*tail,entry["tokens"][0],*handoff["proposals"]]
        if len(words)!=6 or not all(0<=v<248320 for v in words):
            raise ValueError("Invalid target window tokens")
        # The physical Chevron trace contains the independent pre-accept state.
        if "first_prediction" in handoff:
            if words[2]!=handoff["first_prediction"]:
                raise ValueError(f"Target prediction changed for {name}")
            for rank in range(4):
                folder=capture/name
                observed=(folder/f"s0-r{rank}-pre-history").read_bytes()+(folder/f"s0-r{rank}-pre-v").read_bytes()
                if observed!=struct.pack("<6i",*words):
                    raise ValueError(f"Stock opening window mismatch for {name}, rank {rank}")
        windows.append(words)
    return windows


def window_references(config):
    windows=config["opening_windows"]
    if len(windows)!=2:
        raise ValueError("Missing target window")
    for case,words in enumerate(windows):
        if len(words)!=6 or not all(type(v) is int and 0<=v<248320 for v in words):
            raise ValueError("Invalid target window references")
        data=struct.pack("<6i",*words)
        for rank in range(4):
            yield (case,config["ffn_length"],135,rank,1,len(data)),"target window IDs",4,data


def target_row_references(config):
    raw=Path(config["target_rows_file"]).read_bytes()
    stride=4*(40960+5120)
    if len(raw)!=2*stride or hashlib.sha256(raw).hexdigest()!=config["target_rows_sha256"]:
        raise ValueError("Invalid target input row references")
    for case in range(2):
        start=case*stride
        split=start+4*40960
        fields=((136,"target embedding rows",4,raw[start:split]),
                (137,"target n-gram rows",2,raw[split:start+stride]))
        for rank in range(4):
            for depth,name,item,data in fields:
                yield (case,config["ffn_length"],depth,rank,1,len(data)),name,item,data


ACCEPTED_FIELDS = [(210, "local winners", 32, 4), (211, "gathered winners", 128, 4),
                   (212, "merged IDs", 16, 4), (213, "selected proposal", 4, 4)]


def accepted_outputs(capture, stock, case):
    from verify_mtp_full_scores import source
    from verify_mtp_head import global_ids

    folder = capture/f"rank-{case}"
    hashes = stock["cases"][folder.name]["file_sha256"]

    def read(rank, field, size):
        return source(folder, hashes, f"s0-r{rank}-{field}", size)

    pairs = [read(rank, "p0-head-pair", 32) for rank in range(4)]
    ids = global_ids(pairs)
    table = b"".join(pairs)
    for rank, pair in enumerate(pairs):
        yield rank, 210, pair
    for rank in range(4):
        selected, = struct.unpack("<i", read(rank, "accepted", 4))
        if selected not in range(4) or ids != read(rank, "p0-ids", 16):
            raise ValueError("Invalid post-acceptance draft IDs or row selector")
        choice = ids[4*selected:4*selected+4]
        if choice != read(rank, "p1-tokens", 4):
            raise ValueError("The next draft pass did not consume the selected proposal")
        yield rank, 211, table
        yield rank, 212, ids
        yield rank, 213, choice


def install_accepted(build, capture, stock, length):
    data = bytearray()
    for case in range(2):
        for rank, depth, raw in accepted_outputs(capture, stock, case):
            data.extend(HEADER.pack(case,length,depth,rank,1,len(raw)))
            data.extend(raw)
    path = build/"ad_head.ref"
    path.write_bytes(data)
    return str(path.resolve()), hashlib.sha256(data).hexdigest()


def accepted_references(config):
    pos = config["ffn_length"]
    rows = final_references(config, "accepted_head", ACCEPTED_FIELDS, "post-acceptance draft head", positions=[pos])
    for case in range(2):
        for group in (ACCEPTED_FIELDS[:1], ACCEPTED_FIELDS[1:]):
            for rank in range(4):
                for depth, _, size, _ in group:
                    item = next(rows, None)
                    if item is None or item[0] != (case,pos,depth,rank,1,size):
                        raise ValueError("Missing or out-of-order post-acceptance draft head record")
                    yield item
    if next(rows,None) is not None:
        raise ValueError("Extra post-acceptance head record")


FOLLOWUP_FIELDS = [(245, "local winner", 8, 4), (246, "gathered winners", 32, 4),
                   (247, "second proposal", 4, 4), (248, "first two proposals", 8, 4)]


def following_outputs(capture, stock, case, length):
    from verify_mtp_full_scores import source
    from verify_mtp_head import global_ids

    folder = capture/f"rank-{case}"
    hashes = stock["cases"][folder.name]["file_sha256"]

    def read(rank, key, size):
        return source(folder, hashes, f"s0-r{rank}-{key}", size)

    pairs = [read(rank, "p1-head-pair", 8) for rank in range(4)]
    for rank, pair in enumerate(pairs):
        score, token = struct.unpack("<fi", pair)
        if not math.isfinite(score) or not 0 <= token < 248320:
            raise ValueError("Invalid following draft vocabulary winner")
        yield rank, 245, pair
    merged = global_ids(pairs)
    first = read(0, "p1-tokens", 4)
    for rank in range(4):
        accepted, = struct.unpack("<i", read(rank, "accepted", 4))
        pos, = struct.unpack("<i", read(rank, "p1-pos", 4))
        if accepted not in range(4) or pos != length+accepted+1:
            raise ValueError("Following draft position disagrees with acceptance")
        opening = read(rank, "p0-ids", 16)
        if first != opening[4*accepted:4*accepted+4] or first != read(rank, "p1-tokens", 4):
            raise ValueError("First proposal changed between draft calls")
        if merged != read(rank, "p1-ids", 4) or merged != read(rank, "p2-tokens", 4):
            raise ValueError("Following vocabulary winner disagrees with next draft input")
        yield rank, 246, b"".join(pairs)
        yield rank, 247, merged
        yield rank, 248, first+merged


def install_followup(build, capture, stock, length):
    payload = bytearray()
    for case in range(2):
        for rank, depth, raw in following_outputs(capture, stock, case, length):
            payload.extend(HEADER.pack(case,length,depth,rank,1,len(raw)))
            payload.extend(raw)
    path = build/"nx_head.ref"
    path.write_bytes(payload)
    return str(path.resolve()), hashlib.sha256(payload).hexdigest()


def followup_references(config):
    yield from _ordered_head_rows(config, "followup_head", FOLLOWUP_FIELDS, 1)


def _ordered_head_rows(config, key, fields, boundary):
    pos = config["ffn_length"]
    rows = final_references(config, key, fields, key, [pos])
    for case in range(2):
        for group in (fields[:boundary], fields[boundary:]):
            for rank in range(4):
                for depth, _, size, _ in group:
                    item = next(rows, None)
                    if item is None or item[0] != (case,pos,depth,rank,1,size):
                        raise ValueError("Missing or out-of-order following head result")
                    yield item
    if next(rows,None) is not None:
        raise ValueError("Unexpected trailing following head result")


LAST_FIELDS = [(249,"token",4,4), (250,"position",4,4), (251,"input carry",40960,4),
               (252,"projection sum",40960,4), (253,"output carry",40960,4),
               (254,"local winner",8,4), (255,"draft proposals",12,4)]


def install_last(build, capture, stock, length):
    from verify_mtp_full_scores import source
    from verify_mtp_head import global_ids

    records = bytearray()
    splits = []
    for case in range(2):
        folder = capture/f"rank-{case}"
        hashes = stock["cases"][folder.name]["file_sha256"]
        def read(rank, field, size):
            return source(folder, hashes, f"s0-r{rank}-{field}", size)
        pairs = [read(r,"p2-head-pair",8) for r in range(4)]
        winners = [struct.unpack("<fi",pair) for pair in pairs]
        if any(not math.isfinite(score) or not 0 <= token < 248320 for score,token in winners):
            raise ValueError("Invalid final draft local winner")
        merged = global_ids(pairs)
        rows = []
        for rank in range(4):
            accepted, = struct.unpack("<i", read(rank,"accepted",4))
            first = read(rank,"p1-tokens",4)
            second = read(rank,"p2-tokens",4)
            position = read(rank,"p2-pos",4)
            incoming = read(rank,"p2-input",40960)
            final = read(rank,"p2-carry",40960)
            proposals = first+second+merged
            if (accepted not in range(4) or position != struct.pack("<i",length+accepted+2)
                    or first != read(rank,"p0-ids",16)[4*accepted:4*accepted+4]
                    or second != read(rank,"p1-ids",4) or incoming != read(rank,"p1-carry",40960)
                    or final != read(rank,"p2-final",40960) or merged != read(rank,"p2-ids",4)
                    or proposals != read(rank,"post-v",16)[4:]):
                raise ValueError("Final draft call disagrees with the stock carry, position or target window")
            low,high,count,*flags = struct.unpack("<7i", read(rank,"p2-score-layout",28))
            if (low,high)!=(rank*6,(rank+1)*6) or not 1<=count<=8 or flags!=[0,0,1,0]:
                raise ValueError("Unsupported final draft causal score layout")
            splits.append(count)
            rows.append((second,position,incoming,read(rank,"p2-combined",40960),final,pairs[rank],proposals))
        for start,stop in ((0,4),(4,7)):
            for rank,row in enumerate(rows):
                for (depth,_,size,_),data in zip(LAST_FIELDS[start:stop],row[start:stop],strict=True):
                    records.extend(HEADER.pack(case,length,depth,rank,1,size)+data)
    (build/"last_score_splits.bin").write_bytes(struct.pack("<8I",*splits))
    path = build/"last_proposal.ref"
    path.write_bytes(records)
    return str(path.resolve()),hashlib.sha256(records).hexdigest()


def last_references(config):
    yield from _ordered_head_rows(config,"last_proposal",LAST_FIELDS,4)
