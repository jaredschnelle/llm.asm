"""Bind the first full four-row target result to the matched stock execution."""
import hashlib
import struct
from pathlib import Path

SHARD_ROWS = 62080
LOGIT_BYTES = 4 * SHARD_ROWS * 4


def install(build, capture, stock, *, second=False):
    import numpy as np
    from verify_mtp_full_scores import source
    from verify_mtp_head import global_ids

    maps = np.fromfile(build / "head_maps.bin", "<i4").reshape(4, SHARD_ROWS)
    if not np.array_equal(np.sort(maps, axis=None), np.arange(4 * SHARD_ROWS)):
        raise ValueError("Invalid target vocabulary map")
    if second:
        policies=list(struct.iter_unpack("<4I",(build/"s2_next_score_policy.bin").read_bytes()))
        if len(policies)!=4:
            raise ValueError("Second target opening needs four sparse score policies")
    records = bytearray()
    for case in ("rank-0", "rank-1"):
        folder = capture / case
        hashes = stock["cases"][case]["file_sha256"]
        pairs = []
        targets = []
        for rank in range(4):
            prefix = f"s{int(second)}-r{rank}-"
            if second:
                first = f"s0-r{rank}-"
                initial, = struct.unpack("<i",source(folder,hashes,first+"qsa3-position",4))
                accepted, = struct.unpack("<i",source(folder,hashes,first+"accepted",4))
                position = struct.unpack("<ii",source(folder,hashes,prefix+"pre-pos",8))
                if not 0 <= accepted < 4 or position != (initial+accepted+1,accepted+1):
                    raise ValueError("Second target logits start at the wrong accepted position")
                if rank and position!=first_position:
                    raise ValueError("Second target ranks disagree on the accepted position")
                first_position=position
            # All later sparse layers must accept the rank's layer-three policy.
            policy = source(folder, hashes, prefix + "qsa3-p0-score-layout", 28)
            if second:
                split,stripe,offset,width=policies[rank]
                layout=struct.unpack("<7i",policy)
                if ((stripe,offset,width)!=(2048,rank*512,512) or not 1<=split<=8 or
                        layout!=(rank*6,rank*6+6,split,0,0,1,0)):
                    raise ValueError("Second target score policy differs from the guest image")
            for layer in range(7, 48, 4):
                if source(folder, hashes, prefix + f"qsa{layer}-score-layout", 28) != policy:
                    raise ValueError(f"Target score policy differs on layer {layer}, rank {rank}")
            raw = source(folder, hashes, prefix + "target-logits", LOGIT_BYTES)
            logits = np.frombuffer(raw, "<f4").reshape(4, SHARD_ROWS)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite target trunk logits")
            best = logits.argmax(axis=1)
            pair = bytearray()
            for row, index in enumerate(best):
                pair.extend(logits[row, index].tobytes())
                pair.extend(maps[rank, index].tobytes())
            pairs.append(pair)
            targets.append(source(folder, hashes, prefix + "p0-tokens", 16))
            records.extend(raw)
        ids = global_ids(pairs)
        if any(candidate != ids for candidate in targets):
            raise ValueError("Target token IDs differ from the four captured logit shards")
        for candidate in targets:
            records.extend(candidate)
    path = build / ("s2_next_trunk.ref" if second else "s2_target_trunk.ref")
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def references(config, *, second=False):
    key = "next_trunk" if second else "target_trunk"
    raw = Path(config[key+"_file"]).read_bytes()
    if len(raw) != 8 * (LOGIT_BYTES + 16) or hashlib.sha256(raw).hexdigest() != config[key+"_sha256"]:
        raise ValueError("Invalid four-row target trunk references")
    view = memoryview(raw)
    offset = 0
    for case in range(2):
        for depth, label, size in ((176, "vocabulary logits", LOGIT_BYTES), (177, "token IDs", 16)):
            if second:
                depth += 105
            for rank in range(4):
                yield (case, config["ffn_length"], depth, rank, 1, size), ("second target trunk " if second else "target trunk ") + label, 4, view[offset:offset+size]
                offset += size


def install_accept_kernel(cubin, build, *, carry=False, draft_head=False, followup=False):
    import json
    from build_projection_kernels import section_data
    from verify_mtp_accept import KERNELS, MTP
    code = section_data(cubin, KERNELS["accept"][0])
    pinned = json.loads((MTP / "accept-check.json").read_bytes())["kernels"]["accept"]
    if hashlib.sha256(code).hexdigest() != pinned["sha256"]:
        raise ValueError("Unexpected stock SM86 acceptance kernel")
    (build / "s2_accept.sass").write_bytes(code)
    if carry:
        from draft_head_references import CARRY_SHA256
        copy = section_data(cubin, KERNELS["copy_row"][0])
        if hashlib.sha256(copy).hexdigest() != CARRY_SHA256:
            raise ValueError("Unexpected stock SM86 carry kernel")
        (build / "mx_copy.sass").write_bytes(copy)
    if draft_head:
        code = section_data(cubin, KERNELS["draft0"][0])
        pin = json.loads((MTP/"accept-check.json").read_bytes())["kernels"]["draft0"]
        if hashlib.sha256(code).hexdigest() != pin["sha256"]:
            raise ValueError("Unexpected stock SM86 first-proposal selector")
        (build/"ah_select.sass").write_bytes(code)
    if followup:
        code = section_data(cubin,KERNELS["setpos"][0])
        pin = json.loads((MTP/"accept-check.json").read_bytes())["kernels"]["setpos"]
        if hashlib.sha256(code).hexdigest()!=pin["sha256"]:
            raise ValueError("Unexpected stock SM86 position kernel")
        (build/"zc_setpos.sass").write_bytes(code)


def install_accept_reference(build, capture, stock, length, windows, trunk_config, *, second=False):
    import struct
    from verify_mtp_full_scores import source
    from verify_mtp_accept import EOS

    records = bytearray()
    prior={}
    if second:
        prior={(k[0],k[3]):struct.unpack("<12i",buf) for k,_,_,buf in accept_references(trunk_config)}
    for (case, _, depth, rank, _, _), _, _, raw in references(trunk_config,second=second):
        if depth != (282 if second else 177):
            continue
        name = f"rank-{case}"
        hashes = stock["cases"][name]["file_sha256"]
        def words(field, count):
            buf = source(capture / name, hashes, f"s{int(second)}-r{rank}-{field}", 4*count)
            return list(struct.unpack(f"<{count}i", buf))
        window = windows[case]
        start=length
        if second:
            start,advance=words("pre-pos",2)
            first=prior[case,rank]
            if (not 1<=advance<=4 or start!=length+advance or first[:4]!=(start,advance,length,advance-1)
                    or first[4:6]!=tuple(window[:2]) or first[6]!=advance or first[6+advance]!=window[2] or
                    tuple(window)!=tuple(words("pre-history",2)+words("pre-v",4))):
                raise ValueError("Second acceptance input differs from its bound target window")
        targets = list(struct.unpack("<4i", raw))
        accepted = next((i for i, (v,t) in enumerate(zip(window[3:], targets))
                         if v != t or t in (EOS, EOS+2)), 3)
        width = accepted + 1
        emitted = [width, *targets[:width]]
        history = list(window[width:width+2])
        if (words("accepted",1) != [accepted] or words("emitted",width+1) != emitted
                or words("post-history",2) != history or words("post-pos",2) != [start+width,width]):
            raise ValueError(f"Opening acceptance differs from Chevron on {name}, rank {rank}")
        records.extend(struct.pack("<12i", start+width,width,start,accepted,*history,
                                   *emitted,*([-1]*(4-width)),0x7ac0ffee))
    path = build / ("s2_next_accept.ref" if second else "s2_opening_accept.ref")
    path.write_bytes(records)
    return str(path.resolve()), hashlib.sha256(records).hexdigest()


def accept_references(config, *, second=False):
    key="next_accept" if second else "opening_accept"
    raw = Path(config[key+"_file"]).read_bytes()
    if len(raw) != 8*48 or hashlib.sha256(raw).hexdigest() != config[key+"_sha256"]:
        raise ValueError("Invalid opening acceptance references")
    for case in range(2):
        for rank in range(4):
            offset = (4*case+rank)*48
            yield (case,config["ffn_length"],283 if second else 178,rank,1,48), ("second opening acceptance" if second else "opening acceptance"), 4, raw[offset:offset+48]


def accepted_reply_prefixes(config):
    """Join the prefill prediction and the two verified emissions for each request."""
    replies=[[window[2]] for window in config["opening_windows"]]
    for second in (False,True):
        positions=[config["ffn_length"]+len(reply)-1 for reply in replies]
        replicas={}
        for key,_,_,buf in accept_references(config,second=second):
            case,_,_,rank,_,_=key
            pos,advance,old,accepted,_,_,count,*tokens=struct.unpack("<12i",buf)
            if (old!=positions[case] or pos!=old+advance or not 1<=advance<=4 or
                    count!=advance or accepted!=advance-1):
                raise ValueError("Invalid cursor or emission width in acceptance reference")
            if tokens[4]!=0x7ac0ffee or tokens[count:4]!=[-1]*(4-count):
                raise ValueError("Invalid padding or guard in acceptance reference")
            if rank==0:
                replicas[case]=buf
                replies[case].extend(tokens[:count])
            elif buf!=replicas[case]:
                raise ValueError("Rank disagrees on acceptance record")
    return replies


DRAFT_PROJECTION_BYTES = 4 * 40960


def install_draft_projection(build, capture, stock):
    from verify_mtp_full_scores import source

    outputs = bytearray()
    for case in ("rank-0", "rank-1"):
        hashes = stock["cases"][case]["file_sha256"]
        for rank in range(4):
            field = f"s0-r{rank}-p0-combined"
            outputs.extend(source(capture / case, hashes, field, DRAFT_PROJECTION_BYTES))
    path = build / "ap_combined.ref"
    path.write_bytes(outputs)
    return str(path.resolve()), hashlib.sha256(outputs).hexdigest()


def draft_projection_references(config):
    raw = Path(config["accepted_projection_file"]).read_bytes()
    size = DRAFT_PROJECTION_BYTES
    if len(raw) != 8 * size or hashlib.sha256(raw).hexdigest() != config["accepted_projection_sha256"]:
        raise ValueError("Invalid accepted draft projection reference")
    for case in range(2):
        for rank in range(4):
            start = (case * 4 + rank) * size
            coord = (case, config["ffn_length"], 179, rank, 1, size)
            yield coord, "accepted draft projection", 4, memoryview(raw)[start:start+size]


ATTENTION_FIELDS = (
    (180, "attention-inject", 4 * 16, 4),
    (181, "attention-input", 4 * 5120, 2),
    (182, "qkv-projection", 4 * 16384, 4),
    (183, "index-projection", 4 * 2560, 4),
)


def install_draft_attention(build, capture, stock):
    from verify_mtp_full_scores import source

    outputs = bytearray()
    for case in ("rank-0", "rank-1"):
        hashes = stock["cases"][case]["file_sha256"]
        for rank in range(4):
            for _, name, size, _ in ATTENTION_FIELDS:
                outputs.extend(source(capture / case, hashes, f"s0-r{rank}-p0-{name}", size))
    path = build / "ap_attention.ref"
    path.write_bytes(outputs)
    return str(path.resolve()), hashlib.sha256(outputs).hexdigest()


def draft_attention_references(config):
    raw = Path(config["accepted_attention_file"]).read_bytes()
    total = 8 * sum(size for _, _, size, _ in ATTENTION_FIELDS)
    if len(raw) != total or hashlib.sha256(raw).hexdigest() != config["accepted_attention_sha256"]:
        raise ValueError("Invalid four-row draft attention references")
    offset = 0
    for case in range(2):
        for rank in range(4):
            for tag, name, size, unit in ATTENTION_FIELDS:
                coord = (case, config["ffn_length"], tag, rank, 1, size)
                yield coord, "four-row draft "+name, unit, memoryview(raw)[offset:offset+size]
                offset += size


def next_window_ids(capture,stock,case,length):
    from verify_mtp_full_scores import source

    folder=capture/f"rank-{case}"
    hashes=stock["cases"][folder.name]["file_sha256"]
    windows=[]
    for rank in range(4):
        def read(step,field,words):
            return struct.unpack(f"<{words}i",source(folder,hashes,f"s{step}-r{rank}-{field}",4*words))
        accepted,=read(0,"accepted",1)
        if accepted not in range(4):
            raise ValueError("Invalid accepted token count")
        width=accepted+1
        advance=(length+width,width)
        emitted=read(0,"emitted",width+1)
        if (read(0,"post-pos",2)!=advance or read(1,"pre-pos",2)!=advance or emitted[0]!=width):
            raise ValueError("Invalid target window transition")
        ids=read(0,"post-history",2)+(emitted[-1],)+read(0,"p1-tokens",1)+read(0,"p2-tokens",1)+read(0,"p2-ids",1)
        if (ids[2:]!=read(0,"post-v",4) or ids!=read(1,"pre-history",2)+read(1,"pre-v",4)
                or any(not 0<=token<248320 for token in ids)):
            raise ValueError("Live outputs disagree with the next target opening")
        windows.append((advance,ids))
    if any(row!=windows[0] for row in windows):
        raise ValueError("Ranks disagree on the next target opening")
    return list(windows[0][1])


def install_next_window(build,capture,stock,length,model,gather):
    from target_input_references import input_rows

    windows=[next_window_ids(capture,stock,case,length) for case in range(2)]
    data=bytearray()
    for ids,(residual,ple) in zip(windows,input_rows(windows,model,gather),strict=True):
        if len(residual)!=163840 or len(ple)!=20480:
            raise ValueError("Incorrect next target input tensor size")
        data.extend(struct.pack("<6i",*ids)+residual+ple)
    path=build/"next_window.ref"
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


def next_window_references(config):
    data=Path(config["next_window_file"]).read_bytes()
    stride=24+163840+20480
    if len(data)!=2*stride or hashlib.sha256(data).hexdigest()!=config["next_window_sha256"]:
        raise ValueError("Invalid next target input references")
    for case in range(2):
        row=memoryview(data)[case*stride:(case+1)*stride]
        for rank in range(4):
            yield (case,config["ffn_length"],256,rank,1,24),"next target window IDs",4,row[:24]
        for rank in range(4):
            yield (case,config["ffn_length"],257,rank,1,163840),"next target embedding rows",4,row[24:24+163840]
            yield (case,config["ffn_length"],258,rank,1,20480),"next target n-gram rows",2,row[24+163840:]


def archived_reply_ids(archive, staged_prompt_words, config):
    """Authenticate the two complete host-only streams against the matched inputs."""
    import json

    evidence = Path(__file__).with_name("evidence")/"4a-second-accept-stream-prefix.json"
    pins = json.loads(evidence.read_bytes())["cases"]
    prefixes = accepted_reply_prefixes(config)
    replies = []
    for case, prefix in enumerate(prefixes):
        name = f"rank-{case}"
        prompt = [int(x) for x in (archive/(name+".ids")).read_text().strip().split(",")]
        start = case*1536*4
        if len(prompt) != 1094 or struct.pack("<1094i", *prompt) != staged_prompt_words[start:start+1094*4]:
            raise ValueError(f"Archived input differs from staged prompt {case}")
        raw = (archive/(name+"-output.i32")).read_bytes()
        if pins[case]["case"] != case or hashlib.sha256(raw).hexdigest() != pins[case]["archive_sha256"]:
            raise ValueError(f"Changed archived reply for prompt {case}")
        ids = list(struct.unpack("<512i",raw))
        if ids[:len(prefix)] != prefix:
            raise ValueError(f"Archived reply disagrees with captured openings for prompt {case}")
        replies.append(ids)
    return replies
