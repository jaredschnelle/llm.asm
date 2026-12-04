"""Extend the read-only decode disk with the pinned DeltaNet comparison tensors."""
import hashlib
import json
from pathlib import Path
import re


FIELDS = (("gate", "ab-gates.f32", 512*24*4), ("conv", "convolution.f32", 512*2560*4),
          ("hist", "history.f32", 3*2560*4), ("qk", "qk.f32", 512*2*4*128*4),
          ("gb", "decay-beta.f32", 512*24*4), ("state", "state.f32", 12*128*128*4),
          ("rec", "recurrent.f32", 512*1536*4), ("ab", "normalized.bf16", 512*1536*2),
          ("part", "partial.f32", 512*2560*4))


def window_extent(media, entries, name, source, offset, length, capacity):
    """Keep each window at the same sector stride. Padding is never an input."""
    if not 0 < length <= capacity or capacity % 512 or offset % 512:
        raise ValueError((name, offset, length, capacity))
    if length == capacity:
        (media/name).symlink_to(source.resolve(strict=True))
        first = offset//512
    else:
        with source.open("rb") as src, (media/name).open("xb") as dst:
            src.seek(offset)
            data = src.read(length)
            if len(data) != length:
                raise ValueError(source)
            dst.write(data)
            dst.truncate(capacity)
        first = 0
    entries.append(f'RW {capacity//512} FLAT "{name}" {first}')


def append_prefill_field(residual, exit_trace, case, field, row_bytes, media, entries, rank=None, schedule="moe", row_offset=0, name_prefix=""):
    records = exit_trace["cases"][case]
    if [r["rank"] for r in records] != list(range(4)) or (rank is None and len({r["fields"][field] for r in records}) != 1):
        raise ValueError(f"inconsistent rank capture for {field}")
    index = 0 if rank is None else rank
    segments = records[index]["segments"][schedule]
    selected = None
    consumed = 0
    digest = hashlib.sha256()
    rows = 70 if row_offset == 1024 else 512
    for offset, _, n in segments:
        src = residual/case/f"r{index}-{offset}-{field}"
        if offset != consumed or src.stat().st_size != n*row_bytes:
            raise ValueError(src)
        consumed += n
        if offset <= row_offset and row_offset+rows <= offset+n:
            selected = (src, (row_offset-offset)*row_bytes)
        with src.open("rb") as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
    if selected is None or selected[1]%512 or digest.hexdigest() != records[index]["fields"][field]:
        raise ValueError(f"{field} digest mismatch")
    label = case if not row_offset else f"{case}-at{row_offset}"
    name = f"{label}-{field}.bin" if rank is None else f"{label}-r{index}-{field}.bin"
    window_extent(media, entries, name_prefix+name, selected[0], selected[1], rows*row_bytes, 512*row_bytes)
    return row_bytes


def append_fields(residual, trace, fields, media, entries, sectors, header_file, prefix, windows, name_prefix=""):
    header = [f"%define {prefix}_FIRST_SECTOR {sectors}"]
    for case, row_offset in windows:
        start = sectors
        for label, field, row_bytes in fields:
            if case == "rank-0" and row_offset == 0:
                header.append(f"%define {prefix}_{label}_SECTOR {sectors-start}")
            sectors += append_prefill_field(residual, trace, case, field, row_bytes, media, entries,
                                           row_offset=row_offset,name_prefix=name_prefix)
    header.append(f"%define {prefix}_PROMPT_SECTORS {sectors-start}")
    header_file.write_text("\n".join(header)+"\n")
    return sectors


def pack_comparisons(media, entries):
    # QEMU keeps files open for all VMDK extents. Pack the verified oracle
    # slices in their original sector order so longer prompts fit its FD limit.
    packed = []
    stream = None
    try:
        for entry in entries:
            m = re.fullmatch(r'RW (\d+) FLAT "([^"/]+)" (\d+)',entry)
            if not m:
                raise ValueError(entry)
            length = int(m[1])*512
            if length > 1<<30:
                raise ValueError("individual comparison exceeds one GiB")
            if stream is None or used+length > 1<<30:
                if stream is not None:
                    stream.close()
                    packed.append(f'RW {used//512} FLAT "{name}" 0')
                name = f"batch-comparisons-{len(packed)}.bin"
                stream = (media/name).open("xb")
                used = 0
            with (media/m[2]).open("rb") as source:
                source.seek(int(m[3])*512)
                left = length
                while left:
                    buf = source.read(min(left,1<<20))
                    if not buf:
                        raise ValueError(f"truncated comparison extent: {entry}")
                    stream.write(buf)
                    left -= len(buf)
            used += length
        if stream is not None:
            packed.append(f'RW {used//512} FLAT "{name}" 0')
    finally:
        if stream is not None:
            stream.close()
    return packed


def append_ple_windows(media, entries, sectors, fixture, windows, capture, attention, library):
    ple = json.loads((capture/"ple.json").read_text())
    mixer = json.loads((attention/"layers.json").read_text())
    if ple["library_sha256"] != library or mixer["library_sha256"] != library:
        raise ValueError("layer-one fields and opening use different runtimes")
    fields = (("entry-history.f32",9*40960),("key.f32",40960),("value.f32",10240),
              ("gate.f32",40960),("normalized.f32",40960),("exit.f32",40960),
              ("history.f32",9*40960),("attention.bf16",5120))
    records = []
    for case,off in windows:
        record = []
        for field,width in fields:
            count = 1 if field.endswith("history.f32") else min(512,1094-off)
            if field == "attention.bf16":
                path = attention/case/f"L1-{off}.bf16"
                expected = mixer["cases"][case][1][str(off)]["input_bf16"]
            else:
                path = capture/case/f"{off}-{field}"
                expected = ple["cases"][case][str(off)][field]
            size = count*width
            if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(path)
            capacity = (size+511)//512*512
            record.append(sectors)
            window_extent(media,entries,f"layer1-{case}-{off}-{field}",path,0,size,capacity)
            sectors += capacity//512
        records.append("dd "+",".join(map(str,record)))
    (fixture/"bl_windows.inc").write_text("\n".join(records)+"\n")
    return sectors


def append_next_deltanet(media,entries,sectors,fixture,windows,capture,chunks,attention):
    source = json.loads((capture/"deltanet.json").read_text())
    inputs = json.loads((attention/"layers.json").read_text())
    if (source.get("layer")!=1 or inputs["library_sha256"]!=source["library_sha256"] or
            source["mixer_sha256"]!=hashlib.sha256((attention/"layers.json").read_bytes()).hexdigest()):
        raise ValueError("unexpected second-layer DeltaNet capture")
    header = []
    for label,fields in (("PROJECTION",(("projection","projection.f32",512*4096*4),)),("DN",FIELDS)):
        header.append(f"%define BL_{label}_FIRST {sectors}")
        for case,off in windows:
            rows = min(512,1094-off)
            report = chunks[off][1]
            ops = source["later_launches"][str(off)] if off else source["launches"]
            if report["launches"]!=ops or report["library_sha256"]!=source["library_sha256"]:
                raise ValueError(f"layer-one launch geometry differs at {off}")
            folder = capture/case/(str(off) if off else "")
            records = source["cases"][case][str(off)]
            if [r["rank"] for r in records] != list(range(4)):
                raise ValueError("incomplete second-layer ranks")
            for r in records:
                rank = r["rank"]
                layout = report["cases"][case][rank]
                if (r["rows"]!=rows or r["fields"]["x.bf16"]!=inputs["cases"][case][1][str(off)]["input_bf16"] or
                        any(r[k]!=layout[k] for k in ("key_heads","value_heads"))):
                    raise ValueError("incompatible second-layer inputs")
                for short,field,capacity in fields:
                    path = folder/f"r{rank}-{field}"
                    size = capacity if short in ("hist","state") else capacity//512*rows
                    if path.stat().st_size!=size or hashlib.sha256(path.read_bytes()).hexdigest()!=r["fields"][field]:
                        raise ValueError(path)
                    window_extent(media,entries,f"layer1-{case}-{off}-r{rank}-{short}.bin",path,0,size,capacity)
                    sectors += capacity//512
    (fixture/"bl_deltanet.inc").write_text("\n".join(header)+"\n")
    return sectors


def append_owner_mixer(media,entries,sectors,fixture,windows,capture,library):
    report = json.loads((capture/"owners.json").read_text())
    if report["layer"] != 1 or report["library_sha256"] != library:
        raise ValueError("unexpected layer-one owner capture")
    # Chevron updates only each rank's own contiguous rows of a collective unit.
    # Reassemble those slices before cutting the guest's independent windows.
    fields = {"residual.f32":40960,"inject.f32":16,"x.bf16":5120,"xh.f16":5120}
    for case in ("rank-0","rank-1"):
        checked = report["cases"][case]
        units = checked["units"]["ffn"]
        for field,width in fields.items():
            with (media/f"owner-{case}-{field}").open("xb") as out:
                for index,(offset,rows) in enumerate(checked["geometry"]["ffn"]):
                    if out.tell() != offset*width:
                        raise ValueError("nonconsecutive collective units")
                    for rank in range(4):
                        source = capture/case/f"ffn-r{rank}-u{index}-{field}"
                        data = source.read_bytes()
                        record = units[str(index)][str(rank)]
                        count = rows*(rank+1)//4 - rows*rank//4
                        if (record["rows"] != count or len(data) != count*width or
                                hashlib.sha256(data).hexdigest() != record[field]):
                            raise ValueError(source)
                        out.write(data)
                if out.tell() != 1094*width:
                    raise ValueError("owner rows do not cover the full prompt")
    header = []
    for name,selected in (("LR",["residual.f32"]),("LF",["inject.f32","x.bf16","xh.f16"])):
        header.append(f"%define {name}_FIRST_SECTOR {sectors}")
        for case,offset in windows:
            for field in selected:
                width = fields[field]
                rows = min(512,1094-offset)
                source = media/f"owner-{case}-{field}"
                window_extent(media,entries,f"owner-{case}-{offset}-{field}.bin",source,offset*width,
                              rows*width,512*width)
                sectors += width
    (fixture/"bl_owner.inc").write_text("\n".join(header)+"\n")
    return sectors


def append_owner_experts(media,entries,sectors,fixture,windows,capture,owners,attention):
    trace = json.loads((capture/"layer-exit.json").read_text())
    layers = json.loads((attention/"layers.json").read_text())
    if (trace["layer"]!=1 or trace["library_sha256"]!=layers["library_sha256"] or
            trace["owner_sha256"]!=hashlib.sha256((owners/"owners.json").read_bytes()).hexdigest()):
        raise ValueError("owner and expert captures differ")
    fields = (("LOGITS","router-logits.f32",528*4),("IDS","expert-ids.i32",40),
              ("WEIGHTS","expert-weights.f32",40),("SHARED","shared-weight.f32",4))
    sectors = append_fields(capture,trace,fields,media,entries,sectors,fixture/"lt_fields.inc","LT",windows,"layer1-")
    header = []
    for name,field,width,ranked in (("LX","ff-input.bf16",5120,False),("LJ","expert-partial.f32",10240,True),
                                    ("LE","layer-exit.f32",40960,False)):
        header.append(f"%define {name}_FIRST_SECTOR {sectors}")
        for case,off in windows:
            for rank in (range(4) if ranked else [None]):
                schedule = "ple" if name=="LE" else "moe"
                sectors += append_prefill_field(capture,trace,case,field,width,media,entries,rank,schedule,off,"layer1-")
    header.append(f"%define LN_FIRST_SECTOR {sectors}")
    for case,off in windows:
        source=attention/case/f"L2-{off}.bf16"
        rows=min(512,1094-off)
        if (source.stat().st_size!=rows*5120 or
                hashlib.sha256(source.read_bytes()).hexdigest()!=layers["cases"][case][2][str(off)]["input_bf16"]):
            raise ValueError(source)
        window_extent(media,entries,f"layer2-{case}-{off}.bin",source,0,rows*5120,512*5120)
        sectors+=5120
    (fixture/"lj_fields.inc").write_text("\n".join(header)+"\n")
    return sectors


def append_stream_window(media,entries,sectors,fixture,windows,capture,previous,attention):
    trace=json.loads((capture/"deltanet.json").read_text())
    prior=json.loads((previous/"deltanet.json").read_text())
    inputs=json.loads((attention/"layers.json").read_text())
    if (trace["layer"]!=2 or trace["mixer_sha256"]!=hashlib.sha256((attention/"layers.json").read_bytes()).hexdigest()
            or any(trace[k]!=prior[k] for k in ("launches","later_launches","library_sha256"))):
        raise ValueError("unsupported streamed DeltaNet schedule or stock input")
    first=sectors
    for case,off in windows:
        rows=min(512,1094-off)
        for r in range(4):
            rank=trace["cases"][case][str(off)][r]
            layout=prior["cases"][case][str(off)][r]
            if (rank["rank"]!=r or rank["rows"]!=rows or any(rank[k]!=layout[k] for k in ("key_heads","value_heads"))
                    or rank["fields"]["x.bf16"]!=inputs["cases"][case][2][str(off)]["input_bf16"]):
                raise ValueError("wrong layer-two partial layout")
            path=capture/case/(str(off) if off else "")/f"r{r}-partial.f32"
            if path.stat().st_size!=rows*10240 or hashlib.sha256(path.read_bytes()).hexdigest()!=rank["fields"]["partial.f32"]:
                raise ValueError(path)
            window_extent(media,entries,f"stream-{case}-{off}-{r}.bin",path,0,rows*10240,512*10240)
            sectors+=10240
    boundary=sectors
    for case,off in windows:
        rows=min(512,1094-off)
        path=attention/case/f"L3-{off}.bf16"
        if (path.stat().st_size!=rows*5120 or hashlib.sha256(path.read_bytes()).hexdigest()
                !=inputs["cases"][case][3][str(off)]["input_bf16"]):
            raise ValueError(path)
        window_extent(media,entries,f"stream-next-{case}-{off}.bin",path,0,rows*5120,512*5120)
        sectors+=5120
    (fixture/"bp_stream_fields.inc").write_text(f"%define BS_PART_FIRST {first}\n%define BS_NEXT_FIRST {boundary}\n")
    return sectors


def append_sparse_entry(media,entries,sectors,fixture,windows,capture,attention,prepare,attention_output,through_layer):
    fields=json.loads((capture/"sparse-fields.json").read_text())
    schedules=json.loads((capture/"sparse-launches.json").read_text())
    inputs=json.loads((attention/"layers.json").read_text())
    if (fields["layer"]!=3 or any(fields[k]!=schedules[k] or fields[k]!=inputs[k]
                                 for k in ("library_sha256","cli_sha256","launch_sha256"))):
        raise ValueError("unexpected sparse comparison runtime")
    base=sectors
    for case,off in windows:
        rows=min(512,1094-off)
        for rank,record in enumerate(fields["cases"][case][str(off)]):
            [schedule]=[r["launches"] for r in schedules["cases"][case]
                        if (r["layer"],r["rank"],r["position"])==(3,rank,off)]
            geometry=(("k_x_to_r8",[rows,1,1],160,0),("k_rows_qE",[(rows+127)//128,32,1],256,101376),
                      ("k_rows_gemmILb0ELi32E",[10,(rows+31)//32,1],128,0))
            if (len(schedule)!=20 or record["heads"]!=[rank*6,rank*6+6] or record["projection_width"]!=4096 or
                    record["fields"]["x.bf16"]!=inputs["cases"][case][3][str(off)]["input_bf16"] or
                    any(symbol not in op["symbol"] or (op["grid"],op["block"],op["dynamic_shared"])!=(grid,[threads,1,1],smem)
                        for op,(symbol,grid,threads,smem) in zip(schedule[:3],geometry,strict=True))):
                raise ValueError("unsupported sparse projection geometry")
            for field,width in (("qkv.f32",4096*4),("index.f32",640*4)):
                path=capture/case/f"r{rank}-{off}-{field}"
                if path.stat().st_size!=rows*width or hashlib.sha256(path.read_bytes()).hexdigest()!=record["fields"][field]:
                    raise ValueError(path)
                window_extent(media,entries,f"sparse-{case}-{off}-r{rank}-{field}",path,0,rows*width,512*width)
                sectors+=width
    header = f"%define BP_SPARSE_FIRST {base}\n"
    if prepare:
        header += f"%define BP_SPARSE_PREPARED {sectors}\n"
        width = 28*256*4
        for case,off in windows:
            rows = min(512,1094-off)
            ranks = fields["cases"][case][str(off)]
            digests = {r["fields"]["prepared.f32"] for r in ranks}
            path = capture/case/f"r0-{off}-prepared.f32"
            if len(ranks)!=4 or digests!={hashlib.sha256(path.read_bytes()).hexdigest()} or path.stat().st_size!=rows*width:
                raise ValueError("the checked ranks require one common prepared Q/K/V reference")
            window_extent(media,entries,f"prepared-{case}-{off}",path,0,rows*width,512*width)
            sectors += width
    if attention_output:
        header += f"%define BP_SPARSE_ATTN_FIRST {sectors}\n"
        for case,off in windows:
            rows = min(512,1094-off)
            for rank,item in enumerate(fields["cases"][case][str(off)]):
                [ops] = [v["launches"] for v in schedules["cases"][case] if (v["layer"],v["position"],v["rank"])==(3,off,rank)]
                geometry = ((12,"k_qxlocal16E",3,16,256,0),(14,"k_qsa_attn_tc2ILi2ELb1E",12,(rows+31)//32,128,50688),
                            (15,"k_xsend16E",3,16,256,0),(17,"k_qsa_comb16E",6,rows,256,0),
                            (18,"k_x_to_r8",rows,1,96,0),(19,"k_rows_qE",(rows+127)//128,20,256,101376))
                for i,symbol,x,y,threads,shared in geometry:
                    op = ops[i]
                    if symbol not in op["symbol"] or (op["grid"],op["block"],op["dynamic_shared"])!=([x,y,1],[threads,1,1],shared):
                        raise ValueError("unsupported sparse attention launch")
                for field,width in (("attention.f32",24*258*4),("combined.bf16",6*256*2),("partial.f32",2560*4)):
                    path = capture/case/f"r{rank}-{off}-{field}"
                    if path.stat().st_size!=rows*width or hashlib.sha256(path.read_bytes()).hexdigest()!=item["fields"][field]:
                        raise ValueError(path)
                    window_extent(media,entries,f"attn-{case}-{off}-{rank}-{field}",path,0,rows*width,512*width)
                    sectors += width
    (fixture/"bp_sparse_sectors.inc").write_text(header)
    if through_layer is not None:
        with (fixture/"bp_sparse_sectors.inc").open("a") as f:
            f.write(f"%define BP_THROUGH_LAYER {through_layer}\n%define BP_LAYER_INPUTS {sectors}\n")
        layers = range(4,min(through_layer+2,48))
        names = ["bsa_next_names: dd "+",".join(f"bsa_l{li}-bsa_next_names" for li in layers)]
        names.extend(f'bsa_l{li}: db "QFN BATCH L{li}INPUT prompt=",0' for li in layers)
        (fixture/"bp_layer_names.inc").write_text("\n".join(names)+"\n")
        for case,off in windows:
            plans = {(p["layer"],p["rank"]):p["launches"] for p in schedules["cases"][case] if p["position"]==off}
            for li in layers:
                if li<=through_layer and li%4==3 and any(plans[li,r]!=plans[3,r] for r in range(4)):
                    raise ValueError(f"sparse launch schedule changed at layer {li}")
                rows = min(512,1094-off)
                path = attention/case/f"L{li}-{off}.bf16"
                digest = inputs["cases"][case][li][str(off)]["input_bf16"]
                if path.stat().st_size!=rows*5120 or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    raise ValueError(path)
                window_extent(media,entries,f"L{li}-input-{case}-{off}",path,0,rows*5120,512*5120)
                sectors += 5120
    return sectors


def build(disk, src_constants, capture, trace, here, fixture, build_dir, residual=None, ffn=False, router=False, experts=False, later=None, ple_windows=None, next_deltanet=None, owner_mixer=None, owner_experts=None, stream_layer=None, sparse_entry=None, sparse_prepare=False, sparse_attention=False, through_layer=None):
    media = here/"media"
    media.mkdir()
    lines = disk.read_text().splitlines()
    original = [s for s in lines if s.startswith("RW ")]
    sectors = 0
    for line in original:
        m = re.fullmatch(r'RW (\d+) FLAT "([^"/]+)" (\d+)', line)
        if not m or not m[2] or m[2] in (".",".."):
            raise ValueError(line)
        source = (disk.parent/m[2]).resolve(strict=True)
        if (int(m[1]) + int(m[3])) * 512 > source.stat().st_size:
            raise ValueError(source)
        if not (media/m[2]).is_symlink():
            (media/m[2]).symlink_to(source)
        sectors += int(m[1])
    constants=src_constants.read_text()
    definition=f"%define DC_CAPACITY {sectors}\n"
    if constants.count(definition)!=1 or lines.count(original[-1])!=1:
        raise ValueError("model disk capacity differs from firmware")
    first=sectors
    entries=[]
    offsets=[]
    chunks = {0:(capture,trace)}
    if later:
        chunks.update(later)
    windows = [(case,off) for case in ("rank-0","rank-1") for off in chunks]
    for case, off in windows:
        directory, report = chunks[off]
        for rank,record in enumerate(report["cases"][case]):
            rows = 70 if off == 1024 else 512
            if record["rank"]!=rank or record["rows"]!=rows:
                raise ValueError(record)
            start=sectors
            for short,field,size in FIELDS:
                src=(directory/case/f"r{rank}-{field}").resolve(strict=True)
                length = size if short in ("state","hist") else size//512*rows
                if src.stat().st_size!=length or size%512:
                    raise ValueError(src)
                with src.open("rb") as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest()!=record["fields"][field]:
                        raise ValueError(src)
                label = case if off==0 else f"{case}-at{off}"
                name=f"{label}-r{rank}-{short}.bin"
                window_extent(media, entries, name, src, 0, length, size)
                if start==first:
                    offsets.extend([f"%define BD_SEC_{short.upper()} {sectors-start}",
                                    f"%define BD_LEN_{short.upper()} {size}"])
                sectors+=size//512
    if sectors>=2**32:
        raise ValueError("disk exceeds guest sector range")
    offsets += [f"%define BD_FIRST_SECTOR {first}", f"%define BD_RANK_SECTORS {(sectors-first)//(len(windows)*4)}"]
    if residual is not None:
        exit_trace = json.loads((residual/"layer-exit.json").read_text())
        if exit_trace["library_sha256"] != trace["library_sha256"]:
            raise ValueError("residual and DeltaNet captures use different libraries")
        row_bytes = 4*2560*4
        (fixture/"br_fields.inc").write_text(
            f"%define BR_FIRST_SECTOR {sectors}\n%define BR_RESIDUAL_SECTORS {row_bytes}\n")
        for case, off in windows:
            sectors += append_prefill_field(residual, exit_trace, case, "attention-residual.f32", row_bytes, media, entries, row_offset=off)
        if ffn:
            fields = (("INJECT", "ff-inject.f32", 16), ("X", "ff-input.bf16", 5120), ("XH", "ff-input.f16", 5120))
            sectors = append_fields(residual, exit_trace, fields, media, entries, sectors, fixture/"bf_fields.inc", "BF", windows)
        if router:
            fields = (("LOGITS", "router-logits.f32", 528*4), ("IDS", "expert-ids.i32", 40),
                      ("WEIGHTS", "expert-weights.f32", 40), ("SHARED", "shared-weight.f32", 4))
            sectors = append_fields(residual, exit_trace, fields, media, entries, sectors, fixture/"bt_fields.inc", "BT", windows)
        if experts:
            header = [f"%define BJ_FIRST_SECTOR {sectors}", "%define BJ_PART_SECTORS 10240"]
            for case, off in windows:
                for rank in range(4):
                    sectors += append_prefill_field(residual,exit_trace,case,"expert-partial.f32",10240,media,entries,rank=rank,row_offset=off)
            header += [f"%define BJ_EXIT_SECTOR {sectors}"]
            for case, off in windows:
                sectors += append_prefill_field(residual,exit_trace,case,"layer-exit.f32",row_bytes,media,entries,schedule="ple",row_offset=off)
            (fixture/"bj_fields.inc").write_text("\n".join(header)+"\n")
        if ple_windows:
            sectors = append_ple_windows(media,entries,sectors,fixture,windows,*ple_windows,trace["library_sha256"])
        if next_deltanet:
            sectors = append_next_deltanet(media,entries,sectors,fixture,windows,next_deltanet,chunks,ple_windows[1])
        if owner_mixer:
            sectors = append_owner_mixer(media,entries,sectors,fixture,windows,owner_mixer,trace["library_sha256"])
        if owner_experts:
            sectors = append_owner_experts(media,entries,sectors,fixture,windows,owner_experts,owner_mixer,ple_windows[1])
        if stream_layer:
            sectors = append_stream_window(media,entries,sectors,fixture,windows,stream_layer,next_deltanet,ple_windows[1])
        if sparse_entry:
            sectors = append_sparse_entry(media,entries,sectors,fixture,windows,sparse_entry,ple_windows[1],sparse_prepare,sparse_attention,through_layer)
        if sectors >= 2**32:
            raise ValueError("residual disk exceeds guest sector range")
    (fixture/"bd_fields.inc").write_text("\n".join(offsets)+"\n")
    (build_dir/"dc_constants.inc").write_text(constants.replace(definition,f"%define DC_CAPACITY {sectors}\n"))
    index=lines.index(original[-1])+1
    target=media/"deltanet.vmdk"
    if later:
        entries=pack_comparisons(media,entries)
    target.write_text("\n".join(lines[:index]+entries+lines[index:])+"\n")
    return target
