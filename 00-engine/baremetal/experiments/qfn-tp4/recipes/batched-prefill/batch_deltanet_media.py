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


def append_prefill_field(residual, exit_trace, case, field, row_bytes, media, entries, rank=None, schedule="moe"):
    records = exit_trace["cases"][case]
    if [r["rank"] for r in records] != list(range(4)) or (rank is None and len({r["fields"][field] for r in records}) != 1):
        raise ValueError(f"inconsistent rank capture for {field}")
    index = 0 if rank is None else rank
    segments = records[index]["segments"][schedule]
    if segments[0][0] != 0 or segments[0][2] < 512:
        raise ValueError("incomplete first batch segment")
    digest = hashlib.sha256()
    for offset, _, n in segments:
        src = residual/case/f"r{index}-{offset}-{field}"
        if src.stat().st_size != n*row_bytes:
            raise ValueError(src)
        with src.open("rb") as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
    if digest.hexdigest() != records[index]["fields"][field]:
        raise ValueError(f"{field} digest mismatch")
    name = f"{case}-{field}.bin" if rank is None else f"{case}-r{index}-{field}.bin"
    (media/name).symlink_to((residual/case/f"r{index}-0-{field}").resolve(strict=True))
    # 512 rows times row_bytes, in 512-byte disk sectors.
    entries.append(f'RW {row_bytes} FLAT "{name}" 0')
    return row_bytes


def append_fields(residual, trace, fields, media, entries, sectors, header_file, prefix):
    header = [f"%define {prefix}_FIRST_SECTOR {sectors}"]
    for case in ("rank-0", "rank-1"):
        start = sectors
        for label, field, row_bytes in fields:
            if case == "rank-0":
                header.append(f"%define {prefix}_{label}_SECTOR {sectors-start}")
            sectors += append_prefill_field(residual, trace, case, field, row_bytes, media, entries)
    header.append(f"%define {prefix}_PROMPT_SECTORS {sectors-start}")
    header_file.write_text("\n".join(header)+"\n")
    return sectors


def build(disk, src_constants, capture, trace, here, fixture, build_dir, residual=None, ffn=False, router=False, experts=False):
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
    for case in ("rank-0","rank-1"):
        for rank,record in enumerate(trace["cases"][case]):
            if record["rank"]!=rank or record["rows"]!=512:
                raise ValueError(record)
            start=sectors
            for short,field,size in FIELDS:
                src=(capture/case/f"r{rank}-{field}").resolve(strict=True)
                if src.stat().st_size!=size or size%512:
                    raise ValueError(src)
                with src.open("rb") as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest()!=record["fields"][field]:
                        raise ValueError(src)
                name=f"{case}-r{rank}-{short}.bin"
                (media/name).symlink_to(src)
                entries.append(f'RW {size//512} FLAT "{name}" 0')
                if start==first:
                    offsets.extend([f"%define BD_SEC_{short.upper()} {sectors-start}",
                                    f"%define BD_LEN_{short.upper()} {size}"])
                sectors+=size//512
    if sectors>=2**32:
        raise ValueError("disk exceeds guest sector range")
    offsets += [f"%define BD_FIRST_SECTOR {first}", f"%define BD_RANK_SECTORS {(sectors-first)//8}"]
    if residual is not None:
        exit_trace = json.loads((residual/"layer-exit.json").read_text())
        if exit_trace["library_sha256"] != trace["library_sha256"]:
            raise ValueError("residual and DeltaNet captures use different libraries")
        row_bytes = 4*2560*4
        (fixture/"br_fields.inc").write_text(
            f"%define BR_FIRST_SECTOR {sectors}\n%define BR_RESIDUAL_SECTORS {row_bytes}\n")
        for case in ("rank-0", "rank-1"):
            sectors += append_prefill_field(residual, exit_trace, case, "attention-residual.f32", row_bytes, media, entries)
        if ffn:
            fields = (("INJECT", "ff-inject.f32", 16), ("X", "ff-input.bf16", 5120), ("XH", "ff-input.f16", 5120))
            sectors = append_fields(residual, exit_trace, fields, media, entries, sectors, fixture/"bf_fields.inc", "BF")
        if router:
            fields = (("LOGITS", "router-logits.f32", 528*4), ("IDS", "expert-ids.i32", 40),
                      ("WEIGHTS", "expert-weights.f32", 40), ("SHARED", "shared-weight.f32", 4))
            sectors = append_fields(residual, exit_trace, fields, media, entries, sectors, fixture/"bt_fields.inc", "BT")
        if experts:
            header = [f"%define BJ_FIRST_SECTOR {sectors}", "%define BJ_PART_SECTORS 10240"]
            for case in ("rank-0","rank-1"):
                for rank in range(4):
                    sectors += append_prefill_field(residual,exit_trace,case,"expert-partial.f32",10240,media,entries,rank=rank)
            header += [f"%define BJ_EXIT_SECTOR {sectors}"]
            for case in ("rank-0","rank-1"):
                sectors += append_prefill_field(residual,exit_trace,case,"layer-exit.f32",row_bytes,media,entries,schedule="ple")
            (fixture/"bj_fields.inc").write_text("\n".join(header)+"\n")
        if sectors >= 2**32:
            raise ValueError("residual disk exceeds guest sector range")
    (fixture/"bd_fields.inc").write_text("\n".join(offsets)+"\n")
    (build_dir/"dc_constants.inc").write_text(constants.replace(definition,f"%define DC_CAPACITY {sectors}\n"))
    index=lines.index(original[-1])+1
    target=media/"deltanet.vmdk"
    target.write_text("\n".join(lines[:index]+entries+lines[index:])+"\n")
    return target
