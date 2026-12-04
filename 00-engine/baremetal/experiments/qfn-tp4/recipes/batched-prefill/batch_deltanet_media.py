"""Extend the read-only decode disk with the pinned DeltaNet comparison tensors."""
import hashlib
from pathlib import Path
import re


FIELDS = (("gate", "ab-gates.f32", 512*24*4), ("conv", "convolution.f32", 512*2560*4),
          ("hist", "history.f32", 3*2560*4), ("qk", "qk.f32", 512*2*4*128*4),
          ("gb", "decay-beta.f32", 512*24*4), ("state", "state.f32", 12*128*128*4),
          ("rec", "recurrent.f32", 512*1536*4), ("ab", "normalized.bf16", 512*1536*2),
          ("part", "partial.f32", 512*2560*4))


def build(disk, src_constants, capture, trace, here, fixture, build_dir):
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
    (fixture/"bd_fields.inc").write_text("\n".join(offsets)+"\n")
    (build_dir/"dc_constants.inc").write_text(constants.replace(definition,f"%define DC_CAPACITY {sectors}\n"))
    index=lines.index(original[-1])+1
    target=media/"deltanet.vmdk"
    target.write_text("\n".join(lines[:index]+entries+lines[index:])+"\n")
    return target
