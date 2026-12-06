"""Check the two one-row balanced draft heads against the final mixer and host handoff."""
import hashlib
import struct
from check_prefill_expert_residual import checked_file
from check_prefill_final_head import verify_balanced_head


def validate(folder,mixer_folder,mixer,handoff_folder,handoff,media):
    positions = handoff["chained_positions"]
    proposals = handoff["proposals"]
    if (len(positions)!=2 or positions[1]!=positions[0]+1 or len(proposals)!=3 or
            positions!=mixer["positions"] or mixer["rank_rows"]!=8):
        raise ValueError("Incomplete chained mixer or proposal handoff")
    hashes,rows={},[]
    for index,pos in enumerate(positions):
        def read(rank,field,size):
            name=f"r{rank}-p{pos}-{field}"
            raw=(folder/name).read_bytes()
            if len(raw)!=size:
                raise ValueError(f"Wrong balanced head field size at {name}")
            hashes[name]=hashlib.sha256(raw).hexdigest()
            return raw

        def activation(rank):
            prefix=f"r{rank}-p{pos}-"
            expected=struct.pack("<2i",*proposals[index:index+2])
            if checked_file(handoff_folder,handoff,prefix+"chain-ids")!=expected:
                raise ValueError(f"Draft head differs from the host token handoff at {prefix}")
            return checked_file(mixer_folder,mixer,prefix+"head-input")

        row=verify_balanced_head(read,activation,proposals[index+1],media)
        rows.append(dict(position=pos,**row))
    if set(hashes)!={f.name for f in folder.iterdir()}:
        raise ValueError("Unexpected chained draft head capture")
    return dict(rows=rows,compared_logits=sum(row["compared_logits"] for row in rows),file_sha256=hashes)
