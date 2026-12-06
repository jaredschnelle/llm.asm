"""Bind each chained final-mixer residual and activation to the carry and next head."""
import hashlib
import struct
from check_prefill_expert_residual import checked_file
from verify_mtp_final import check_precisions


def validate(folder, carry_folder, carry):
    positions = carry["positions"]
    if len(positions) != 2 or positions[1] != positions[0]+1 or carry["rank_rows"] != 8:
        raise ValueError("Incomplete chained carry")
    hashes = {}
    for pos in positions:
        replicas = {}
        for rank in range(4):
            prefix = f"r{rank}-p{pos}-"
            def read(field, size):
                name = prefix+field
                data = (folder/name).read_bytes()
                if len(data) != size or data != replicas.setdefault(field,data):
                    raise ValueError(f"Size or replica mismatch at {name}")
                hashes[name] = hashlib.sha256(data).hexdigest()
                return data
            if read("residual",40960) != checked_file(carry_folder,carry,prefix+"carry"):
                raise ValueError(f"Final mixer consumed a different residual at {prefix}")
            if struct.unpack("<I",read("prefetch",4))[0] not in (0,1):
                raise ValueError(f"Unknown mid kernel at {prefix}")
            x = read("x",5120)
            check_precisions(x,read("xh",5120))
            if x != read("head-input",5120):
                raise ValueError(f"Draft head received a different activation at {prefix}")
    if set(hashes) != {p.name for p in folder.iterdir()}:
        raise ValueError("Unexpected chained final mixer observation")
    return dict(positions=positions,rank_rows=8,file_sha256=hashes)
