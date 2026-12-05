"""Build the draft expert dispatch plan and verify the live descriptors and routing lists."""
import hashlib
import json
from pathlib import Path
import struct

from prefill_attention_combine import HEADER

GROUP_BASE = 0x2028000000
MAX_JOBS = 3072
FIELDS = ((84, "count"), (85, "descriptors"), (86, "routing lists"))


class JobLists:
    def __init__(self, rows, counts, slots):
        if (rows <= 0 or len(counts) != 513 or counts[-1] != rows or
                any(type(c) is not int or not 0 <= c <= rows for c in counts) or sum(counts) != 11 * rows):
            raise ValueError("Invalid expert row counts")
        self.rows = rows
        self.counts = counts
        self.slots = slots

    def compare(self, actual, expected):
        n = 11 * self.rows
        size = (2*n + (10*self.rows if self.slots else 0)) * 4
        if len(actual) != size or len(expected) != size:
            raise ValueError("Wrong guest expert row-list extent")
        tokens = struct.unpack_from(f"<{n}i", actual)
        ref_tokens = struct.unpack_from(f"<{n}i", expected)
        weights = struct.unpack_from(f"<{n}I", actual, 4*n)
        ref_weights = struct.unpack_from(f"<{n}I", expected, 4*n)
        permutation = [-1]*n if self.slots else None
        start = 0
        for expert, count in enumerate(self.counts):
            end = start + count
            if expert == 512:
                if tokens[start:end] != ref_tokens[start:end] or weights[start:end] != ref_weights[start:end]:
                    return "shared expert tokens or weights differ"
            else:
                # Atomic insertion permits independent row order within each expert.
                ref_index = {ref_tokens[j]: j for j in range(start, end)}
                for i in range(start, end):
                    j = ref_index.pop(tokens[i], None)
                    if j is None or weights[i] != ref_weights[j]:
                        return f"expert {expert}, token {tokens[i]} has a missing, duplicate or incorrect weight"
                    if self.slots:
                        permutation[i] = j
            start = end
        if self.slots:
            for i, ((a,), (e,)) in enumerate(zip(struct.iter_unpack("<i", actual[8*n:]),
                                                  struct.iter_unpack("<i", expected[8*n:]), strict=True)):
                if not (a == e == -1 or 0 <= a < 10*self.rows and e >= 0 and permutation[a] == e):
                    return f"inverse slot differs for token {i//10}, choice {i%10}"
        return None


def install(build, capture, stock, expert_gate=False, expert_down=None):
    import numpy as np
    from check_prefill_jobs import validate
    from verify_batch_experts import GROUP_BYTES, GU_Q, GU_S, DN_Q

    for name, digest in (("bp_jobs.sass", "da358d4aa01b8bbce84d574e983a8aeb80a5b87fb8c6dfa4ca8757df269ec109"),
                         ("bp_jobs_cb2.bin", "a02ae51509464de11084e34346a86574191b861de2cb5cf064661b459c9bc9e4")):
        if hashlib.sha256((build/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed draft expert job kernel or literal")
    if expert_gate:
        for file, digest in (("bp_gu.sass","e3663366ecb9bd8866b9c78a2eb1813adbd74d9741038192014ef707577253bc"),
                             ("bp_gu_cb2.bin","bde9d4280025d3c6c44beb61e3f4e32942f9eadc896d4dcdc1cfd2172d51a0a0")):
            if hashlib.sha256((build/file).read_bytes()).hexdigest() != digest:
                raise ValueError("Unexpected gate/up kernel or constant bank")
    if expert_down:
        from prefill_expert_down import kernels, partition
        kernels(build,expert_down)
    tokens = []
    maps, plan, geometry, payload = {}, [], [], bytearray()
    for case in range(2):
        name = f"rank-{case}"
        report = stock["cases"][name]
        folder = capture/(name+"-prefill-jobs")
        receipt = validate(folder, capture/(name+"-prefill-router"), report["prefill_router"])
        if receipt != report["prefill_jobs"]:
            raise ValueError(f"Changed stock expert job receipt for {name}")

        def read(key):
            data = (folder/key).read_bytes()
            if hashlib.sha256(data).hexdigest() != receipt["file_sha256"][key]:
                raise ValueError(f"Changed stock expert job input {key}")
            return data

        for part in sorted(receipt["partitions"], key=lambda p: (p["rank"], p["position"])):
            rank, pos, rows, jobs, slots = (part[k] for k in ("rank","position","rows","jobs","inverse_slots"))
            prefix = f"r{rank}-p{pos}-"
            mapping = read(prefix+"map")
            if maps.setdefault(rank, mapping) != mapping:
                raise ValueError("Expert placement changed within a rank")
            local = np.frombuffer(mapping, "<i4")
            descriptors = bytearray()
            for group, offset, count, activation, groups in struct.iter_unpack("<5i", read(prefix+"jobs")):
                if not 0 <= group < len(local) or local[group] < 0:
                    raise ValueError("Invalid expert group in stock job")
                base = GROUP_BASE + int(local[group])*GROUP_BYTES
                descriptors.extend(struct.pack("<4Q4i", base, base+GU_Q, base+GU_Q+GU_S,
                                               base+GU_Q+GU_S+DN_Q, offset, count, activation, groups))
            if not 0 < jobs <= MAX_JOBS or len(descriptors) != 48*jobs:
                raise ValueError("Unsupported draft expert job count")
            lists = read(prefix+"tokens") + read(prefix+"weights")
            if slots:
                lists += read(prefix+"inverse")
            counts = np.bincount(np.frombuffer(read(prefix+"ids"), "<i4"), minlength=512).tolist()+[rows]
            geometry.append([case, rank, pos, rows, jobs, slots, counts])
            for (depth, _), raw in zip(FIELDS, (struct.pack("<I", jobs), descriptors, lists), strict=True):
                payload.extend(HEADER.pack(case,pos,depth,rank,1,len(raw))+raw)
            record = [case,rank,pos,rows,jobs,int(slots),len(lists),int((local>=0).sum())]
            if expert_gate:
                bound, activation = part["grid_bound"], part["activation_rows"]
                if not jobs <= bound <= 0x3fffffff or not 1 <= activation <= rows*11*2:
                    raise ValueError("Invalid draft gate/up launch or activation extent")
                record.extend((bound,activation))
            if expert_down:
                extra, sampled = partition(capture,case,report,part,tokens,payload)
                record.extend(extra)
                geometry[-1].append(sampled)
            plan.append("    dd "+",".join(map(str,record)))
    (build/"fj_plan.inc").write_text("\n".join(plan)+"\n")
    # pm_upload transfers complete qwords. Include the final shared-expert index.
    (build/"fj_maps.bin").write_bytes(b"".join(maps[r]+bytes(4) for r in range(4)))
    config = {}
    if expert_down:
        (build/"fd_tokens.bin").write_bytes(struct.pack(f"<{len(tokens)}I",*tokens))
        config["expert_down"] = True
    for key, name, blob in (("expert_jobs", "fj_samples.ref", payload),
                            ("expert_job_counts", "fj_counts.json", json.dumps(geometry).encode())):
        path = build/name
        path.write_bytes(blob)
        config[key+"_file"] = str(path.resolve())
        config[key+"_sha256"] = hashlib.sha256(blob).hexdigest()
    return config


def references(config):
    def checked(key):
        data = Path(config[key+"_file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != config[key+"_sha256"]:
            raise ValueError("Corrupt staged draft expert job references")
        return data

    data = memoryview(checked("expert_jobs"))
    geometry = json.loads(checked("expert_job_counts"))
    cursor = 0
    length = config["ffn_length"]
    next_pos = {(case, rank): 0 for case in range(2) for rank in range(4)}
    previous = (-1, -1)
    for entry in geometry:
        if len(entry)!=7+int(bool(config.get("expert_down"))):
            raise ValueError("Invalid staged draft expert record")
        case, rank, pos, rows, jobs, slots, counts = entry[:7]
        key = case, rank
        if (key not in next_pos or key < previous or next_pos[key] != pos or not 0 < rows <= length-pos or
                not 0 < jobs <= MAX_JOBS or type(slots) is not bool):
            raise ValueError("Invalid staged draft expert partition")
        previous, next_pos[key] = key, pos+rows
        comparison = JobLists(rows, counts, slots)
        for (depth, name), size in zip(FIELDS, (4, 48*jobs, rows*(128 if slots else 88)), strict=True):
            header = (case,pos,depth,rank,1,size)
            end = cursor+HEADER.size+size
            if end > len(data) or HEADER.unpack_from(data, cursor) != header:
                raise ValueError("Invalid staged draft expert job endpoint")
            raw = data[cursor+HEADER.size:end]
            if depth == 84 and struct.unpack("<I", raw)[0] != jobs:
                raise ValueError("Staged draft expert job count disagrees with descriptors")
            yield header, "draft expert job "+name, comparison if depth == 86 else 4, raw
            cursor = end
        if config.get("expert_down"):
            tokens = entry[7]
            if not tokens or tokens!=sorted(set(tokens)) or tokens[0]<pos or tokens[-1]>=pos+rows:
                raise ValueError("Invalid staged draft partial positions")
            for token in tokens:
                header = case,token,87,rank,1,10240
                end = cursor+HEADER.size+10240
                if end>len(data) or HEADER.unpack_from(data,cursor)!=header:
                    raise ValueError("Invalid staged draft expert partial")
                yield header,"draft expert FP32 partial",4,data[cursor+HEADER.size:end]
                cursor=end
    if cursor != len(data) or any(pos != length for pos in next_pos.values()):
        raise ValueError("Incomplete staged draft expert job coverage")
