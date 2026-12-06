"""Replay observed draft FFN calls after the complete post-attention residual is resident."""
import hashlib
from pathlib import Path
import struct

from prefill_attention_combine import HEADER

FIELDS = ((73,"inj",16,4),(74,"x",5120,2),(75,"xh",5120,2))
WEIGHT_HASH = "8aabf5563d8540f3c1dac6e0a48d0186fcce1cba6bbc1a7631dbf745696ae569"


def install(build, capture, stock, length, weights):
    from check_prefill_ffn_mixer import validate
    from prefill_mixer_replay import DOWN, FX, MID, UP, WEIGHT_BYTES

    raw = weights.read_bytes()
    if len(raw)!=WEIGHT_BYTES or hashlib.sha256(raw).hexdigest()!=WEIGHT_HASH:
        raise ValueError("Draft FFN mixer weight pack differs from the stock loader")
    if stock.get("prefill_ffn_mixer_errors"):
        raise ValueError("Stock FFN mixer capture failed")
    plan, reads, refs = [], [], bytearray()
    final_window = (length-1)//512*512
    for case in range(2):
        name = f"rank-{case}"
        state = stock["cases"][name]
        folder = capture/(name+"-prefill-ffn-mixer")
        residual = state["prefill_attention_residual"]
        if residual["prompt_length"]!=length:
            raise ValueError("FFN residual uses a different prompt length")
        checked = validate(folder,capture/(name+"-prefill-attention-residual"),residual)
        if checked != state.get("prefill_ffn_mixer"):
            raise ValueError(f"Changed stock FFN mixer receipt for {name}")
        packed = {}
        for call in checked["calls"]:
            rank,pos,n = (call[k] for k in ("rank","position","rows"))
            if not 0<=pos<pos+n<=length:
                raise ValueError("FFN call exceeds resident rows")
            fixed = call["family"]=="pf2-fixed-point"
            ops = call["launches"]
            if [op["kernel"] for op in ops]!=([DOWN,FX,FX,MID,UP] if fixed else [DOWN,MID,UP]):
                raise ValueError("Unsupported FFN mixer program")
            flags = int(fixed)|2|(4 if call["packed"] else 0)
            packed[rank,pos] = call["packed"]
            plan.append(f"    dd {case},{final_window},{rank},{n},{flags},{ops[-1]['grid'][1]}")
            plan.append(f"    dq PF_R+{pos*40960},PF_INJ+{pos*16},PF_X+{pos*5120},PF_XH+{pos*5120}")
        samples = []
        for tile in checked["tiles"]:
            rank = tile["rank"]
            for depth,field,size,_ in FIELDS:
                if field=="xh" and not packed[rank,tile["call_position"]]:
                    continue
                key = f"r{rank}-p{tile['unit_position']}-{field}"
                data = (folder/key).read_bytes()
                if hashlib.sha256(data).hexdigest()!=checked["file_sha256"][key]:
                    raise ValueError(f"Changed FFN mixer endpoint at {key}")
                for i,token in enumerate(sorted({tile["first"],tile["last"]})):
                    samples.append((rank,token,depth,size,data[i*size:(i+1)*size]))
        for rank,token,depth,size,data in sorted(samples):
            base = {73:"PF_INJ",74:"PF_X",75:"PF_XH"}[depth]
            reads.append(f"    dd {case},{rank},{token},{depth},{size},0\n    dq {base}+{token*size}")
            refs.extend(HEADER.pack(case,token,depth,rank,1,size)+data)
    (build/"pf_plan.inc").write_text("\n".join(plan)+"\n")
    (build/"pf_reads.inc").write_text("\n".join(reads)+"\n")
    (build/"pf_weights.bin").write_bytes(raw)
    path = build/"pf_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()), hashlib.sha256(refs).hexdigest()


def final_references(config,key,layout,label,positions=None):
    data = Path(config[key+"_file"]).read_bytes()
    if not data or hashlib.sha256(data).hexdigest()!=config[key+"_sha256"]:
        raise ValueError(f"Corrupt staged {label} references")
    offset = 0
    if positions is None:
        positions=range(config["ffn_length"])
    fields = {d:(name,n,item) for d,name,n,item in layout}
    view = memoryview(data)
    while offset < len(data):
        if len(data)-offset<HEADER.size:
            raise ValueError(f"Incomplete staged {label} header")
        header = HEADER.unpack_from(data,offset)
        case,token,depth,rank,rows,size = header
        if (case>=2 or token not in positions or rank>=4 or rows!=1 or
                depth not in fields or fields[depth][1]!=size or offset+HEADER.size+size>len(data)):
            raise ValueError(f"Invalid staged {label} endpoint")
        offset += HEADER.size
        field,_,item = fields[depth]
        yield header, label+" "+field, item, view[offset:offset+size]
        offset += size


def chained_rank_references(config,key,layout,label,second):
    """Require every requested field from each rank and position for both prompts."""
    length=config["ffn_length"]
    positions=range(length,length+1+int(second))
    rows=final_references(config,key,layout,label,positions=positions)
    for case in range(2):
        for pos in positions:
            for rank in range(4):
                for depth,_,size,_ in layout:
                    item=next(rows,None)
                    if item is None or item[0]!=(case,pos,depth,rank,1,size):
                        raise ValueError(f"Missing or out-of-order {label} result")
                    yield item
    if next(rows,None) is not None:
        raise ValueError(f"Unexpected trailing {label} result")


def references(config):
    yield from final_references(config,"ffn_mixer",FIELDS,"draft FFN")
