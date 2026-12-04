"""Lay out independent single-row comparisons in layer and logical-rank order."""
from pathlib import Path
import sys


DN = (("attn-x",5120),("attn-xh",5120),("attn-inj",16),("dn-proj",16384),("dn-ab",96),
      ("dn-conv",10240),("dn-recurrent",6144),("dn-normalized",3072),("dn-part",10240))
QSA = (("attn-x",5120),("attn-xh",5120),("attn-inj",16),("qsa-proj",16384),("qsa-index",2560),
       ("qsa-q-row0",6144),("qsa-index-query",2048),("qsa-softmax-part",24768),("qsa-combined",3072),("qsa-part",10240))
MOE = (("attn-sum",10240),("mlp-r",40960),("mlp-inj",16),("mlp-x",5120),("mlp-xh",5120),
       ("expert-ids",40),("expert-weights",40),("expert-shared",4),("job-count",4),
       ("expert-part",10240),("expert-sum",10240),("exit",40960))
HEAD = (("head-x",5120),("head-logits",62080*4),("head-pairs",8),("head-ids",4))


def pack(trace, target):
    target.mkdir()
    def record(layer, rank, fields):
        block = bytearray()
        for name, size in fields:
            path = trace / f"L{layer:02d}-r{rank}-{name}.bin"
            raw = path.read_bytes()
            if len(raw) != size:
                raise ValueError(path)
            block.extend(raw)
        return block
    stride = max(sum(n for _,n in DN),sum(n for _,n in QSA))
    with (target/"ct_layers.bin").open("xb") as out:
        for layer in range(48):
            for rank in range(4):
                out.write(record(layer,rank,QSA if layer%4==3 else DN).ljust(stride,b"\x00"))
                out.write(record(layer,rank,MOE))
    with (target/"ct_head.bin").open("xb") as out:
        for rank in range(4):
            out.write(record(48,rank,HEAD))
    ple = {bytes(record(1,r,(("after-ple",40960),))) for r in range(4)}
    if len(ple) != 1:
        raise ValueError("PLE injection differs across ranks")
    (target/"ct_ple.bin").write_bytes(ple.pop())
    lines = [f"%define CT_FM_START {stride}",f"%define CT_STRIDE {stride + sum(n for _,n in MOE)}",
             f"%define CT_HEAD_STRIDE {sum(n for _,n in HEAD)}"]
    for fields, prefix in ((QSA, "CT_QS"), (MOE, "CT_FM")):
        offset = 0
        for name, n in fields:
            lines.append(f"%define {prefix}_{name.upper().replace('-', '_')} {offset}")
            offset += n
    (target / "ct_fields.inc").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    pack(*(Path(arg) for arg in sys.argv[1:]))
