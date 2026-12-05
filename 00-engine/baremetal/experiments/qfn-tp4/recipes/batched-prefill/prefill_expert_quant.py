"""Attach observed packed expert inputs and their in-place INT8 outputs to the guest verifier."""
import hashlib

from prefill_attention_combine import HEADER
from prefill_ffn_replay import final_references

KERNEL_SHA="903202f16d987ad8dcd7b2cecc616eada1e249b305c1613ade341c520e8868e7"
ROW_BYTES=5120
FIELDS=((81,"xh",5120,2),(82,"quant",2560,1),(83,"scales",320,4))


def install(build,capture,stock,length):
    import numpy as np
    from check_prefill_jobs import validate as check_jobs
    from check_prefill_expert_partials import SAMPLE,validate as check_partials

    if hashlib.sha256((build/"bp_xq.sass").read_bytes()).hexdigest()!=KERNEL_SHA:
        raise ValueError("Unexpected draft expert quantization kernel")
    if stock.get("prefill_job_errors") or stock.get("prefill_expert_partial_errors"):
        raise ValueError("Stock expert capture failed")

    plan,reads,refs=[],{"before":[],"after":[]},bytearray()
    for case in range(2):
        name=f"rank-{case}"
        report=stock["cases"][name]
        router=report["prefill_router"]
        jobs=check_jobs(capture/(name+"-prefill-jobs"),capture/(name+"-prefill-router"),router)
        if jobs!=report.get("prefill_jobs"):
            raise ValueError(f"Changed draft expert job receipt for {name}")
        mixer=report["prefill_ffn_mixer"]
        folder=capture/(name+"-prefill-expert-partials")
        partials=check_partials(folder,capture/(name+"-prefill-ffn-mixer"),mixer,router,jobs)
        if partials!=report.get("prefill_expert_partials"):
            raise ValueError(f"Changed draft expert partial receipt for {name}")
        if (not all(call["packed"] for call in mixer["calls"]) or
            any(p["packed_producer_rows"]!=p["sampled_rows"] for p in partials["partitions"])):
            raise ValueError(f"Missing packed FFN producer for guest expert quantization in {name}")

        samples=[]
        cursor=0
        for part in router["partitions"]:
            pos,n=part["position"],part["rows"]
            if pos!=cursor or not 0<n<=length-pos:
                raise ValueError("Invalid expert quantization partition")
            cursor+=n
            plan.append(f"    dd {case},{n}\n    dq PF_XH+{pos*ROW_BYTES}")
            for rank in range(4):
                key=f"r{rank}-p{pos}-samples"
                raw=(folder/key).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=partials["file_sha256"][key]:
                    raise ValueError(f"Changed expert samples at {key}")
                for row,t in zip(np.frombuffer(raw,SAMPLE),part["tokens"],strict=True):
                    for depth,field,size,_ in FIELDS:
                        samples.append((depth!=81,rank,t,depth,size,row[field].tobytes()))
        if cursor!=length:
            raise ValueError("Incomplete expert quantization coverage")
        for after,rank,t,depth,size,raw in sorted(samples):
            offset=t*ROW_BYTES+(2560 if depth==83 else 0)
            reads["after" if after else "before"].append(f"    dd {case},{rank},{t},{depth},{size},0\n    dq PF_XH+{offset}")
            refs.extend(HEADER.pack(case,t,depth,rank,1,size)+raw)
    for name,lines in {"plan":plan,**reads}.items():
        (build/f"fq_{name}.inc").write_text("\n".join(lines)+"\n")
    path=build/"fq_samples.ref"
    path.write_bytes(refs)
    return str(path.resolve()),hashlib.sha256(refs).hexdigest()


def references(config):
    yield from final_references(config,"expert_quant",FIELDS,"draft expert quantization")
