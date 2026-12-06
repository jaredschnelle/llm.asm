"""Pack the first chained draft attention row observed at the stock QSA consumer."""
import hashlib
import json
from pathlib import Path

from prefill_attention_combine import HEADER
from prefill_ffn_replay import chained_rank_references, final_references
from prefill_chain_projection import head_positions

FIELDS = ((105,"injection",16,4),(106,"x",5120,2),(107,"xh",5120,2))


def pack_rows(path,capture,stock,length,stage,upstream,fields,validate,second=False):
    from check_prefill_expert_residual import checked_file

    if stock.get(stage+"_errors"):
        raise ValueError(f"Stock {stage} capture failed")
    data=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        state=stock["cases"][name]
        folder=capture/(name+"-"+stage.replace("_","-"))
        report=validate(folder,capture/(name+"-"+upstream.replace("_","-")),state[upstream])
        if report!=state.get(stage) or report["positions"][0]!=length:
            raise ValueError(f"Changed {stage} receipt for {name}")
        for pos in report["positions"][:2 if second else 1]:
            for rank in range(4):
                for depth,field,size,_ in fields:
                    row=checked_file(folder,report,f"r{rank}-p{pos}-{field}")
                    data.extend(HEADER.pack(case,pos,depth,rank,1,size)+row)
    path.write_bytes(data)
    return str(path.resolve()),hashlib.sha256(data).hexdigest()


HEAD_FIELDS = ((108,"qkv",16384,4),(109,"index",2560,4))


def install(build,capture,stock,length,second=False):
    from check_prefill_chain_mixer import validate
    return pack_rows(build/"cm_samples.ref",capture,stock,length,"prefill_chain_mixer",
                     "prefill_chain_projection",FIELDS,validate,second)


def install_heads(build,capture,stock,length,second=False):
    from check_prefill_chain_heads import validate
    from prefill_final_mixer import attention_macro
    kernels=json.loads((Path(__file__).resolve().parent.parent/"mtp/attention-guest-check.json").read_bytes())
    pins=kernels["verified_stock_kernel_sha256"]
    for name,stock_name in (("zh_gemv.sass","mp-gemv.bin"),("gate.sass","gate.sass")):
        if hashlib.sha256((build/name).read_bytes()).hexdigest()!=pins[stock_name]:
            raise ValueError(f"Changed chained attention projection program {name}")
    (build/"cq_dispatch.inc").write_text(attention_macro("ma_project_heads"))
    return pack_rows(build/"cq_samples.ref",capture,stock,length,"prefill_chain_heads",
                     "prefill_chain_mixer",HEAD_FIELDS,validate,second)


def head_references(config):
    yield from final_references(config,"chain_heads",HEAD_FIELDS,"chained attention projection",
                                positions=head_positions(config))


def references(config):
    yield from final_references(config,"chain_mixer",FIELDS,"chained attention mixer",
                                positions=head_positions(config))


FFN_FIELDS=((119,"injection",16,4),(120,"x",5120,2),(121,"xh",5120,2))


def install_ffn(build,capture,stock,length,*,second=False):
    from check_prefill_chain_ffn import validate
    from prefill_ffn_replay import WEIGHT_HASH
    if hashlib.sha256((build/"pf_weights.bin").read_bytes()).hexdigest()!=WEIGHT_HASH:
        raise ValueError("Changed chained FFN mixer weights")
    return pack_rows(build/"cf_samples.ref",capture,stock,length,"prefill_chain_ffn",
                     "prefill_chain_residual",FFN_FIELDS,validate,second=second)


def ffn_references(config):
    yield from chained_rank_references(config,"chain_ffn",FFN_FIELDS,"chained FFN mixer",
                                       config.get("second_chain_ffn",False))
