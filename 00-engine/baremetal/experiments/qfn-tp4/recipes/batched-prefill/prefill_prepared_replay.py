"""Stage the draft prefill preparation program, norms, and request-local cache strides."""
import hashlib
import json
from pathlib import Path
import struct


def install(build, sources, stock, capture, length, outputs):
    from verify_mtp_live_cache import reply_horizon

    kernels,media=sources
    recipe=Path(__file__).resolve().parents[1]/"mtp"
    pin=json.loads((recipe/"prefill-prepare-kernel.json").read_bytes())["kernels"]["mtp_prefill_prepare"]
    code=(kernels/"mtp_prefill_prepare.sass").read_bytes()
    if hashlib.sha256(code).hexdigest()!=pin["sha256"]:
        raise ValueError("Draft prefill preparation kernel changed")
    layout=json.loads((media/"draft-layout.json").read_bytes())
    field=layout["fields"]["MTP-qsa-norms.bf16"]
    offset=(field["sector"]-layout["base_sectors"])*512
    if offset<0 or field["bytes"]!=1536:
        raise ValueError("Invalid draft norm extent")
    with (media/"draft-weights.bin").open("rb") as image:
        image.seek(offset)
        norms=image.read(1536)
    norm_pin=json.loads((recipe/"cache-prep-check.json").read_bytes())["norm_sha256"]
    if hashlib.sha256(norms).hexdigest()!=norm_pin or field["sha256"]!=norm_pin:
        raise ValueError("Draft normalization weights changed")

    horizon=reply_horizon(length,outputs)
    packed=bytearray()
    for name in ("rank-0","rank-1"):
        case=stock["cases"][name]
        covered=[0]*horizon
        if len(case["layouts"])!=4:
            raise ValueError("Expected four stock draft cache layouts")
        for rank,layout in enumerate(case["layouts"]):
            period,start,width,backing=layout
            if not 0<=start<start+width<=period or backing not in (0,1):
                raise ValueError("Invalid draft cache ownership")
            for step in (0,1):
                filename=f"s{step}-r{rank}-layout"
                raw=(capture/name/filename).read_bytes()
                if (raw!=struct.pack("<4i",*layout)
                        or hashlib.sha256(raw).hexdigest()!=case["file_sha256"][filename]):
                    raise ValueError("Stock draft cache layout differs from the capture")
            owned=[p for p in range(horizon) if start<=p%period<start+width]
            slots=max(1,len(owned))
            if slots>1106:
                raise ValueError("Draft prefill exceeds the reserved persistent cache")
            for p in owned:
                covered[p]+=1
            packed.extend(struct.pack("<4i",period,start,width,slots))
        if any(count!=1 for count in covered):
            raise ValueError("Draft cache ownership must cover every requested position exactly once")
    (build/"pp_norm.bin").write_bytes(norms)
    (build/"pp_prepare.sass").write_bytes(code)
    (build/"pp_layout.bin").write_bytes(packed)
    (build/"pp_kernel.inc").write_text(f'%define MTP_PREFILL_PREPARE_REGS {pin["registers"]}\n'
                                      f'%define MTP_PREFILL_PREPARE_SHARED {pin["shared_bytes"]}\n')
