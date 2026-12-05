"""Pack and compare the four rank-local cache planes at the end of draft prefill."""
import hashlib
import math
from pathlib import Path
import struct
from typing import NamedTuple

PLANES=(("k",512),("v",512),("ks",8),("vs",8))
HEADER=struct.Struct("<8I")


class CacheLayout(NamedTuple):
    period: int
    first: int
    width: int
    capacity: int
    length: int

    def slot(self, token):
        local=token%self.period-self.first
        if 0<=local<self.width:
            return token//self.period*self.width+local
        return None

    def count(self, length):
        complete,tail=divmod(length,self.period)
        return complete*self.width+min(self.width,max(0,tail-self.first))

    def validate(self, horizon):
        if (not 0<=self.first<self.first+self.width<=self.period or
                not 1<=self.length<=horizon or not 1<=self.capacity<=1106 or
                self.capacity!=max(1,self.count(horizon))):
            raise ValueError("Invalid prefill cache layout or capacity")

    def describe(self, byte, actual, expected):
        for name,width in PLANES:
            extent=self.capacity*width
            if byte<extent:
                slot,lane=divmod(byte,width)
                pos=slot//self.width*self.period+self.first+slot%self.width
                row=f"token {pos}" if pos<self.length else f"unused slot {slot}"
                return f"{name} plane, {row}, byte {lane}, expected 0x{expected:02x}, got 0x{actual:02x}"
            byte-=extent
        raise ValueError("Cache difference outside the reserved planes")


def pack_cache(path, stock, capture, layout_path, length, outputs):
    from verify_mtp_live_cache import reply_horizon
    from verify_mtp_cache import encode_fp8
    import numpy as np

    horizon=reply_horizon(length,outputs)
    layouts=list(struct.iter_unpack("<4i",layout_path.read_bytes()))
    if len(layouts)!=8:
        raise ValueError("Expected two four-rank prefill layouts")
    packed=bytearray()
    for case in range(2):
        name=f"rank-{case}"
        report=stock["cases"][name]
        for rank in range(4):
            layout=CacheLayout(*layouts[case*4+rank],length)
            layout.validate(horizon)
            if list(layout[:3])!=report["layouts"][rank][:3]:
                raise ValueError("Prefill cache stripe differs from stock")
            used=layout.count(length)
            packed.extend(HEADER.pack(case,rank,length,horizon,*layout[:4]))
            planes={}
            for field,width in PLANES:
                filename=f"s0-r{rank}-prefix-{field}"
                raw=(capture/name/filename).read_bytes()
                if (len(raw)!=used*width or
                        hashlib.sha256(raw).hexdigest()!=report["file_sha256"].get(filename)):
                    raise ValueError(f"Changed stock cache extent or digest for {name}/{filename}")
                if width==8:
                    valid=all(math.isfinite(v) and v>0 for v, in struct.iter_unpack("<f",raw))
                else:
                    valid=raw.count(b'\x7f')==0 and raw.count(b'\xff')==0
                if not valid:
                    raise ValueError(f"Invalid stock cache values in {name}/{filename}")
                planes[field]=raw
                packed.extend(raw)
                packed.extend(bytes((layout.capacity-used)*width))
            # Bind the saved prefix to the observed, pre-quantization endpoints.
            for tile in report["prefill_prepared"]["tiles"]:
                if tile["rank"]!=rank:
                    continue
                pos=tile["position"]
                tokens=sorted({pos,pos+tile["rows"]-1})
                filename=f"r{rank}-p{pos}-prepared-kv"
                raw=(capture/(name+"-prefill-prepared")/filename).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=report["prefill_prepared"]["file_sha256"].get(filename):
                    raise ValueError(f"Changed prepared heads for {name}/{filename}")
                heads=np.frombuffer(raw,"<f4").reshape(len(tokens),4,256)
                for i,token in enumerate(tokens):
                    slot=layout.slot(token)
                    if slot is None:
                        continue
                    codes,scales=encode_fp8(heads[i:i+1])
                    captured=b"".join(planes[field][slot*w:(slot+1)*w] for field,w in PLANES)
                    if captured!=codes.tobytes()+scales.tobytes():
                        raise ValueError(f"Stock cache disagrees with prepared heads at {name}, rank {rank}, token {token}")
    path.write_bytes(packed)
    return str(path.resolve()),hashlib.sha256(packed).hexdigest()


def cache_references(config):
    blob=Path(config["cache_file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=config["cache_sha256"]:
        raise ValueError("Changed prefill cache reference")
    view=memoryview(blob)
    offset=0
    for case in range(2):
        for rank in range(4):
            if len(view)-offset<HEADER.size:
                raise ValueError("Short prefill cache header")
            req,gpu,length,horizon,period,first,width,capacity=HEADER.unpack_from(view,offset)
            if (req,gpu,length,horizon)!=(case,rank,config["cache_length"],config["cache_horizon"]):
                raise ValueError("Wrong prefill cache prompt, rank or horizon")
            layout=CacheLayout(period,first,width,capacity,length)
            layout.validate(horizon)
            offset+=HEADER.size
            size=capacity*1040
            if len(view)-offset<size:
                raise ValueError("Short prefill cache payload")
            yield (case,length-1,64,rank,1,size),"draft cache",layout,view[offset:offset+size]
            offset+=size
    if offset!=len(view):
        raise ValueError("Trailing prefill cache bytes")
