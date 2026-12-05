"""Instrument the layer-three producer gather and two output kernel submissions."""
import ctypes as ct
import struct

SHAPE = (4*1536*2, 4*2560*4)
RECORD = sum(SHAPE)+16
WEIGHT = 2560*1536*65//64
HOST = 0x1100000000
COMBINE, PROJECT = 0x51530a, 0x51530b
FAULTS = ("gather upload","weight upload","gated head","gated guard","projected output",COMBINE,PROJECT)


class OutputProbe:
    def __init__(self, v, addr, put, partial, fw):
        self.v, self.addr, self.put, self.partial = v,addr,put,partial
        self.kernel = [(fw/"build"/name).read_bytes() for name in ("qs_combine.sass","qsa_w8.sass")]
        # Verify the uploaded source span and contents on every rank.
        self.weights = [bytes([45+r])*WEIGHT for r in range(4)]
        for r,weight in enumerate(self.weights):
            put("qs_out",r*WEIGHT,weight)

    def reset(self, opening, position, layer=3, *, live=False):
        self.check_intermediates=layer==3 and not live
        self.order=[]
        self.live={}
        self.position=position
        self.reference={}
        for r in range(4):
            gate=b"".join(struct.pack("<HH",position+t,r)*(1536//2) for t in range(4))
            projected=b"".join(struct.pack("<II",position+t,r+10)*(2560//2) for t in range(4))
            self.reference[r]=(gate,projected)
            if not self.check_intermediates:
                self.live[r,self.v["MS_AB"]]=bytearray(SHAPE[0]+16)
                self.live[r,self.v["OD_PART"]]=bytearray(SHAPE[1])
            self.put("to_refs",(opening*4+r)*RECORD,gate+b"\xa5"*16+projected)

    def event(self,tag,r,a,b,n,fault):
        v=self.v
        if tag==2 and a==v["MS_ALL"]:
            expected=b"".join(self.partial(k,self.position) for k in range(4))
            assert n==len(expected) and b==self.addr("ms_partials_cpu") and ct.string_at(b,n)==expected
            self.order.append((r,"gather"))
            return int(fault!="gather upload")
        if tag==2 and a==v["HC_W"]:
            assert n==WEIGHT and b==self.addr("qs_out")+r*WEIGHT and ct.string_at(b,n)==self.weights[r]
            self.order.append((r,"weights"))
            return int(fault!="weight upload")
        if tag==3 and b==HOST and a in (v["MS_AB"],v["OD_PART"]):
            expected=SHAPE[0]+16 if a==v["MS_AB"] else SHAPE[1]
            assert n==expected
            raw=ct.string_at(self.addr("vf_buffer"),n)
            assert raw==bytes([0xa5])*n
            self.live[r,a]=bytearray(raw)
            self.order.append((r,"fill"))
            return 1
        if tag==3 and a==HOST and b in (v["MS_AB"],v["OD_PART"]):
            raw=self.live[r,b].copy()
            assert n==len(raw)
            if (fault=="gated head" and b==v["MS_AB"]) or (fault=="projected output" and b==v["OD_PART"]):
                raw[0]^=1
            if fault=="gated guard" and b==v["MS_AB"]:raw[-1]^=1
            self.put("vf_buffer",0,raw)
            self.order.append((r,"check"))
            return 1
        if tag not in (COMBINE,PROJECT):return None
        index=int(tag==PROJECT)
        expected=self.kernel[index]
        assert ct.string_at(b,len(expected))==expected
        def ptr(off):return ct.c_uint64.from_address(a+256+off).value
        def word(off):return ct.c_uint32.from_address(a+256+off).value
        grid=(160,1,1) if index else (6,4,1)
        threads=160 if index else 256
        assert struct.unpack_from("<3I",ct.string_at(a,256),48)==grid
        assert struct.unpack("<6I",ct.string_at(a+256,24))==(threads,1,1,*grid)
        gate,projected=self.reference[r]
        if not index:
            assert (ptr(0x160),ptr(0x168),ptr(0x170),word(0x178))==(v["MS_ALL"],v["QSA_QY"],v["MS_AB"],r)
            self.live[r,v["MS_AB"]][:-16]=gate
        else:
            assert (ptr(0x160),ptr(0x168),word(0x170),ptr(0x178),word(0x180),
                    ptr(0x188),word(0x190),word(0x194))==(v["HC_W"],v["HC_W"]+2560*1536,1536,
                    v["MS_AB"],1536,v["OD_PART"],2560,4)
            assert self.live[r,v["MS_AB"]][:-16]==gate
            if self.check_intermediates:assert self.live[r,v["MS_AB"]][-16:]==b"\xa5"*16
            self.live[r,v["OD_PART"]][:]=projected
        self.order.append((r,tag))
        return int(fault!=tag)

    def finish(self):
        phases=("gather","fill",COMBINE,"check","weights","fill",PROJECT,"check") if self.check_intermediates else ("gather",COMBINE,"weights",PROJECT)
        assert self.order==[(r,op) for r in range(4) for op in phases]
