"""Check chained handoff identity, rank agreement and FP32 additions without a GPU."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_prefill_chain_projection import validate


class ChainTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.capture=self.root/"capture"
        self.handoff=self.root/"handoff"
        self.capture.mkdir()
        self.handoff.mkdir()
        self.proposals=[1023,1024,11]
        self.receipt=dict(chained_positions=[64,65],proposals=self.proposals,file_sha256={})
        key="model.language_model.embed_tokens.weight"
        table_size=248320*5120
        header=json.dumps({key:dict(dtype="BF16",shape=[248320,2560],data_offsets=[0,table_size])}).encode()
        with (self.root/"base.safetensors").open("wb") as f:
            f.write(struct.pack("<Q",len(header))+header)
            base=f.tell()
            f.truncate(base+table_size)
            for i,pos in enumerate((64,65)):
                token=self.proposals[i]
                emb=struct.pack("<2560H",*([0x3f80+i]*2560))
                f.seek(base+token*5120);f.write(emb)
                carry=np.full(10240,i+0.25,dtype="<f4").tobytes()
                fe=np.arange(2560,dtype="<f4")
                fh=np.arange(10240,dtype="<f4").reshape(4,-1)*2
                for r in range(4):
                    pre=f"r{r}-p{pos}-"
                    for field,data in (("chain-ids",struct.pack("<2i",*self.proposals[i:i+2])),("chain-input",carry)):
                        (self.handoff/(pre+field)).write_bytes(data)
                        self.receipt["file_sha256"][pre+field]=hashlib.sha256(data).hexdigest()
                    fields=dict(token=struct.pack("<i",token),position=struct.pack("<i",pos),embedding=emb,
                                carry=carry,en=emb,hn=emb*4,fe=fe.tobytes(),fh=fh.tobytes(),
                                combined=(fe+fh).tobytes())
                    for name,value in fields.items():
                        (self.capture/(pre+name)).write_bytes(value)

    def check(self):
        return validate(self.capture,self.handoff,self.receipt,dict(token=self.proposals[0]),self.root)

    def test_both_chains(self):
        result=self.check()
        self.assertEqual(result["tokens"],[1023,1024])
        self.assertEqual(len(result["file_sha256"]),72)

    def test_rejections(self):
        for pos in (64,65):
            for name in ("token","position","embedding","carry","en","hn","fe","fh","combined"):
                with self.subTest(pos=pos,name=name):
                    path=self.capture/f"r0-p{pos}-{name}"
                    before=path.read_bytes()
                    path.write_bytes(bytes([before[0]^0x40])+before[1:])
                    with self.assertRaises(ValueError):self.check()
                    path.write_bytes(before)
        path=self.handoff/"r3-p65-chain-ids"
        path.write_bytes(struct.pack("<2i",1023,11))
        with self.assertRaisesRegex(ValueError,"Changed producer"):self.check()

    def test_mixer_consumer(self):
        from check_prefill_chain_mixer import validate as mixer
        program=self.root/"observer"
        subprocess.run(["c++","-std=c++20","-Wall","-Wextra","-Werror","-O2",
                        Path(__file__).with_name("check_chain_projection_trace.cpp"),"-o",program],check=True)
        for case in ("mixer-valid","mixer-early","mixer-missing","mixer-duplicate","mixer-wrong-stream"):
            subprocess.run([program,self.capture,self.root/case,case],check=True)
        fields=self.root/"mixer-valid/qsa"
        receipt=self.check()
        self.assertEqual(len(mixer(fields,self.capture,receipt)["file_sha256"]),40)
        def reject(paths,change):
            before=paths[0].read_bytes()
            for path in paths:path.write_bytes(change(before))
            with self.assertRaises(ValueError):mixer(fields,self.capture,receipt)
            for path in paths:path.write_bytes(before)
        for pos in (64,65):
            for name in ("position","residual","injection","x","xh"):
                reject([fields/f"r0-p{pos}-{name}"],lambda b:bytes([b[0]^1])+b[1:])
        for name,change in (("position",lambda _:struct.pack("<i",65)),("residual",lambda b:bytes(len(b))),
                            ("injection",lambda b:struct.pack("<f",float("nan"))+b[4:]),
                            ("xh",lambda b:b[2:4]+b[:2]+b[4:])):
            reject([fields/f"r{r}-p64-{name}" for r in range(4)],change)

    def test_chained_qkv_and_index(self):
        from check_prefill_chain_mixer import validate as mixer
        from check_prefill_chain_heads import validate as heads
        program=self.root/"observer"
        subprocess.run(["c++","-std=c++20","-Wall","-Wextra","-Werror","-O2",
                        Path(__file__).with_name("check_chain_projection_trace.cpp"),"-o",program],check=True)
        for mode in ("valid","early","missing","duplicate","deferred","bad-layout","wrong-stream"):
            subprocess.run([program,self.capture,self.root/mode,"heads-"+mode],check=True)
        inp=self.root/"valid/qsa"
        out=self.root/"valid/heads"
        upstream=mixer(inp,self.capture,self.check())
        receipt=heads(out,inp,upstream)
        self.assertEqual((receipt["rank_rows"],len(receipt["file_sha256"])),(8,40))
        for pos in (64,65):
            for rank in range(4):
                prefix=f"r{rank}-p{pos}-"
                indices=np.arange(640,dtype="<f4")
                qkv=np.arange(4096,dtype="<f4")+pos
                qkv[:3072]+=4096*rank
                self.assertEqual((out/(prefix+"qkv")).read_bytes(),qkv.tobytes())
                self.assertEqual((out/(prefix+"index")).read_bytes(),(-indices-pos).tobytes())
        def reject(folder,file,change):
            p=folder/("r2-p65-"+file);before=p.read_bytes()
            p.write_bytes(change(before))
            try:
                with self.assertRaises(ValueError):heads(out,inp,upstream)
            finally:p.write_bytes(before)
        for field in ("position","query-heads","x","index"):
            reject(out,field,lambda b:bytes([b[0]^1])+b[1:])
        reject(out,"qkv",lambda b:b[:-1]+bytes([b[-1]^1]))
        reject(out,"qkv",lambda b:struct.pack("<f",float("nan"))+b[4:])
        reject(out,"index",lambda b:struct.pack("<f",float("nan"))+b[4:])
        for field in ("index","qkv"):
            reject(out,field,lambda b:b[:-4])
        reject(inp,"x",lambda b:b[:-1]+bytes([b[-1]^1]))
        (out/"unexpected").touch()
        with self.assertRaises(ValueError):heads(out,inp,upstream)

    def test_prepared_heads_and_cache(self):
        from check_prefill_chain_mixer import validate as mixer
        from check_prefill_chain_heads import validate as heads
        from check_prefill_chain_prepared import validate as prepared
        program=self.root/"observer"
        subprocess.run(["c++","-std=c++20","-Wall","-Wextra","-Werror","-O2",
                        Path(__file__).with_name("check_chain_projection_trace.cpp"),"-o",program],check=True)
        for mode in ("valid","early","missing","duplicate","deferred","nonzero-base","bad-stripe","wrong-stream"):
            subprocess.run([program,self.capture,self.root/mode,"prepared-"+mode],check=True)
        valid=self.root/"valid"
        upstream=heads(valid/"heads",valid/"qsa",mixer(valid/"qsa",self.capture,self.check()))
        layouts=[[4,r,1,r%2] for r in range(4)]
        def verify():return prepared(valid/"prepared",valid/"heads",upstream,layouts)
        result=verify()
        self.assertEqual(result["owners"],{"64":{"rank":0,"slot":16},"65":{"rank":1,"slot":16}})
        self.assertEqual(len(result["file_sha256"]),26)
        for rank in range(4):
            for pos in (64,65):
                query=(np.arange(6*256,dtype="<f4")+6*rank*256+pos).tobytes()
                self.assertEqual((valid/"prepared"/f"r{rank}-p{pos}-prepared-q").read_bytes(),query)
        def reject(file,offset,data):
            p=valid/"prepared"/file
            original=p.read_bytes()
            p.write_bytes(original[:offset]+data+original[offset+len(data):])
            try:
                with self.assertRaises(ValueError):verify()
            finally:p.write_bytes(original)
        reject("r0-p64-layout",24,struct.pack("<i",17))
        reject("r3-p65-prepared-q",0,struct.pack("<f",float("nan")))
        reject("r2-p65-prepared-kv",2048,struct.pack("<f",0))
        for off in (0,512,1024,1032):
            reject("r0-p64-cache",off,b"\xff")
        extra=valid/"prepared/r2-p64-cache"
        extra.write_bytes(bytes(1040))
        with self.assertRaises(ValueError):verify()

    def test_common_corruption(self):
        for name in ("embedding","combined","en","hn"):
            paths=[self.capture/f"r{r}-p64-{name}" for r in range(4)]
            before=paths[0].read_bytes()
            for p in paths:p.write_bytes(b"\xff\xff"+before[2:])
            with self.assertRaises(ValueError):self.check()
            for p in paths:p.write_bytes(before)


if __name__=="__main__":
    unittest.main()
