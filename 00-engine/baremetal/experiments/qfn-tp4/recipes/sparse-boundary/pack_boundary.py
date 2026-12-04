"""Pack preceding state and two layer inputs separately from comparison values."""
from pathlib import Path
import struct
import sys


def pack(trace, dest):
    dest.mkdir()
    seed, inputs, expected = bytearray(), bytearray(), bytearray()
    layout = {}
    for rank in range(4):
        for visible in (2051,2052):
            rows = 512 + (visible-2048 if rank==0 else 0)
            def read(key, size):
                path=trace/f"v{visible}-r{rank}-{key}.bin"
                data=path.read_bytes()
                if len(data)!=size:
                    raise ValueError(path)
                return data
            def add(key, data):
                entry=(len(record),len(data))
                if layout.setdefault(key,entry)!=entry:
                    raise ValueError(key)
                record.extend(data)
            kv=read("kv",rows*1040)
            live, initial=bytearray(),bytearray()
            start=0
            for stride in (512,512,8,8):
                field=kv[start:start+rows*stride]
                start+=rows*stride
                padded=field+b"\xcd"*((516-rows)*stride)
                live.extend(padded)
                if visible==2051:
                    keep=rows-int(rank==0)
                    initial.extend(field[:keep*stride]+b"\xcd"*((516-keep)*stride))
            tail=read("tail",32*128*4)
            pool=read("pooled",rows//4*256)+b"\xcd"*((129-rows//4)*256)
            if visible==2051:
                # Remove the row written at position 2050. The next position
                # that completes an index block is 2051.
                old_tail=bytearray(tail)
                offset=(2050%32)*128*4
                old_tail[offset:offset+512]=bytes([0xcd])*512
                seed.extend(initial+old_tail+pool)
            inputs.extend(read("x",5120))
            record=bytearray()
            for key,size in (("proj",16384),("index",2560),("q",6144),("index-query",2048)):
                add(key,read(key,size))
            add("kv",live)
            add("tail",tail)
            add("pooled",pool)
            sel=(trace/f"v{visible}-r{rank}-selected.bin").read_bytes() if visible==2052 else b""
            if len(sel)%4 or len(sel)>129*4:
                raise ValueError("unexpected selection")
            add("count",struct.pack("<i",len(sel)//4 if visible==2052 else -1))
            add("selected",sel+struct.pack("<i",-7)*(640-len(sel)//4))
            for key,size in (("partial",24768),("combined",3072),("output",10240)):
                add(key,read(key,size))
            expected.extend(record)
    (dest/"bs_seed.bin").write_bytes(seed)
    (dest/"bs_inputs.bin").write_bytes(inputs)
    (dest/"bs_expected.bin").write_bytes(expected)
    fields=[f"%define BS_REF_{k.upper().replace('-','_')} {v[0]}" for k,v in layout.items()]
    fields+= [f"%define BS_REF_BYTES {len(expected)//8}",f"%define BS_SEED_BYTES {len(seed)//4}"]
    (dest/"bs_fields.inc").write_text("\n".join(fields)+"\n")


if __name__=="__main__":
    pack(*(Path(s).resolve() for s in sys.argv[1:]))
