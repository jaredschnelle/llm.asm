"""Independent expected commands for the three stock expert down paths."""
import struct


class DownControl:
    def __init__(self, build, output, accumulator, gate_code):
        self.output = output
        self.acc = accumulator
        self.code = {tile:gate_code+tile*0x20000 for tile in (1,2)}
        files = {"aq":"fd_aq","sum":"fd_sum","dn1":"fd_dn1","dn2":"fd_dn2","down":"bp_edown","fx":"bp_fx"}
        self.programs = {op:(build/(stem+".sass")).read_bytes() for op,stem in files.items()}
        self.literals = {op:(build/(files[op]+"_cb2.bin")).read_bytes() for op in ("dn1","dn2","fx")}
        self.metadata = {"aq":(30,0),"dn1":(138,0),"dn2":(254,0),"sum":(34,1152),"down":(148,0),"fx":(16,0)}

    def uploads(self, rank, ram):
        return [(f"upload-dn{tile}",rank,(addr,ram,len(self.programs[f"dn{tile}"]))) for tile,addr in self.code.items()]

    def partition(self, rank, part, info, folder, ram):
        pos,rows,bound = (part[k] for k in ("position","rows","grid_bound"))
        data = (folder/f"r{rank}-p{pos}-layout").read_bytes()
        _,_,_,_,mode,tile,activation = struct.unpack("<7i",data)
        args = (pos,rows,bound,mode,activation)
        events = []
        if mode==3:
            for kind in ("aq",f"dn{tile}","sum"):
                events.append((kind,rank,args))
        else:
            start = self.acc if mode==2 else self.output+pos*10240
            size = rows*(20480 if mode==2 else 10240)
            for off in range(0,size,512*5120):
                events.append(("clear-down",rank,(start+off,ram,min(size-off,512*5120))))
            events.append(("down",rank,args))
            if mode==2:
                events.append(("fx",rank,args))
        tokens = next(p["tokens"] for p in info["prefill_router"]["partitions"] if p["position"]==pos)
        for t in tokens:
            events.append(("partial-read",rank,(self.output+t*10240,10240,87,t)))
        return events

    def launch(self, kind, job, descriptors, count, lists, act, mapping):
        pos,rows,bound,mode,activation = job
        out = self.output+pos*10240
        split = rows*5
        spans = (self.acc,split,self.acc+split*5120)
        if kind=="aq":
            return ((activation*8+255)//256,1,1),256,"QI",(act,activation)
        if kind in ("dn1","dn2"):
            return (40 if kind=="dn1" else 20,bound,1),128,"QQQQI4xQ",(descriptors,count,act,*spans)
        if kind=="sum":
            return (rows,1,1),320,"QI4xQQI4xQQ",(*spans,lists+rows*88,rows*10,mapping,out)
        if kind=="down":
            return (20,bound,1),128,"6Q",(descriptors,count,lists,act,out,self.acc if mode==2 else 0)
        if kind=="fx":
            return (256,1,1),256,"3Q",(self.acc,out,rows*2560)
        raise ValueError(kind)
