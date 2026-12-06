"""Execute the assembled accepted-group loader against the staged draft media."""
import argparse
import ctypes as ct
import json
import mmap
import struct
import tempfile
from pathlib import Path

from check_guest_expert_weights import COPY, READ, DMA_BUFFER, GROUP_BASE, WRAPPER, STORAGE
from check_prefill_gather import assemble
from prefill_chain_router import accepted_references, followup_references
from prefill_expert_weights import FIRST, GROUPS, GROUP_BYTES, check_disk
from router_references import router_layout

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("image",type=Path)
parser.add_argument("nasm",type=Path)
parser.add_argument("--followup",action="store_true")
args=parser.parse_args()
image,nasm=args.image.resolve(),args.nasm.resolve()
limit=22 if args.followup else 82
fw=image/'firmware'
cfg=json.loads((image/'reload/verification.json').read_bytes())['projection_samples']
assert check_disk(image/'media/deltanet.vmdk')==cfg['expert_weights']
offsets,router_bytes=router_layout()
router_base=0x2100000000
section=fw/'drivers/nvidia_ga10x/mtp_prefill_accepted_weights.inc'
wrapper=WRAPPER.replace('call fw_load_groups','call s2_load_accepted_weights')
wrapper=wrapper.replace('%include "drivers/nvidia_ga10x/mtp_prefill_expert_weights.inc"',
    f'%define CT_RESULT {router_base}\n%include "build/ct_layout.inc"\n%include "{section}"')
if args.followup:
    wrapper="%define S2_FOLLOWUP_EXPERTS 1\n"+wrapper.replace('call s2_load_accepted_weights','call nx_load_expert_weights')
disk=(fw/'qfn_virtio_experts.inc').read_text()
group='vb_group:\n'+disk.split('vb_group:\n',1)[1].split('vb_init:\n',1)[0]
mixer=(fw/'drivers/nvidia_ga10x/mtp_prefill_mixer.inc').read_text()
upload='pm_upload:\n'+mixer.split('pm_upload:\n',1)[1].split('    ret\n',1)[0]+'    ret\n'
maps=(fw/'build/fj_maps.bin').read_bytes()
memcmp=ct.CDLL(None).memcmp
memcmp.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]

def exercise(lib, media, rank, raw, fault):
    data=bytearray(raw)
    offset=offsets['jobs']
    count=struct.unpack_from('<I',raw,offsets['nj'])[0]
    dest=[struct.unpack_from('<Q',raw,offset+32*i)[0] for i in range(count)]
    placement=struct.unpack_from(f'<{GROUPS}i',maps,10264*rank)
    logical=[placement.index((addr-GROUP_BASE)//GROUP_BYTES) for addr in dest]
    def pointers(job,address):
        struct.pack_into('<4Q',data,offset+32*job,*(address+n for n in (0,327680,337920,501760)))
    if fault in ('count-zero','count-over'):
        struct.pack_into('<I',data,offsets['nj'],0 if fault=='count-zero' else limit+1)
    if fault=='duplicate': pointers(1,dest[0])
    if fault=='descending': pointers(0,dest[1]+GROUP_BYTES)
    if fault=='below': pointers(0,GROUP_BASE-8)
    if fault=='misaligned': pointers(0,dest[0]+8)
    if fault=='past-slots': pointers(count-1,GROUP_BASE+642*GROUP_BYTES)
    if fault=='past-keys': pointers(count-1,GROUP_BASE+641*GROUP_BYTES)
    if fault.startswith('subfield-'):
        delta=8*int(fault[-1]);data[offset+(count-1)*32+delta]^=8
    state={'reads':0,'uploads':0,'router_reads':0}
    errors=[]
    buffer=ct.addressof(ct.c_byte.in_dll(lib,'vf_buffer'))
    resident=(ct.c_int*4).in_dll(lib,'bj_resident')
    resident[:]=[47]*4

    @READ
    def read(lba,size):
        try:
            i=state['reads']
            assert lba==FIRST+logical[i]*(GROUP_BYTES//512) and size==GROUP_BYTES
            assert list(resident)==[-1 if j==rank else 47 for j in range(4)]
            state['reads']+=1
            return 0 if fault=='disk' and i==1 else media+logical[i]*size
        except Exception as exc:
            errors.append(repr(exc));return 0

    @COPY
    def copy(dst,src,size):
        try:
            if dst==DMA_BUFFER:
                assert src==router_base and size==router_bytes and state['router_reads']==0
                state['router_reads']+=1
                if fault=='router-dma': return 0
                if fault!='stale': ct.memmove(buffer,bytes(data),size)
            else:
                i=state['uploads']
                assert dst==dest[i] and src==DMA_BUFFER and size==GROUP_BYTES
                assert memcmp(buffer,media+logical[i]*size,size)==0
                state['uploads']+=1
                if fault=='upload' and i==1: return 0
            return 1
        except Exception as exc:
            errors.append(repr(exc));return 0

    rc=lib.run(rank,read,copy)
    assert not errors and rc==int(not fault),(rank,fault,rc,errors)
    if not fault:
        assert state==dict(reads=count,uploads=count,router_reads=1)
    elif fault in ('disk','upload'):
        assert state['reads']==2 and state['uploads']==(1 if fault=='disk' else 2)
    else:
        assert state['reads']==state['uploads']==0 and list(resident)==[47]*4
    return count

with tempfile.TemporaryDirectory() as tmp, (image/'media/mtp.bin').open('rb') as source:
    lib=assemble(fw,Path(tmp)/'control',wrapper+group+upload+STORAGE,nasm)
    lib.run.argtypes=[ct.c_uint32,READ,COPY]
    completed=failures=0
    with mmap.mmap(source.fileno(),0,access=mmap.ACCESS_COPY) as extent:
        media=ct.addressof(ct.c_byte.from_buffer(extent))
        for (_,_,_,rank,_,_),_,_,raw in (followup_references(cfg) if args.followup else accepted_references(cfg)):
            completed+=exercise(lib,media,rank,raw,'')
            faults=['count-zero','count-over','duplicate','descending','below','misaligned','past-slots',
                    'subfield-1','subfield-2','subfield-3','router-dma','stale','disk','upload']
            if rank: faults.append('past-keys')
            for fault in faults: exercise(lib,media,rank,raw,fault);failures+=1
    print(json.dumps(dict(router_reads=8,groups_verified=completed,upload_bytes=completed*GROUP_BYTES,
                          rejected_faults=failures,physical_execution=False)))
