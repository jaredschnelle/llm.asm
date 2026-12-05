"""Check staged sparse projections, KV/index ownership, and reset/continuation decisions."""
import ctypes as ct
import struct


KV_BYTES=516*1040
INDEX_BYTES=32*128*4+129*128*2
QKV, INDEX, PREPARE, ROTATE=0x515301,0x515302,0x515305,0x515306


def check_policy(fw):
    from target_sparse_references import stream_score_policy

    shapes=(fw/"build/ts_shapes.bin").read_bytes()
    record=16+512
    policy=stream_score_policy(shapes)
    assert policy==(fw/"build/ts_policy.bin").read_bytes()
    synthetic=bytearray(shapes)
    for slot in range(16):
        struct.pack_into("<I",synthetic,slot*record,1+slot%4)
        synthetic[slot*record+16:(slot+1)*record]=bytes([slot])*512
    expected=b"".join(struct.pack("<4I",1+r,2048,r*512,512) for r in range(4))
    assert stream_score_policy(synthetic)==expected
    cases=[shapes[:-1]]
    for slot,offset,value in ((0,0,0),(0,0,9),(10,0,7),(15,4,1024),(9,8,0),(10,12,256)):
        damaged=bytearray(synthetic)
        struct.pack_into("<I",damaged,slot*record+offset,value)
        cases.append(damaged)
    for damaged in cases:
        try:
            stream_score_policy(damaged)
        except ValueError:
            continue
        raise AssertionError("Invalid target policy accepted")
    return len(cases)


def check_projection(lib,v):
    def addr(label):
        return ct.addressof(ct.c_ubyte.in_dll(lib,label))
    def word(label):
        return ct.c_uint32.in_dll(lib,label)
    def set_word(label,value):
        word(label).value=value

    errors=[]
    ops=[]
    seeds=[]
    rotates={}
    fault=None
    @ct.CFUNCTYPE(ct.c_uint64,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_uint64)
    def event(op,rank,a,b,n):
        try:
            layer=word("fm_desc").value
            ops.append((layer,rank,op))
            if fault in ((op,rank),(op,None)):
                return 0
            cache=v["CT_CACHE"]+(layer//4)*v["CT_LAYER_BYTES"]
            if op==2:
                if a in (cache,cache+v["CT_TAIL"]):
                    seeds.append((layer,rank,a,b,n))
                return 1
            if op in (4,5,6,7):
                return 1
            assert op in (QKV,INDEX,PREPARE,ROTATE),("unexpected device read or launch",op)
            def u32(offset):
                return ct.c_uint32.from_address(a+offset).value
            def u64(offset):
                return ct.c_uint64.from_address(a+offset).value
            grid=struct.unpack("<5I",ct.string_at(a,20))
            if op==QKV:
                assert grid==(40,4096,256,1,160)
                assert (u64(0x178),u64(0x188),u32(0x194))==(v["HC_X"],v["QSA_QY"],4)
            elif op==INDEX:
                assert grid==(44,4096,40,1,256)
                assert (u64(0x170),u64(0x180),u32(0x18c))==(v["HC_X"],v["QSA_IY"],4)
            elif op==PREPARE:
                assert grid==(26,1152,10,4,256)
                assert (u64(0x178),u32(0x180),u32(0x184))==(cache,rank,position)
                rotates[layer,rank]=0
            else:
                row=rotates[layer,rank]
                assert grid==(26,640,1,1,128) and row<4
                assert (u64(0x160),u64(0x170))==(v["QSA_IY"]+2560*row,v["QS_IQ"]+2048*row)
                assert (u64(0x178),u64(0x180))==(cache+v["CT_TAIL"],cache+v["CT_POOL"])
                assert (u32(0x188),u32(0x18c))==(rank,position+row)
                rotates[layer,rank]=row+1
            return 1
        except Exception as exc:
            errors.append((op,rank,repr(exc)))
            return 0
    ct.c_void_p.in_dll(lib,"callback").value=ct.cast(event,ct.c_void_p).value
    set_word("md_case",0xffffffff)
    verified_calls=seed_extents=0
    epochs=0
    for request in range(2):
        set_word("rs_request",request)
        position=1094
        produced=1
        opening=0
        while produced<512:
            set_word("rs_opening",opening)
            epochs+=1
            set_word("tw_epoch",epochs)
            set_word("rs_epoch",epochs)
            set_word("tw_position",position)
            set_word("as_position",position)
            set_word("as_length",produced)
            set_word("fm_desc",101)
            ops.clear()
            seeds.clear()
            assert lib.run()==1 and not errors,errors
            assert word("fm_desc").value==101 and word("tq_epoch").value==epochs
            assert [op for _,_,op in ops[-2:]]==[6,7]
            for layer in range(7,48,4):
                set_word("fm_desc",layer)
                for rank in range(4):
                    assert lib.later(rank)==1 and not errors,errors
            expected=[]
            for layer in range(3,48,4):
                page=v["CT_CACHE"]+(layer//4)*v["CT_LAYER_BYTES"]
                for rank in range(4):
                    assert rotates[layer,rank]==4
                    if layer==3:
                        slot=request*4+rank
                        expected.extend(((layer,rank,page,addr("tq_seeds")+slot*KV_BYTES,KV_BYTES),
                                         (layer,rank,page+v["CT_TAIL"],addr("ti_seeds")+slot*INDEX_BYTES,INDEX_BYTES)))
                    else:
                        slot=(request*11+layer//4-1)*4+rank
                        size=v["CT_TAIL"]+INDEX_BYTES
                        expected.append((layer,rank,page,addr("tt_seeds")+slot*size,size))
            assert seeds==(expected if opening==0 else [])
            seed_extents+=len(seeds)
            verified_calls+=48
            accepted=1+(opening+request)%4
            set_word("tw_commit",accepted)
            position+=accepted
            produced=min(512,produced+accepted)
            opening+=1
        set_word("tw_commit",0)

    def reset():
        nonlocal position
        position=1094
        for label,value in (("rs_request",1),("rs_opening",0),("rs_epoch",999),("tw_epoch",999),
                            ("tw_commit",0),("tw_position",position),("as_position",position),
                            ("as_length",1),("fm_desc",91)):
            set_word(label,value)
        ops.clear()
    for label,value in (("rs_request",2),("tw_epoch",998),("tw_commit",3),("as_length",512),
                        ("as_position",1095),("rs_opening",1),("tw_position",1093),("tw_position",1607)):
        reset()
        set_word(label,value)
        if label=="tw_position":set_word("as_position",value)
        assert lib.run()==0 and not ops and word("tq_epoch").value==0xffffffff
    reset()
    for layer,rank in ((0,0),(46,3),(51,1),(3,4)):
        set_word("fm_desc",layer)
        ops.clear()
        assert lib.later(rank)==0 and not ops
    for op,rank in ((2,1),(4,None),(5,2),(QKV,2),(INDEX,2),(PREPARE,2),(ROTATE,2),(6,3),(7,3)):
        reset()
        fault=(op,rank)
        assert lib.run()==0 and not errors,(fault,errors,ops[-4:])
        assert word("fm_desc").value==91 and word("tq_epoch").value==0xffffffff
    return dict(execution="assembled live projection/index control with instrumented GPU uploads and dispatch",
                requests=2,output_budget=512,openings=epochs,rank_layer_calls=verified_calls,
                checked_cache_seed_extents=seed_extents,checked_index_rows=verified_calls*4,
                invalid_scheduler_states=8,invalid_layer_or_rank=4,propagated_failures=9)
