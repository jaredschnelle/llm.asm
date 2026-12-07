"""Regression controls for numerical tolerances, checkpoint search, and two-boot coverage."""
import re
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib
from unittest.mock import Mock, patch
import verify_guest as v

def record(template,*values):
    labels=re.findall(rb"([a-z_]+)=",template)
    prefix=template.split(labels[0]+b"=")[0]
    return prefix+b" ".join(k+b"="+f"{value:016X}".encode() for k,value in zip(labels,values))

class Transcript:
    def __init__(self,lines): self.lines=iter(lines); self.sent=[]
    def send(self,data): self.sent.append(data)
    def expect(self,patterns,timeout):
        line=next(self.lines)
        for idx,pattern in enumerate(patterns):
            self.match=re.search(pattern,line)
            if self.match: return idx
        raise AssertionError(line)
    def expect_exact(self,pattern,timeout):
        assert next(self.lines)==pattern

def smoke_lines():
    yield record(v.CAL,300000000,357954)
    yield record(v.READY,0x100000)
    for case in range(2):
        for rank in range(4):
            yield record(v.DATA,case,63,49,rank,1,v.SHARD*4,5000)
        yield record(v.TIME,case,3_000_000_000)
    yield v.FINISH
    yield b"m0> "

class VerificationTest(unittest.TestCase):
    def test_tolerances_and_unselected_logit(self):
        ref=struct.pack("<f",1)*v.SHARD
        got=bytearray(ref)
        struct.pack_into("<f",got,80,1.00001)
        self.assertEqual(v.compare_logits(got,ref,0,0.00002)["mismatches"],0)
        for value in (0.5,float("nan"),float("inf")):
            struct.pack_into("<f",got,80,value)
            result=v.compare_logits(got,ref,1e-5,1e-5)
            self.assertEqual((result["mismatches"],result["first"]["index"]),(1,20))
        with self.assertRaises(ValueError): v.compare_logits(ref[4:],ref,0,0)
        nonfinite=struct.pack("<f",float("nan"))+ref[4:]
        self.assertEqual(v.compare_logits(nonfinite,nonfinite,0,0)["mismatches"],1)
    def test_crc_and_binary_search(self):
        raw=bytearray(2*5120)
        ref=struct.pack("<II",*([zlib.crc32(bytes(5120))]*2))
        self.assertEqual(v.compare_rows(raw,ref,2)["mismatches"],0)
        raw[-1]=1
        self.assertEqual(v.compare_rows(raw,ref,2)["first"],1)
        for boundary in range(50):
            visited=[]
            def mismatch(depth):
                visited.append(depth)
                return depth>=boundary
            result=v.bisect_depth(mismatch)
            self.assertEqual(result["first_bad_boundary"],boundary if boundary<49 else "logits")
            self.assertLessEqual(len(visited),8)
    def boot(self,lines,**options):
        guest=Transcript(lines)
        buf=bytes(v.SHARD*4)
        ram=Mock()
        ram.tensor.return_value=buf
        ref=Mock()
        ref.read.return_value=buf
        records=[]
        results=v.run_boot(guest,ram,dict(length=64,outputs=1,atol=0,rtol=0,**options),ref,49,records)
        self.assertEqual(guest.sent,[b"r"]+[b"+"]*8)
        self.assertEqual([t["dma_submissions"] for t in results],[4,4])
        self.assertEqual(len(records),8)
        return results

    def test_committed_reply(self):
        # Isolate reply framing from projection numerics with one small sample per rank.
        payload = bytes(48)
        samples = [((case, 64, 283, rank, 1, 48), "second acceptance", 4, payload)
                   for case in range(2) for rank in range(4)]
        expected = [[17, 23, 11], [9, 3]]
        config = dict(length=64, outputs=1, atol=0, rtol=0, mtp_accepted_stream=True,
                      projection_samples={"fixture": True})
        def transcript(fault):
            yield record(v.CAL, 300000000, 357954)
            yield record(v.READY, 0x100000)
            for case, words in enumerate(expected):
                replies = [record(v.REPLY, case, i, word) for i, word in enumerate(words)]
                if case == 0:
                    if fault == "wrong ID": replies[0] = record(v.REPLY, 0, 0, 18)
                    if fault == "wrong prompt": replies[0] = record(v.REPLY, 1, 0, 17)
                    if fault == "wrong last": replies[-1] = record(v.REPLY, 0, len(words)-1, words[-1]+1)
                    if fault == "missing": replies.pop()
                    if fault == "duplicate": replies.insert(1, replies[0])
                    if fault == "reversed": replies[:2] = reversed(replies[:2])
                    if fault == "early": yield replies.pop(0)
                for rank in range(4):
                    yield record(v.DATA, case, 64, 283, rank, 1, 48, 100)
                yield from replies
                for rank in range(4):
                    yield record(v.DATA, case, 63, 49, rank, 1, v.SHARD*4, 100)
                yield record(v.TIME, case, 3000)
            yield v.FINISH
            yield b"m0> "
        ram, refs = Mock(), Mock()
        ram.tensor.side_effect = lambda gpa, size: bytes(size)
        refs.read.return_value = bytes(v.SHARD*4)
        prefixes = expected
        def run(fault=None):
            with patch("projection_samples.references", return_value=iter(samples)), patch(
                    "prefill_target_trunk.accepted_reply_prefixes", return_value=prefixes):
                return v.run_boot(Transcript(transcript(fault)), ram, config, refs, 49, [])
        self.assertEqual([case["mtp_reply_ids"] for case in run()], expected)
        for fault in ("wrong ID", "wrong prompt", "missing", "duplicate", "reversed", "early"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "committed reply"):
                run(fault)

        expected = [prefix + list(range(512-len(prefix))) for prefix in prefixes]
        config["mtp_reply_reference"] = expected
        self.assertEqual([case["mtp_reply_ids"] for case in run()], expected)
        with self.assertRaisesRegex(ValueError, "committed reply"):
            run("wrong last")
        for invalid in (expected[:1], [expected[0][:-1], expected[1]], [expected[1], expected[0]]):
            config["mtp_reply_reference"] = invalid
            with self.assertRaisesRegex(ValueError, "Archived reply"):
                run()

    def test_timed_full_reply(self):
        ids = [list(range(512)), list(range(512, 1024))]
        cfg = dict(length=1094, outputs=1, atol=0, rtol=0, mtp_accepted_stream=True,
                   projection_samples={}, mtp_reply_reference=ids, mtp_reply_timing=True)
        def lines(fault):
            yield record(v.CAL, 3579545, 3579545)
            yield record(v.READY, 0x100000)
            for case, words in enumerate(ids):
                repeated = cfg.get("mtp_prefill_repetitions") == 4
                if repeated:
                    for rep, ticks in enumerate((9000,1050,980,1000)):
                        yield record(v.PREFILL_REPLAY, case, 0, 512)
                        yield record(v.PREFILL_REPLAY, case, 512, 512)
                        tokens = cfg["projection_samples"]["opening_windows"][case][2:].copy()
                        if case == 0 and rep == 1 and fault == "draft": tokens[2] += 1
                        if case == 0 and rep == 1 and fault == "seed": tokens[0] += 1
                        if case == 0 and rep == 2 and fault == "early reply":
                            yield record(v.REPLY,case,0,words[0])
                        if not (case == 0 and rep == 1 and fault == "missing rep"):
                            idx = 1 if case == 0 and rep == 2 and fault == "repeat" else rep
                            yield record(v.PREFILL_PASS,case,idx,ticks,*tokens)
                        if rep < 3:
                            yield record(v.PREFILL_REPLAY,case,1024,70)
                budget = cfg.get("mtp_reply_tokens", 512)
                for i, word in enumerate(words[:budget]):
                    yield record(v.REPLY, case, i, word)
                if repeated:
                    yield record(v.PREFILL_REPLAY,case,1024,70)
                fields = [case, 1000, 1100, 1500, 33, 174, 3] if budget == 512 else [case, 1000, 1100, 1500, 5, 6, 1]
                if case == 0 and fault == "last clock": fields[1] = 999
                if case == 0:
                    if fault == "clock": fields[2] = fields[1]
                    if fault == "warmup": fields[4] = 36
                    if fault == "count": fields[5] = 125
                    if fault == "duration": fields[3] = 1601
                if not (case == 0 and fault == "missing"):
                    yield record(v.PHASE, *fields)
                if case == 0 and fault == "duplicate":
                    yield record(v.PHASE, *fields)
                for rank in range(4):
                    yield record(v.DATA, case, 1093, 49, rank, 1, v.SHARD*4, 10)
                yield record(v.TIME, case, 1600)
            yield v.FINISH
            yield b"m0> "
        def run(fault=None):
            ram, refs = Mock(), Mock()
            ram.tensor.return_value = refs.read.return_value = bytes(4*v.SHARD)
            with patch("prefill_target_trunk.accepted_reply_prefixes", return_value=[a[:4] for a in ids]), patch(
                    "projection_samples.references", side_effect=AssertionError("unexpected tensor verification")):
                return v.run_boot(Transcript(lines(fault)), ram, cfg, refs, 49, [])
        for result in run():
            clock = result["mtp_phase"]
            self.assertEqual((clock["decode_tokens"], clock["warm_decode_tokens"]), (511,478))
            self.assertAlmostEqual(clock["decode_s"],500/3579545)
            self.assertEqual(result["dma_submissions"],4)
        cfg["mtp_reply_tokens"] = 16
        for result in run():
            phase = result["mtp_phase"]
            self.assertEqual((phase["decode_tokens"], phase["warm_decode_tokens"]), (15, 10))
            self.assertAlmostEqual(phase["decode_tps"], 15*3579545/500)
            self.assertAlmostEqual(phase["warm_decode_tps"], 10*3579545/400)
        cfg.pop("mtp_reply_tokens")
        for fault in ("clock","warmup","count","duration","missing","duplicate"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError,"MTP phase"):
                run(fault)

        cfg.update(mtp_prefill_repetitions=4,mtp_prefill_inputs=True,mtp_replay_fc=True)
        cfg["projection_samples"]["opening_windows"] = [[91,92,w[0],14,15,16] for w in ids]
        for result in run():
            phase = result["mtp_phase"]
            self.assertEqual(result["mtp_prepared_rows"], 4*1094)
            self.assertEqual(phase["prefill_seconds"],[t/3579545 for t in (9000,1050,980,1000)])
            self.assertEqual(phase["warm_prefill_tps"],1094/(1000/3579545))
        for fault in ("missing rep","repeat","seed","draft","early reply","last clock"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError,"prefill"):
                run(fault)

    def test_mtp_window_coverage(self):
        base=list(smoke_lines())
        def marked(first,second):
            return base[:6]+first+base[6:11]+second+base[11:]
        a=record(v.PREFILL_INPUTS,0,0,64)
        b=record(v.PREFILL_INPUTS,1,0,64)
        times=self.boot(marked([a],[b]),mtp_prefill_inputs=True)
        self.assertEqual([t["mtp_prepared_rows"] for t in times],[64,64])
        fc=[record(v.PREFILL_FC,case,0,64) for case in range(2)]
        opts=dict(mtp_prefill_inputs=True,mtp_prefill_fc=True)
        self.assertEqual([t["mtp_w8a8_fc_rows"] for t in self.boot(marked(fc[:1],fc[1:]),**opts)],[64,64])
        replay=dict(opts,mtp_replay_fc=True)
        replay_fc=[record(v.PREFILL_REPLAY,case,0,64) for case in range(2)]
        times=self.boot(marked(replay_fc[:1],replay_fc[1:]),**replay)
        self.assertEqual([t["mtp_replay_window_rows"] for t in times],[64,64])
        with self.assertRaises(AssertionError):
            self.boot(marked(fc[:1],fc[1:]),**replay)
        with self.assertRaises(AssertionError):
            self.boot(marked([a],[b]),**opts)
        with self.assertRaisesRegex(ValueError,"Incomplete MTP prefill"):
            self.boot(marked([],[]),**opts)
        for invalid in (marked([], [b]), marked([a,a],[b]), marked([b],[a]),
                        marked([record(v.PREFILL_INPUTS,0,0,63)],[b]),
                        marked([a],[record(v.PREFILL_INPUTS,1,1,64)])):
            with self.assertRaises(ValueError):
                self.boot(invalid,mtp_prefill_inputs=True)

    def test_prefill_sample_failure_saved_with_its_stage(self):
        for stage,field in (("projection","fh"),("mixer","xh")):
            failure=v.ProjectionMismatch(0,2,767,field,"element 19 differs",{stage+"_dma_submissions":5},stage)
            with tempfile.TemporaryDirectory() as temp, patch.object(v,"GuestMemory"), patch.object(v,"References"), patch.object(v,"run_boot",side_effect=failure):
                directory=Path(temp)
                config=directory/"verification.json"
                config.write_text(json.dumps(dict(length=1094,outputs=2,atol=0,rtol=0,projection_samples={"source":"CPU projection fixture"})))
                with self.assertRaises(v.ProjectionMismatch):
                    v.verify(Mock(),directory,directory/"boot.serial",config)
                report=json.loads((directory/"boot.verification.json").read_bytes())
                first,=report["boots"]
                self.assertEqual((report["status"],first["status"]),("failed","failed"))
                self.assertEqual(first[stage+"_failure"],failure.details)
                self.assertEqual(report["projection_reference"]["source"],"CPU projection fixture")
                self.assertEqual(report["diagnostics"],[])

    def test_smoke_protocol(self):
        self.boot(smoke_lines())
    def test_resident_transfers(self):
        lines = []
        for line in smoke_lines():
            match = re.search(v.TIME,line)
            if match:
                case = int(match[1],16)
                lines.append(record(v.TRANSFER,case,128+case))
            lines.append(line)
        results = self.boot(lines,resident_transfer_audit=True)
        self.assertEqual([r["host_upload_bytes"] for r in results],[128,129])
        with self.assertRaisesRegex(ValueError,"Missing resident transfer"):
            self.boot(smoke_lines(),resident_transfer_audit=True)
        with self.assertRaisesRegex(ValueError,"immutable scratch upload of 8 bytes"):
            self.boot(lines[:2]+[b"VERIFY REJECT immutable scratch upload bytes=0000000000000008"],
                      resident_transfer_audit=True)

    def test_full_resident_boot_rejects_model_device_reads(self):
        def run(guest,ram,cfg,refs,depth,events,on_ready,**kwargs):
            on_ready()
            return [{},{}]
        idle = {dev:dict(rd_bytes=0,rd_operations=0) for dev in ("model","experts")}
        for dev in idle:
            end = {**idle,dev:dict(rd_bytes=4096,rd_operations=1)}
            with tempfile.TemporaryDirectory() as temp, patch.object(v,"GuestMemory"), patch.object(v,"References"), \
                    patch.object(v,"run_boot",side_effect=run), patch.object(v,"model_reads",side_effect=[idle,end]):
                directory=Path(temp)
                config=directory/"verification.json"
                config.write_text(json.dumps(dict(length=1094,outputs=2,atol=0,rtol=0,require_preloaded_experts=True)))
                with self.assertRaisesRegex(ValueError,"read model storage after preload"):
                    v.verify(Mock(),directory,directory/"serial",config)

    def test_completed_prompt_survives_guest_interruption(self):
        guest=Transcript(list(smoke_lines())[:7])
        with tempfile.TemporaryDirectory() as temp, patch.object(v,"GuestMemory") as ram, patch.object(v,"References") as ref:
            directory=Path(temp)
            config=directory/"verification.json"
            config.write_text(json.dumps(dict(length=64,outputs=1,atol=0,rtol=0)))
            tensor=bytes(v.SHARD*4)
            ref.return_value.read.return_value=tensor
            ram.return_value.tensor.return_value=tensor
            with self.assertRaises(StopIteration):
                v.verify(guest,directory,directory/"boot.serial",config)
            report=json.loads((directory/"boot.verification.json").read_text())
            boot,=report["boots"]
            self.assertEqual((report["status"],boot["status"],boot["shards"]),("failed","interrupted",4))
            prompt,=boot["prompts"]
            self.assertEqual((prompt["case"],prompt["dma_bytes"]),(0,4*v.SHARD*4))
            for name in ("forward_s","dma_s","host_compare_s"):
                self.assertGreater(prompt[name],0)
    def test_incomplete_duplicate_and_bad_depth(self):
        lines=list(smoke_lines())
        with self.assertRaises(ValueError): self.boot(lines[:4]+lines[5:])
        with self.assertRaises(ValueError): self.boot(lines[:4]+[lines[3]]+lines[4:])
        with self.assertRaises(ValueError): self.boot(lines[:2]+[record(v.DATA,0,63,48,0,1,5120,1)]+lines[3:])
    def test_full_geometry(self):
        self.assertEqual(len(v.expected_keys(1094,2,49)),16)
        self.assertEqual(len(v.expected_keys(1094,2,24)),32)
        self.assertEqual(len(v.expected_keys(64,1,49)),8)
    def test_bad_diagnostic_stops_after_first_mismatching_rank(self):
        guest=Transcript([record(v.CAL,300000000,357954),record(v.READY,0x100000),
                          record(v.DATA,1,0,24,0,64,64*5120,7000),
                          record(v.STOP,1,10000),b"m0> "])
        ref=Mock()
        ref.read.return_value=bytes(64*4)
        ram=Mock()
        ram.tensor.return_value=bytes(64*5120)
        events=[]
        totals=v.run_boot(guest,ram,dict(length=64,outputs=1),ref,24,events,(1,63))
        self.assertEqual(guest.sent,[b"Y1",b"!"])
        self.assertEqual(totals[0]["dma_submissions"],1)
        self.assertEqual(events[0]["mismatches"],64)

    def test_failed_first_logit_enters_bisection_before_prompt_completes(self):
        lines=list(smoke_lines())[:3]+[record(v.STOP,0,10000),b"m0> "]
        guest=Transcript(lines)
        with tempfile.TemporaryDirectory() as temp, patch.object(v,"GuestMemory") as ram, patch.object(v,"References") as ref, patch.object(v,"bisect_depth",return_value={"first_bad_boundary":2}) as search:
            directory=Path(temp)
            config=directory/"config.json"
            config.write_text(json.dumps(dict(length=64,outputs=1,atol=0,rtol=0,stop_on_logit_mismatch=True)))
            ref.return_value.read.return_value=bytes(v.SHARD*4)
            ram.return_value.tensor.return_value=struct.pack("<f",1)+bytes(v.SHARD*4-4)
            with self.assertRaisesRegex(ValueError,"position 63, rank 0"):
                v.verify(guest,directory,directory/"boot.serial",config)
            result=json.loads((directory/"boot.verification.json").read_text())
            boot,=result["boots"]
            search.assert_called_once()
            self.assertEqual(guest.sent,[b"r",b"!"])
            self.assertEqual((result["status"],boot["status"],boot["shards"]),("failed","failed",1))
            self.assertEqual(boot["prompts"],[])
            self.assertEqual(boot["partial_prompt"]["dma_bytes"],v.SHARD*4)
            self.assertEqual(boot["failures"][0]["first"]["index"],0)

if __name__=="__main__": unittest.main()
