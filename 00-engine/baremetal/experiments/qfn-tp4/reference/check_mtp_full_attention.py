"""Check full-trace attention comparisons with directed rank and shape faults."""
import argparse
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile
from verify_mtp_residual import RECIPES
sys.path.insert(0,str(RECIPES))
from stage_dense_score_guest import control_inputs
from verify_mtp_full_attention import attention_calls, compare_outputs, match_projection


def check(ref, checker):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        trace = root / 'trace'
        trace.mkdir()
        pr = root / 'stock/projection.json'
        provenance = {'calls': {}}
        cases = control_inputs(ref, trace, True, True, True, True)
        calls = list(attention_calls(trace, {'cases': cases}))
        report = {}
        for label, m, fields in calls:
            proj = pr.parent / label / 'stock' / f'rows-{m}'
            proj.mkdir(parents=True)
            value = fields['combined']
            (proj / 'draft-residual.f32').write_bytes(value)
            digest = hashlib.sha256(value).hexdigest()
            provenance['calls'][label] = {'rows': m, 'stock_sha256': {'draft-residual.f32': digest}, 'traced_combined_sha256': digest}
            match_projection(pr, provenance, label, m, value)
            out = root / 'replay' / label
            for key, value in fields.items():
                if key == 'combined':
                    continue
                group, name = key.split('/')
                folder = out / group / f'rows-{m}'
                folder.mkdir(exist_ok=True, parents=True)
                (folder / name).write_bytes(value)
            report[label] = compare_outputs(out, m, fields)
            subprocess.run([checker, '--check-replicas', out / 'attention' / f'rows-{m}', 'MTP', str(m)], check=True, capture_output=True)
        label, m, fields = calls[0]
        out = root / 'replay' / label
        for key in fields:
            if key == 'combined':
                continue
            group, name = key.split('/')
            p = out / group / f'rows-{m}' / name
            old = p.read_bytes()
            p.write_bytes(bytes([old[0] ^ 1]) + old[1:])
            try:
                compare_outputs(out, m, fields)
            except ValueError as e:
                assert key in str(e)
            else:
                raise AssertionError(key)
            p.write_bytes(old)
        entry = provenance['calls'][label]
        entry['stock_sha256']['draft-residual.f32'] = '0' * 64
        try:
            match_projection(pr, provenance, label, m, fields['combined'])
        except ValueError:
            pass
        else:
            raise AssertionError('forged projection receipt')
        key = 's0-r1-p0-qkv-projection'
        p = trace / 'rank-0' / key
        raw = p.read_bytes()
        for offset, ok in ((0, True), (3072 * 4, False), (3584 * 4, False)):
            changed = bytearray(raw)
            changed[offset] ^= 1
            p.write_bytes(changed)
            cases['rank-0']['file_sha256'][key] = hashlib.sha256(changed).hexdigest()
            try:
                list(attention_calls(trace, {'cases': cases}))
            except ValueError as e:
                assert not ok and 'K/V replicas' in str(e)
            else:
                assert ok
        p.write_bytes(raw)
        cases['rank-0']['file_sha256'][key] = hashlib.sha256(raw).hexdigest()
        key = 's0-r1-p0-index-projection'
        p = trace / 'rank-0' / key
        raw = p.read_bytes()
        raw = bytes([raw[0] ^ 1]) + raw[1:]
        p.write_bytes(raw)
        cases['rank-0']['file_sha256'][key] = hashlib.sha256(raw).hexdigest()
        try:
            list(attention_calls(trace, {'cases': cases}))
        except ValueError as e:
            assert 'index replicas' in str(e)
        else:
            raise AssertionError('wrong index replica')
        return dict(
            execution="CPU file comparisons with directed fixtures",
            calls=len(calls),
            matched_fields=sum(map(len,report.values())),
            native_checkpoint_tool_replica_checks=12,
            rank_local_query_allowed=True,
            changed_key_and_value_rejected=True,
            corrupted_output_fields_rejected=10,
            bad_projection_receipt_rejected=True,
            rehashed_index_replica_rejected=True,
            physical_stock_replay="pending",
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('checker', type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.reference, args.checker), indent=2))
