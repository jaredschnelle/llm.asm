"""Replay the layer-three attention and expert reductions for four speculative rows."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from pack_hyper import H, RW, STREAMS
from replay_target_layer0_exit import gate_weights, injection_gates
from target_sparse_output import packet_span
from verify_mtp_full_residual import compile_reducer
from verify_mtp_full_scores import source
from verify_mtp_residual import reduce_rows


def compare_exit(actual, expected):
    got = np.frombuffer(actual, "<f4")
    want = np.frombuffer(expected, "<f4")
    if got.size != 4*RW or want.shape != got.shape:
        raise ValueError("Wrong layer-three exit shape")
    matches = np.isfinite(got) & np.isfinite(want) & np.isclose(got,want,atol=1e-6,rtol=1e-5)
    if not matches.all():
        first = int(np.flatnonzero(~matches)[0])
        raise ValueError(f"Layer-three exit differs at row {first//RW}, lane {first%RW}")
    return dict(values=got.size, bit_identical=int(np.count_nonzero(got.view('<u4')==want.view('<u4'))),
                max_absolute_error=float(np.max(np.abs(got.astype(np.float64)-want))))


def rank_contributions(reducer, before, gates, partials, reference, root):
    """Measure each sender's effect by zeroing its partial in the rank-ordered sum."""
    zero = root/'zero-partial.f32'
    zero.write_bytes(bytes(4*H*4))
    full = np.frombuffer(reference, '<f4')
    contributions = []
    for rank in range(4):
        sources = list(partials)
        sources[rank] = zero
        dest = root/f'without-rank-{rank}'
        reduce_rows(reducer,4,before,gates,sources,dest)
        reduced = np.fromfile(dest/'residual.f32', '<f4')
        if reduced.shape != full.shape or not np.isfinite(reduced).all():
            raise ValueError("Invalid residual in a rank-omission replay")
        outside = ~np.isclose(reduced,full,atol=1e-6,rtol=1e-5)
        contributions.append(dict(rank=rank, values_outside_tolerance=int(outside.sum()),
                                  max_absolute_delta=float(np.max(np.abs(reduced.astype(np.float64)-full)))))
    return contributions


def replay(capture, image, packed, *, check_second_contributions=False):
    config = json.loads((image/'reload/verification.json').read_bytes())['projection_samples']
    manifest = (capture/'manifest.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != config['stock_manifest_sha256']:
        raise ValueError("Image and stock capture disagree")
    cases = json.loads(manifest)['cases']
    constants = (image/'firmware/build/tr_constants.inc').read_text()
    offset = re.search(r'^%define TR_FM_MIX (\d+)$',constants,re.M)
    entry = json.loads((packed/'manifest.json').read_bytes())['L03-mlp']
    if not offset or hashlib.sha256(packet_span(image/'media/deltanet.vmdk',int(offset[1]),6894080)).hexdigest() != entry['sha256']:
        raise ValueError("FFN mixer weights differ from the guest packet")
    weight = gate_weights(packed,'mlp',3)
    results = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        reducer = compile_reducer(root)
        for case in ('rank-0','rank-1'):
            folder = capture/case
            for opening in range(2):
                def files(field,size,replicated=False):
                    paths = [folder/f's{opening}-r{rank}-{field}' for rank in range(4)]
                    inputs = [source(folder,cases[case]['file_sha256'],p.name,size) for p in paths]
                    if replicated and len(set(inputs)) != 1:
                        raise ValueError(f"Rank replicas differ for {field}")
                    return paths

                before = files('prefix2-exit',4*RW*4,True)[0]
                injections = files('qsa3-p0-attention-inject',4*STREAMS*4,True)[0]
                projections = files('qsa3-p0-output-partial',4*H*4)
                attention = root/f'{case}-{opening}-attention'
                reduce_rows(reducer,4,before,injections,projections,attention)
                residual = attention/'residual.f32'
                gates = root/'ffn-gates.f32'
                gates.write_bytes(injection_gates(residual.read_bytes(),weight))
                partials = files('layer3-partial',4*H*4)
                expert = root/f'{case}-{opening}-expert'
                reduce_rows(reducer,4,residual,gates,partials,expert)
                expected = files('layer3-exit',4*RW*4,True)[0].read_bytes()
                result = compare_exit((expert/'residual.f32').read_bytes(),expected)
                if check_second_contributions and opening == 1:
                    for stage, base, inject, sources, full in (
                            ('attention',before,injections,projections,residual.read_bytes()),
                            ('expert',residual,gates,partials,expected)):
                        probe_root=root/f'{case}-{stage}-contributions'
                        probe_root.mkdir()
                        result[stage+'_rank_contributions']=rank_contributions(reducer,base,inject,sources,full,probe_root)
                results.append(dict(case=case,opening=opening,**result,
                                    attention_sum_sha256=hashlib.sha256((attention/'sum.f32').read_bytes()).hexdigest(),
                                    attention_residual_sha256=hashlib.sha256(residual.read_bytes()).hexdigest()))
    return dict(capture_manifest_sha256=config['stock_manifest_sha256'],ffn_mixer_sha256=entry['sha256'],
                layer=3,atol=1e-6,rtol=1e-5,openings=results,
                scope='CPU replay uses captured four-rank partials for attention and experts. FFN injection gates are recomputed from the matched mixer weights.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture','image','packed'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--check-second-contributions',action='store_true',
                        help="Measure the change in each second-opening reduction when one rank contributes zero")
    args = parser.parse_args()
    print(json.dumps(replay(args.capture,args.image,args.packed,check_second_contributions=args.check_second_contributions),indent=2))
