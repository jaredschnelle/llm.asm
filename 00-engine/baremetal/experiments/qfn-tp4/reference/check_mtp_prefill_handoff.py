"""Exercise the matched prefill receipt with the two archived prompts and paired failure cases."""
import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from mtp_prefill_handoff import validate


def ints(*words):
    return struct.pack(f"<{len(words)}i", *words)


def exercise(archive):
    cases = []
    for request in range(2):
        prompt = list(map(int, (archive / f"rank-{request}.ids").read_text().strip().split(",")))
        first = struct.unpack_from("<i", (archive / f"rank-{request}-output.i32").read_bytes())[0]
        drafts = [310, 419, 37]
        rows = [struct.pack("<f", 1.25 + n) * 10240 for n in range(3)]
        with TemporaryDirectory() as root:
            data = Path(root)/"prefill"
            opening = Path(root)/"opening"
            data.mkdir()
            opening.mkdir()
            # Exercise one fused batch and multiple batches with a separate final draft pass.
            windows = [1094] if request == 0 else [512,512,70]
            for rank in range(4):
                def put(pos, key, raw):
                    (data/f"r{rank}-p{pos}-{key}").write_bytes(raw)
                pos = 0
                for n in windows:
                    end = pos+n
                    last = end == len(prompt)
                    shifted = (prompt[1:] + [first])[pos:end]
                    put(pos, "batch", ints(n, last, first if last else -1, request))
                    put(pos, "tokens", ints(*prompt[pos:end]))
                    put(pos, "shifted", ints(*(shifted[:-1]+[-1] if last else shifted)))
                    if request:
                        put(pos, "fallback-input", ints(*shifted))
                    if last:
                        put(pos, "carry", rows[0])
                        put(pos, "draft", ints(drafts[0]))
                    pos = end
                for i in range(2):
                    put(pos+i, "chain-ids", ints(drafts[i],drafts[i+1]))
                    put(pos+i, "chain-input", rows[i])
                    put(pos+i, "chain-output", rows[i+1])
                prefix = f"s0-r{rank}-pre-"
                for key,raw in (("v",ints(first,*drafts)),("pos",ints(pos,0)),("history",ints(*prompt[-2:]))):
                    (opening/(prefix+key)).write_bytes(raw)
            good = validate(data,opening,prompt,first)
            def reject(paths, replacement):
                originals = [p.read_bytes() for p in paths]
                try:
                    for p,raw in zip(paths, originals):
                        p.write_bytes(replacement(raw))
                    try:
                        validate(data,opening,prompt,first)
                    except ValueError:
                        return
                    raise AssertionError(f"Accepted incorrect {paths[0].name}")
                finally:
                    for p,raw in zip(paths, originals):
                        p.write_bytes(raw)
            bad = [
                (f"p{pos-n}-batch", lambda raw: ints(n,1,first+1,request)),
                ("p0-tokens", lambda raw: ints(-1)+raw[4:]),
                (f"p{pos-n}-shifted", lambda raw: raw[:-4]+ints(first)),
                (f"p{pos-n}-draft", lambda raw: ints(55)),
                (f"p{pos}-chain-input", lambda raw: rows[2]),
                (f"p{pos+1}-chain-input", lambda raw: rows[0]),
                (f"p{pos+1}-chain-ids", lambda raw: ints(drafts[1],drafts[2]+1)),
                (f"p{pos+1}-chain-output", lambda raw: struct.pack("<f",float("nan"))+raw[4:]),
            ]
            if request:
                bad.append((f"p{pos-n}-fallback-input", lambda raw: raw[:-4]+ints(-1)))
            for key, change in bad:
                reject([data/f"r{rank}-{key}" for rank in range(4)],change)
            reject([data/f"r3-p{pos+1}-chain-output"],lambda raw: rows[1])
            reject([opening/"s0-r2-pre-history"],lambda raw: raw[::-1])
            reject([opening/"s0-r1-pre-pos"],lambda raw: ints(pos,1))
            assert validate(data,opening,prompt,first) == good
            cases.append(dict(prompt=request, rows=good["shifted_prompt_rows"], window_rows=windows,
                              compiled_cli_capture=False, corrupted_cases_rejected=len(bad)+3))
    return cases


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    print(json.dumps(exercise(parser.parse_args().archive),indent=2))
