"""Prepare guarded acceptance cases for each active draft width."""
import struct

PAD = -727771
WORDS = 32


def cases(m, ids):
    # Each case holds a full GPU input block followed by its expected post-accept state.
    def case(targets, proposals, accepted):
        state = [PAD] * WORDS
        verify = [17, *proposals]
        state[:m] = verify
        state[4:4+m] = targets
        state[8] = 1094
        state[15:17] = [29, 31]
        out = state.copy()
        emitted = accepted + 1
        out[8:10] = [1094+emitted, emitted]
        out[11] = 1094
        out[13] = accepted
        out[15:17] = (state[15:17] + verify[:emitted])[-2:]
        out[19:20+emitted] = [emitted, *targets[:emitted]]
        return struct.pack("<64i", *state, *out)

    targets = list(ids[:m])
    for accepted in range(m):
        proposals = targets[:-1]
        if accepted < len(proposals):
            proposals[accepted] ^= 1
        yield case(targets, proposals, accepted)
    if m > 1:
        for eos in (248044, 248046):
            stop = m-2
            with_stop = targets.copy()
            with_stop[stop] = eos
            yield case(with_stop, with_stop[:-1], stop)


def pack_cases(build):
    ids = struct.unpack("<4i", (build/"mp-tokens.i32").read_bytes())
    if any(i in (248044,248046) for i in ids[:3]):
        raise ValueError("Directed prefix cases require non-EOS proposals")
    data = bytearray()
    offsets = []
    for m in range(1,5):
        offsets.append(len(data))
        for case in cases(m, ids):
            data.extend(case)
    offsets.append(len(data))
    (build/"mv-cases.bin").write_bytes(data)
    (build/"mv-offsets.bin").write_bytes(struct.pack("<5I", *offsets))
