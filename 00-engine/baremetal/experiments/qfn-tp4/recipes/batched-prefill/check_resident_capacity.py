"""Read the two-boot rank-local RM capacity control; a firmware refusal is a result."""
import re

H = rb"([0-9A-F]{16})"
END = b"QFN four-rank VRAM capacity check complete"
RANK = rb"QFN PEER backing target=" + H
REQUEST = rb"QFN PEER backing bounded=" + H + rb" requested=" + H
REGION = rb"QFN FB base=" + H + rb" limit=" + H + rb" reserved=" + H + rb" protected=" + H + rb" tag=" + H
GRANT = rb"QFN PEER backing offset=" + H + rb" size=" + H


def check(serial, requests, owner_rank=None):
    end = END if owner_rank is None else b"QFN one-card VRAM allocation check complete"
    parts = serial.split(end)
    if len(requests) != 4 or len(parts) != 3 or b"PAIR FAILED" in serial or b"backing control FAILED" in serial:
        raise ValueError("incomplete four-rank capacity test")
    boots = []
    for boot in parts[:-1]:
        sections = re.split(RANK, boot)
        expected_ranks = list(range(4)) if owner_rank is None else [owner_rank]
        if [int(n,16) for n in sections[1::2]] != expected_ranks:
            raise ValueError("unexpected rank order")
        ranks = []
        for rank, section in zip(expected_ranks,sections[2::2]):
            items = re.split(REQUEST, section)
            region_values = [tuple(int(v,16) for v in row) for row in re.findall(REGION, items[0])]
            if not region_values or len(region_values)>16:
                raise ValueError("missing framebuffer regions")
            if any(lo>hi or reserved>hi-lo+1 or protected not in (0,1)
                   for lo,hi,reserved,protected,_ in region_values):
                raise ValueError("invalid framebuffer region metadata")
            sizes = [65536, *requests[rank]]
            if len(items)!=10 or any(int(n,16) for n in items[1::3]) or [int(n,16) for n in items[2::3]]!=sizes:
                raise ValueError("unexpected allocation requests")
            results = []
            for requested, text in zip(sizes,items[3::3]):
                grants = re.findall(GRANT,text)
                refused = text.count(b"QFN PEER backing unavailable")
                released = text.count(b"QFN PEER backing released")
                statuses = re.findall(rb"fn=(?:0000000000000067 res|0000000000000040 rmSt)=" + H,text)
                if len(grants)==1 and released==1 and not refused and not statuses:
                    offset,length = (int(v,16) for v in grants[0])
                    needs_offset = owner_rank is None or requested == 65536
                    if length < requested or length%4096 or (needs_offset and (offset%4096 or offset+length >= 1<<64)):
                        raise ValueError("invalid backing grant")
                    grant = dict(requested=requested, granted=length, released=True)
                    if needs_offset:
                        grant["offset"] = offset
                    results.append(grant)
                elif refused==1 and len(statuses)==1 and not grants and not released:
                    status = int(statuses[0],16)
                    if status in (0,0xdeadbeef) or requested==65536:
                        raise ValueError("failed allocation control or transport")
                    results.append(dict(requested=requested, rm_status=status))
                else:
                    raise ValueError("ambiguous allocation outcome")
            regions = [dict(zip(("base","limit","reserved","protected","tag"), row)) for row in region_values]
            ranks.append(dict(rank=rank, regions=regions, requests=results))
        boots.append(ranks)
    return dict(boots=boots, scope="Independent local allocation sizes, each released before the next. No GPU mappings, transfers or decode timings.")
