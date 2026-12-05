"""Build the packed-activation all-gather from checked draft mixer tile ownership."""
from itertools import groupby


def window_plan(tiles, length):
    """Each row is produced by one rank or independently replicated on all four."""
    by_extent = {}
    for tile in tiles:
        pos, n, rank = tile["position"], tile["rows"], tile["rank"]
        if not (0 <= rank < 4 and 0 <= pos < length and 1 <= n <= min(length-pos,512-pos%512)):
            raise ValueError(f"Draft mixer extent is outside its window at {pos}")
        scope = tile["scope"]
        if scope == "owned" and "xh" not in tile["fields"]:
            raise ValueError(f"Rank {rank} has no packed FP16 source at row {pos}")
        by_extent.setdefault((pos,n), []).append((scope,rank))

    owners = []
    for (pos,n), producers in sorted(by_extent.items()):
        if pos != len(owners):
            raise ValueError(f"Gap or overlap in draft mixer coverage at row {pos}")
        if len(producers) == 1 and producers[0][0] == "owned":
            owner = producers[0][1]
        elif sorted(producers) == [("replicated",rank) for rank in range(4)]:
            owner = None
        else:
            raise ValueError(f"Inconsistent draft mixer ownership at row {pos}")
        owners.extend([owner]*n)
    if len(owners) != length:
        raise ValueError("Draft mixer ownership ends before the prompt")

    for start in range(0,length,512):
        window = owners[start:start+512]
        offset = 0
        for owner, group in groupby(window):
            rows = sum(1 for _ in group)
            if owner is not None:
                yield start,owner,offset,rows
            offset += rows
        # Recast contiguous gathered rows together after every producer has published.
        offset = 0
        for gathered, group in groupby(owner is not None for owner in window):
            rows = sum(1 for _ in group)
            if gathered:
                yield start,4,offset,rows
            offset += rows
