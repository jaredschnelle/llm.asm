"""The second draft append can change GPU owners at a cache stripe boundary."""
import unittest
from unittest.mock import patch

from prefill_cache_reference import CacheLayout
import prefill_chain_prepared as prepared


class CacheStripeBoundary(unittest.TestCase):
    def test_next_token_changes_owner(self):
        length = 3
        capacity = 2
        widths = (512, 512, 8, 8)
        # Each plane has its own token-dependent byte pattern, including scale planes.
        def plane(case, token, index):
            return bytes([1 + case * 32 + token * 4 + index]) * widths[index]

        def cache(case, rank, end):
            # Independent oracle: enumerate this rank's local tokens in physical slot order.
            return b"".join(plane(case, token, i) if token < end else bytes(width)
                            for i, width in enumerate(widths)
                            for token in (rank, rank + 4))

        def prefixes(_):
            for case in range(2):
                for rank in range(4):
                    data = cache(case, rank, length)
                    layout = CacheLayout(4, rank, 1, capacity, length)
                    yield (case, length-1, 64, rank, 1, len(data)), "cache", layout, data

        def endpoints(config, key, fields, label, positions):
            pos, = positions
            self.assertEqual(pos, length if key == "chain_prepared" else length + 1)
            for case in range(2):
                for rank in range(4):
                    for depth, _, size, unit in fields:
                        data = bytes(size)
                        if depth == 112 and rank == pos % 4:
                            data = b"".join(plane(case, pos, i) for i in range(4))
                        yield (case, pos, depth, rank, 1, size), label, unit, data

        with patch.object(prepared, "cache_references", prefixes), patch.object(prepared, "final_references", endpoints):
            for second in (False, True):
                rows = [r for r in prepared.references({"ffn_length": length}, second) if r[0][2] == 112]
                self.assertEqual(len(rows), 8)
                end = length + 1 + int(second)
                for (case, pos, _, rank, _, _), _, layout, actual in rows:
                    self.assertEqual((pos, layout.length), (end - 1, end))
                    self.assertEqual(actual, cache(case, rank, end))


if __name__ == "__main__":
    unittest.main()
