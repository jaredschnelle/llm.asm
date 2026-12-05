"""Check each firmware projection report and require an orderly reboot and shutdown."""
from pexpect import EOF


def check_boot(guest, attention=False, cache=False, scores=False, residual=False, router=False, experts=False, post_expert=False, final_mixer=False, head=False, chain=False, chain_attention=False, chain_cache=False):
    errors = [b"QFN MTP PROJECTION FAILED", b"PAIR FAILED", b"QFN EXPERT DISK FAILED", b"m0> ", EOF]
    if guest.expect_exact([b"ExitBootServices OK", *errors]) != 0:
        raise RuntimeError("Projection guest failed before ExitBootServices")
    if guest.expect_exact([b"QFN MTP EMBEDDINGS PASS 4 resident rows", b"QFN MTP EMBEDDINGS FAILED", *errors]) != 0:
        raise RuntimeError("Resident checkpoint rows differ from the stock projection inputs")
    report = b"QFN MTP ATTENTION PROJECTIONS PASS rank=" if attention else b"QFN MTP PROJECTION PASS rank="
    if cache:
        report = b"QFN MTP CACHE PASS rank="
    # Check each device as it comes up so slow initialization cannot consume
    # the timeout for every rank and the first projection combined.
    for rank in range(4):
        marker = f"PAIR rank={rank:016X} guest BDF={(5+rank)*8:016X}".encode()
        if guest.expect_exact([marker, *errors]) != 0:
            raise RuntimeError(f"Missing physical rank {rank} at its assigned guest slot")
        if guest.expect_exact([b"*** M2 PASS: 256/256", *errors]) != 0:
            raise RuntimeError(f"Local compute and DMA bring-up failed for rank {rank}")
    score_report=b"QFN MTP FOUR-RANK ATTENTION PASS rows="
    residual_report=b"QFN MTP FOUR-RANK RESIDUAL AND MIXER PASS rows="
    router_report=b"QFN MTP FOUR-RANK ROUTER PASS rows="
    expert_report=b"QFN MTP FOUR-RANK EXPERTS PASS rows="
    post_report=b"QFN MTP FOUR-RANK EXPERT RESIDUAL PASS rows="
    final_report=b"QFN MTP FOUR-RANK FINAL MIXER PASS rows="
    head_report=b"QFN MTP FOUR-RANK DRAFT HEAD PASS rows="
    feedback_report=b"QFN MTP FOUR-RANK ACCEPT AND CARRY PASS rows="
    chain_report=b"QFN MTP FOUR-RANK CHAINED PROJECTION PASS rows="
    chain_attention_report=b"QFN MTP FOUR-RANK CHAINED ATTENTION INPUTS PASS rows="
    chain_cache_report=b"QFN MTP FOUR-RANK CHAINED CACHE PASS rows="
    all_phases=(chain_cache_report,chain_attention_report,chain_report,feedback_report,score_report,residual_report,router_report,expert_report,post_report,final_report,head_report)
    for rank in range(4):
        for rows in range(1, 5):
            if guest.expect_exact([report, *all_phases, *errors]) != 0:
                raise RuntimeError(f"Missing projection result for rank {rank}, rows {rows}")
            pattern = rb"^([0-9A-F]{16}) rows=([0-9A-F]{16})\r?\n"
            if guest.expect([pattern, *errors]) != 0:
                raise RuntimeError("Malformed projection result")
            observed = tuple(int(v, 16) for v in guest.match.groups())
            if observed != (rank, rows):
                raise RuntimeError(f"Expected rank {rank}, rows {rows}; got {observed}")
    if scores:
        for rows in range(1,5):
            markers=[score_report,residual_report] if residual else [score_report]
            if router:
                markers.append(router_report)
            if experts:
                markers.append(expert_report)
            if post_expert:
                markers.append(post_report)
            if final_mixer:
                markers.append(final_report)
            if head:
                markers.extend((head_report,feedback_report))
            if chain:
                markers.append(chain_report)
            if chain_attention:
                markers.append(chain_attention_report)
            if chain_cache:
                markers.append(chain_cache_report)
            for expected in markers:
                others=[marker for marker in all_phases if marker!=expected]
                if guest.expect_exact([expected, *others, report, *errors])!=0:
                    raise RuntimeError(f"Missing {expected!r} for {rows} rows")
                if guest.expect([rb"^([0-9A-F]{16})\r?\n", *errors])!=0 or int(guest.match.group(1),16)!=rows:
                    raise RuntimeError(f"Invalid {expected!r} for {rows} rows")
    if guest.expect_exact([b"m0> ", report, *all_phases, *errors[:3], EOF]) != 0:
        raise RuntimeError("Unexpected report after the final projection")


def verify_projection(guest, attention=False, cache=False, scores=False, residual=False, router=False, experts=False, post_expert=False, final_mixer=False, head=False, chain=False, chain_attention=False, chain_cache=False):
    check_boot(guest, attention, cache, scores, residual, router, experts, post_expert, final_mixer, head, chain, chain_attention, chain_cache)
    guest.send(b"reboot\r")
    check_boot(guest, attention, cache, scores, residual, router, experts, post_expert, final_mixer, head, chain, chain_attention, chain_cache)
