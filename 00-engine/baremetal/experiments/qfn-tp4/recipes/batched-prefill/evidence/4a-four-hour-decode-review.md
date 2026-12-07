# Four-hour DHD decode review · December 7, 2026

At 2:35 AM Eastern we paused implementation and benchmarking. The four headless RTX 3090s have yet to produce a correct resident UEFI decode measurement. The physical service was idle at the checkpoint. The three reviews covered the Chevron execution path, the UEFI execution path, and the four-card hardware budget.

## Measured performance

| Workload | Prompt A | Prompt B | Timing boundary |
| --- | ---: | ---: | --- |
| Four-card resident UEFI | Unmeasured | Unmeasured | Requires correct logits and output IDs, zero model-device reads and zero immutable-weight upload bytes after preload |
| Physical streaming UEFI | — | 0.07911 committed tokens/s | Host receipt of first to last committed token, 511 intervals across 512 verified outputs in 6,459.222222 s |
| Matched November Chevron, MTP3, CE configuration | 343.23 tokens/s | 385.49 tokens/s | 511 commits after prefill in 1.488803 s and 1.325585 s |
| Pinned Chevron CLI, speculation disabled | 5.70 ms/token mean | 5.69 ms/token mean | 511 host-timed, synchronized single-token steps per prompt, with all 512 output IDs matching each November reference |

The single-token comparison leaves about 4.3 ms per token above Chevron's measured time before reaching the 10 ms ceiling. November's speculative server committed 511 tokens in 174 and 154 openings. At that acceptance rate, a complete opening must average **less than 29.37 ms for A and 33.18 ms for B**. Chevron averaged 8.56 and 8.61 ms respectively. A change in acceptance changes the budget. The November server samples used 1,094 input tokens and 512 output tokens with zero cached input, one request per prompt. A separate December server replay generated different token sequences. [November archive](4a-november-mtp3.json) · [UEFI delivery clock](4a-observed-reply-rates.json) · [CLI reference generator](../../../reference/replay_november_cli.py)

## Why the streaming result was slow

- Across four physical openings and 12 new tokens, the guest requested 30.27 GB in 63,851 reads from the experts image. The host process recorded zero physical storage reads in that interval. Keeping the file in the OS cache still incurred guest requests, packet checks and staging for the GPU. Neither the guest block counters nor the CPU samples measure PCIe bandwidth. [Physical block counters](4a-live-reply-block-reads.json)
- The full target opening's streaming sparse QKV and index code alone splits 668,467,200 bytes into 163,200 synchronous 4 KiB copy submissions. This is a count derived from the kernel inputs and loop bounds. The resident branches remove those submissions in the staged guest. The wall-time saving on UEFI awaits measurement. [Sparse kernel bindings](4a-resident-target-sparse.json)
- 188 of 228 physical guest CPU samples were in a semaphore wait. The launch helper reuses one executable slot, copies kernel code, clears arguments, and its submit path invalidates caches and waits for completion. Rank exchange uses two synchronized host-staged copies per chunk. The samples cannot assign the wait to compute, copy, or launch overhead. Chevron replays a graph over resident weights and lets dependent device work run before the host waits for the completed speculative step. [Physical CPU profile](4a-active-decode-cpu-profile.json)
- The staged pools require 17.40–17.43 GB per rank for the fields currently covered. The UEFI driver controls have exercised modeled memory, and the physical guest still lacks driver-owned rank allocations, mapped addresses, and a live call to the expert preloader. DeltaNet arguments, packet metadata and the immutable source audit also remain open. Linux CUDA placement and the two no-device UEFI boots provide separate controls. [Staged pool sizes](4a-resident-draft-output.json) · [UEFI allocation evidence](4a-inference-guest-pma.json) · [Transfer audit coverage](4a-resident-transfer-audit.json)

## Latency budget

The target's top ten routed experts plus its shared expert imply 1.338 GB of active packed expert weights across the four cards for one target row over 48 layers. With four verification rows and one fetch per distinct active group, the modeled mean per rank is 0.335–1.247 GB of expert weights. Adding the staged target trunk and head gives roughly 1.72–2.63 GB per rank per target opening before draft, KV, activations and repeated fetches. At an assumed sustained 400 GB/s per card this component takes 4.3–6.6 ms with concurrent ranks. Actual rank imbalance and effective bandwidth must be measured.

| Critical-path component per MTP3 opening | Working allowance |
| --- | ---: |
| Target and draft math, including local weight traffic | 12 ms |
| Target's 96 residual collectives | 5 ms |
| Additional draft, sparse, PLE and state movement | 4 ms |
| Exposed host submission and commitment time | 4 ms |
| **Total** | **25 ms** |

At November's acceptance this budget gives **117 and 133 committed tokens/s**. These are conditional projections. Record exclusive critical-path time so overlapping rank work is counted once. The 5 ms collective allowance requires an average below 52.1 µs for each of 96 operations. On the same four cards, the Linux graph measured 11.41 µs for four rows, or about 1.10 ms for 96. A hypothetical serialized 12-pair relay of a 40,960-byte activation per collective would move 45 MiB. At the historical UEFI pair-copy bandwidth that would take roughly 96–167 ms. The actual resident execution path needs its own collective measurement.

## Ranked implementation and tests

1. **Establish ownership first.** On one headless card prove a supported driver allocation, mapping, copy, readback and release in the UEFI guest. Then allocate the required pool on all four ranks, invoke the preloader from the real entry point, and verify its receipts. Keep allocations live through both prompts. An unavailable driver call should identify its exact owner and return status. A no-device pass does not advance this hardware milestone. Keep desktop GPU 6369 excluded.
2. **Make residency observable.** Bind remaining DeltaNet tensors and retain immutable packet metadata. Classify post-preload weight uploads from every source, including host RAM and scratch destinations. Record both model-device read counters from the end of the single preload through the second prompt. Treat weight reloads, eviction, incorrect logits, or an ID mismatch as a failed resident run. Keep the PLE ngram payload in system RAM.
3. **Time the first short, correct decode.** Prefer the existing ordinary one-row path for comparison with the matched 5.7 ms CLI result. If the existing 16-output MTP3 case is runnable first, measure it immediately. Use matching 1,094-token inputs, report seed/commit counts explicitly, and record actual elapsed time and acceptance for every opening. Time preload, prefill, decode, result transfer and reference comparison separately. Include end-to-end commit delivery alongside the engine clock. The first report should give the speed even if it misses the target.
4. **Optimize the measured bottleneck.** Collect per-rank compute/copy submissions, bytes and wait time, plus slowest-rank opening completion. Time one or four rows over 96 dependent target-sized collectives using the available supported transport. Compare against the 5 ms collective budget. If host/rank serialization dominates, preload immutable kernel code, prepare reusable launch records, submit independent ranks together and wait at dependencies. If transfers dominate, coalesce activation copies and avoid redundant rank broadcasts. Recheck correctness and the complete opening after each change. No long streaming replay is needed.
5. **Validate sustained throughput.** Once the short path is correct, run both complete matched cases and compare warm prefill, end-to-end decode and MTP3 acceptance to the November rows. Report both UEFI clocks and prompt-specific outputs. Keep phase 4B pending. End experiments early enough to restore DHD and report by 10:00 AM Eastern.

### DHD evidence paths

- Matched single-token logs and reference digests under `/mnt/llm-experiments/staging/qfn-sparse-boundary-Ic7c9g/november-reference/`, especially line 62 of each rank log.
- Chevron graph, acceptance and commit flow in `/home/jafa/llm/experiments/rank-order-20261103/runtime/src/flash/flash.cu` around lines 5759, 6015 and 6065. Server timing in `runtime/server/metrics.py`.
- Collective evidence in `/home/jafa/llm/experiments/rank-order-20261103/original-four-20261106/micro/bench-r0-3201.log`.
- Current staged firmware in `/home/jafa/llm/experiments/dhd-uefi-3090/staging/qfn-resident-ple-bP2ys7/draft-output-LnxSdh/image/firmware/`. See `ga10x_hc_input.inc`, `ga10x_pair_reduce.inc`, and `ga10x_m2.inc` in its driver directory.

### Driver ownership follow-up at 3:10 AM Eastern

The staged inference guest cannot yet map the local allocation returned on GPU 8c4c through the stock CPU resource manager. Rebuilding its OpenRM module reproduced the staged text, data, symbols and relocation includes byte for byte. Its ELF exports the portable runtime and metadata services. It does not include `coreInitializeRm`, `rmapiMapWithSecInfo`, `virtmemMapTo_IMPL`, or their paired teardown entry points. No native map call ran, so there is no mapping status or resident decode time to report. The earlier `NV_ERR_NO_MEMORY` came from the separate full-size allocation request. [Physical one-card result](4a-one-card-allocation-policy.json)

For this GSP-client configuration, the pinned R610 source defaults to split virtual-address management. The supported local framebuffer branch calls `dmaAllocMap` on the CPU RM, returns the allocated GPU VA, and registers the mapping against the client's objects. The corresponding unmap releases it. The Linux CUDA control used UVM external allocation mapping. These observations explain why copying the successful allocation flags or repeating the UEFI size test cannot supply a usable GPU VA. [Driver configuration](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/gpu/gpu_registry.c#L169-L181) · [Local framebuffer mapping](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/57130a2702d565be81200ea2e114abcb0455e8bb/src/nvidia/src/kernel/mem_mgr/virtual_mem.c#L1429-L1459)

A relocatable link of all 1,055 compiled driver objects, retaining stock core startup and shutdown, referenced 203 external symbols. The current inference guest lacks 177 of those names. Retaining the stock map and unmap entry points plus their virtual-memory implementations referenced 185, of which 159 are absent. These counts cover all branches retained by the linker. They do not estimate how many services the single-card test will execute. The next integration result must establish a real CPU-RM client, device and local address space on the assigned headless card, then map the owned allocation and verify a data round trip before teardown. Capture the first failing stock call and its status. The link audit and exact rebuilt module are archived on DHD in `/home/jafa/llm/experiments/dhd-uefi-3090/staging/qfn-resident-ple-bP2ys7/stock-local-map-YuC2QU`.

## December 7 follow-up on serial transfers

The linked target reduction makes 12 directed transfers per collective. Executing its CPU instructions with simulated successful GPU calls counted 72 copy submissions for a single 10,240-byte row and 240 for four rows. Across 96 target collectives this gives 6,912 and 23,040 blocking submissions, respectively, before local copies and reduction kernels. The 5 ms collective budget allows 52 µs per collective, including its final sum on every rank.

On two earlier DHD boots, the sum of the 12 measured edge medians was 0.102 ms for 64 bytes per edge and 28.92–28.97 ms for 1 MiB. Interpolating by 4 KiB staging chunks projects 31.5 ms for single-row exchanges or 107.4–107.6 ms for four-row exchanges across the target. The full opening budget for the November acceptance rates is 29.37–33.18 ms. Both projections need a measurement at the actual width.

The new `decode-edge-media` target checks 10,240 and 40,960 bytes on every directed edge. Pass `--four --decode-edges` to the four-GPU runner. Setup, destination poisoning and comparison sit outside the timed interval. The first attempt and the retry after a host reboot both stopped at GPU 8bb7's framebuffer geometry check, before any sample. DHD was restored after each attempt. The next hardware step is to establish why that card's geometry is unavailable at guest discovery before scheduling another four-card handoff. The supported single-card resource-manager work can proceed independently. [Measurements, trace counts and restoration](4a-decode-edge-costs.json)
