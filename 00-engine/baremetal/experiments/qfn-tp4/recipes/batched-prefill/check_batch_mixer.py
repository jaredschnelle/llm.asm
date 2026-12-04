"""Validate two physical boots of the four-rank stock prefill mixer probe."""
import argparse
from pathlib import Path


BOOT = b"M0 EFI x64 / boot-device filesystem"


def temporal_markers(full_prompts=False,ple_gpu=False,layer1_dn=False,layer1_ffn=False,layer1_experts=False,stream=False,sparse=False,prepared=False,attention=False,through_layer=None):
    events = []
    for prompt in range(2):
        for offset in ((0,512,1024) if full_prompts else (0,512)):
            def marker(stage,rank,result):
                label = (stage+" ") if stage else ""
                if offset == 1024 and result.startswith("512 "):
                    result = "70 "+result[4:]
                return f"QFN BATCH {label}prompt={prompt:016X} offset={offset:016X} rank={rank:016X} PASS {result}".encode()
            events.extend(marker("",rank,"512 live rows through the layer 0 DeltaNet") for rank in range(4))
            for rank in range(4):
                events.extend(marker(stage,rank,result) for stage,result in (
                    ("REDUCTION","512 live four-rank residual rows"),
                    ("FFN","512 live feed-forward mixer rows"),
                    ("ROUTER","512 live top-10 expert selections and gates"),
                    ("EXPERT","512 live routed expert partials")))
            events.extend(marker("EXIT",rank,"512 live layer 0 output rows") for rank in range(4))
            if ple_gpu:
                for rank in range(4):
                    events.append(marker("L1",rank,"512 live PLE and layer 1 mixer rows"))
                    if layer1_dn:
                        events.append(marker("L1DN",rank,"512 live layer 1 DeltaNet rows"))
            if layer1_ffn:
                for rank in range(4):
                    events.append(marker("L1REDUCE",rank,"512 live four-rank residual rows"))
                    events.append(marker("L1FFN",rank,"512 live feed-forward mixer rows"))
                    if layer1_experts:
                        events.append(marker("L1ROUTER",rank,"512 live top-10 expert selections and gates"))
                        events.append(marker("L1EXPERT",rank,"512 live routed expert partials"))
                if layer1_experts:
                    events.extend(marker("L1EXIT",rank,"512 live layer 1 output rows") for rank in range(4))
                    events.extend(marker("L2INPUT",rank,"512 live layer 2 attention inputs") for rank in range(4))
                    if stream:
                        events.extend(marker("L2DN",rank,"512 live layer 2 DeltaNet rows") for rank in range(4))
                        for rank in range(4):
                            events.append(marker("L3INPUT",rank,"512 live layer 3 attention inputs"))
                            if sparse:
                                events.append(marker("L3PROJ",rank,"512 live sparse QKV and index rows"))
                        if prepared:
                            events.extend(marker("L3Q",rank,"512 gathered sparse Q/K/V rows") for rank in range(4))
                        if attention:
                            events.extend(marker("L3ATT",rank,"512 local sparse attention rows") for rank in range(4))
                            events.extend(marker("L3OUT",rank,"512 combined and projected sparse rows") for rank in range(4))
                        if through_layer is not None:
                            for li in range(4,min(through_layer+2,48)):
                                events.extend(marker(f"L{li}INPUT",rank,"512 gathered next-layer inputs") for rank in range(4))
                            if through_layer == 47 and offset == 1024:
                                events.append(f"QFN BATCH FIRST prompt={prompt:016X} PASS distributed greedy token".encode())
    events.append(b"QFN BATCH PASS all 1094 rows of both prompts on four ranks" if full_prompts else
                  b"QFN BATCH PASS first 1024 rows of both prompts on four ranks")
    return events


def verify(data, quant=False, projection=False, deltanet=False, residual=False, ffn=False, router=False, experts=False, two_chunks=False, full_prompts=False, ple_inputs=False, ple_gpu=False, layer1_dn=False, layer1_ffn=False, layer1_experts=False, stream=False,sparse=False,prepared=False,attention=False,through_layer=None):
    attention = attention or through_layer is not None
    prepared = prepared or attention
    sparse = sparse or prepared
    stream = stream or sparse
    layer1_experts = layer1_experts or stream
    layer1_ffn = layer1_ffn or layer1_experts
    layer1_dn = layer1_dn or layer1_ffn
    ple_gpu = ple_gpu or layer1_dn
    ple_inputs = ple_inputs or ple_gpu
    full_prompts = full_prompts or ple_inputs
    router = router or experts
    ffn = ffn or router
    residual = residual or ffn
    deltanet = deltanet or residual
    boots = data.split(BOOT)[1:]
    if len(boots) < 2:
        raise ValueError("expected two guest boots")
    for boot, command in zip(boots[-2:], (b"m0> reboot", b"m0> shutdown")):
        lines = boot.splitlines()
        if any(word in boot for word in (b"mismatch word", b"PAIR FAILED", b"QFN BATCH FAILED")):
            raise ValueError("firmware reported a failed comparison")
        markers = [
            b"QFN EXPERT DISK PASS after ExitBootServices: 49 layers, 4 group CRCs",
            b"QFN TRUNK DISK PASS first and last packets after ExitBootServices",
            b"QFN HEAD DISK PASS first and last weight tiles",
            b"QFN DECODE DISK PASS layer zero and post-boot n-gram gather",
        ]
        if ple_inputs:
            markers.append(b"QFN PLE INPUT PASS both 1094-token prompts, 35008 lookups and 5601280 BF16 words")
        for bdf in (0x28, 0x30, 0x38, 0x40):
            markers.append(f"PAIR R610 PCIe caps BDF={bdf:016X} read={2:016X} write={2:016X}".encode())
        results = [f"QFN BATCH prompt={p:016X} rank={r:016X} PASS first 512 live prompt rows and seven stock mixer outputs".encode()
                   for p in range(2) for r in range(4)]
        if deltanet:
            results = [result + b" and complete stock layer 0 DeltaNet" for result in results]
        elif quant or projection:
            results = [result + b" and checked INT8 input" for result in results]
        if projection and not deltanet:
            results = [result + b" and W4A8 projection" for result in results]
        if residual:
            ordered = []
            for prompt in range(2):
                ordered.extend(results[prompt*4:prompt*4+4])
                for rank in range(4):
                    ordered.append(f"QFN BATCH REDUCTION prompt={prompt:016X} rank={rank:016X} PASS 512 live four-rank residual rows".encode())
                    if ffn:
                        ordered.append(f"QFN BATCH FFN prompt={prompt:016X} rank={rank:016X} PASS 512 live feed-forward mixer rows".encode())
                    if router:
                        ordered.append(f"QFN BATCH ROUTER prompt={prompt:016X} rank={rank:016X} PASS 512 live top-10 expert selections and gates".encode())
                    if experts:
                        ordered.append(f"QFN BATCH EXPERT prompt={prompt:016X} rank={rank:016X} PASS 512 live routed expert partials".encode())
                if experts:
                    ordered.extend(f"QFN BATCH EXIT prompt={prompt:016X} rank={rank:016X} PASS 512 live layer 0 output rows".encode() for rank in range(4))
            results = ordered
        results.append(b"QFN BATCH PASS both prompt openings on four ranks")
        if two_chunks or full_prompts:
            results = temporal_markers(full_prompts,ple_gpu,layer1_dn,layer1_ffn,layer1_experts,stream,sparse,prepared,attention,through_layer)
        batch_lines = [line for line in lines if line.startswith(b"QFN BATCH ")]
        launch_prefix = b"QFN BATCH TC2 launching rank="
        expected_lines = results
        if attention and any(line.startswith(launch_prefix) for line in batch_lines):
            # The diagnostic firmware prints one launch before each rank's attention result.
            # Require every such line in its exact position and preserve all result checks.
            expected_lines = []
            for result in results:
                if result.startswith(b"QFN BATCH L3ATT prompt="):
                    rank = result.split(b" rank=", 1)[1].split(b" ", 1)[0]
                    expected_lines.append(launch_prefix + rank)
                expected_lines.append(result)
        if batch_lines != expected_lines:
            raise ValueError("unexpected prompt, rank or batch result")
        markers.extend([*results, command])
        if command == b"m0> shutdown":
            markers.append(b"ACPI S5 shutdown")
        cursor = 0
        for marker in markers:
            if lines.count(marker) != 1:
                raise ValueError(f"missing or duplicate marker {marker!r}")
            cursor = lines.index(marker, cursor) + 1
    return BOOT + BOOT.join(boots[-2:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--quant", action="store_true", help="require packed INT8, scale and counter comparisons")
    parser.add_argument("--projection", action="store_true", help="also require the 512 by 4096 projection on every rank")
    parser.add_argument("--deltanet", action="store_true", help="require the full batched DeltaNet on every rank")
    parser.add_argument("--residual", action="store_true", help="also require the four-rank attention residual on every rank")
    parser.add_argument("--ffn", action="store_true", help="also require the feed-forward mixer on the live four-rank residual")
    parser.add_argument("--router", action="store_true", help="also require all layer-zero routing logits, choices and gates")
    parser.add_argument("--experts", action="store_true", help="also require the local expert partials and complete layer-zero output")
    parser.add_argument("--two-chunks", action="store_true", help="require both successive 512-row layer-zero windows for each prompt")
    parser.add_argument("--full-prompts", action="store_true", help="also require the live final 70-row layer-zero window")
    parser.add_argument("--ple-inputs", action="store_true", help="also require the full layer-one n-gram inputs")
    parser.add_argument("--ple-gpu", action="store_true", help="also require all live layer-one injections and attention mixer inputs")
    parser.add_argument("--layer1-deltanet", action="store_true", help="also require the full layer-one DeltaNet on every rank")
    parser.add_argument("--layer1-ffn", action="store_true", help="require the live layer-one reduction and feed-forward mixer")
    parser.add_argument("--layer1-experts", action="store_true", help="require the full layer-one exit and gathered layer-two input")
    parser.add_argument("--stream-layer2",action="store_true",help="require layer two and the gathered input to sparse attention")
    parser.add_argument("--sparse-projections",action="store_true",help="require both native sparse input projections")
    parser.add_argument("--sparse-prepare",action="store_true",help="require live preparation and exchange of all query heads")
    parser.add_argument("--sparse-attention",action="store_true",help="require all local, combined and projected sparse rows")
    parser.add_argument("--through-layer",type=int,choices=range(3,48),help="require gathered inputs and, at layer 47, the first generated token of each full prompt")
    args = parser.parse_args()
    checked = verify(args.serial.read_bytes(), args.quant, args.projection, args.deltanet, args.residual, args.ffn, args.router, args.experts, args.two_chunks, args.full_prompts, args.ple_inputs, args.ple_gpu, args.layer1_deltanet, args.layer1_ffn, args.layer1_experts,args.stream_layer2,args.sparse_projections,args.sparse_prepare,args.sparse_attention,args.through_layer)
    with args.destination.open("xb") as output:
        output.write(checked)
