"""Make an unprivileged launch directory for retries of the layer 0 integration test."""
from pathlib import Path
import sys

src=Path(sys.argv[1]).resolve()
here=Path(__file__).resolve().parent
image=sys.argv[2] if len(sys.argv)>2 else "ga10x-hc-input.iso"
(here/image).symlink_to(src/image)
(here/"pair-window.sh").write_bytes((src/"pair-window.sh").read_bytes())
runner=(src/"pair_3090.py").read_text()
def edit(old,new):
    global runner
    if runner.count(old)!=1: raise ValueError(old)
    runner=runner.replace(old,new)
edit("import math","import math\nfrom hold_guest import await_image")
edit('"-serial", "stdio", "-monitor", "none",','"-serial", "stdio", "-monitor", "none", "-qmp", f"unix:{tmp}/monitor.sock,server=on,wait=off",')
edit('''            caps = check_boot(guest, bool(args.gpus), args.reduction or args.four, ranks, args.qfn, bool(args.ple_table), args.dn_conv)
            guest.send(b"reboot\\r")
            if check_boot(guest, bool(args.gpus), args.reduction or args.four, ranks, args.qfn, bool(args.ple_table), args.dn_conv) != caps:
                raise RuntimeError("PCIe P2P capability changed across guest reboot")''','''            current=args.iso
            completed=0
            caps=None
            while completed<2:
                try:
                    observed=check_boot(guest, bool(args.gpus), args.reduction or args.four, ranks, args.qfn, bool(args.ple_table), args.dn_conv)
                except RuntimeError as exc:
                    compute_errors = ("Mixer or DeltaNet input projection differs", "Live opening mixer",
                                      "Layer 0 convolution", "Recurrent matrix", "Gated norm",
                                      "Collective output differs", "Feed-forward mixer failed",
                                      "Expert router failed", "Expert arithmetic failed", "Layer exit failed", "PLE integration failed",
                                      "Opening DeltaNet failed", "Opening MoE failed", "Opening sparse attention failed")
                    if not args.gpus or not str(exc).startswith(compute_errors):
                        raise
                    current=await_image(guest,args.log,Path(tmp)/"monitor.sock",current)
                    print("Replacement ISO",current,flush=True)
                    completed=0
                    guest.send(b"reboot\\r")
                    continue
                if completed and caps!=observed: raise RuntimeError("PCIe capabilities changed")
                caps=observed
                completed+=1
                if completed<2: guest.send(b"reboot\\r")''')
(here/"pair_3090.py").write_text(runner)
