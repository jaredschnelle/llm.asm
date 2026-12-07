"""Reload a corrected test ISO while the physical devices remain in this QEMU process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time

@contextmanager
def qmp_commands(sock_path):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.settimeout(10)
        sock.connect(str(sock_path))
        with sock.makefile("rwb") as stream:
            if "QMP" not in json.loads(stream.readline()):
                raise RuntimeError("Missing QMP greeting")
            def execute(name,arguments=None):
                msg={"execute":name,"id":name}
                if arguments is not None: msg["arguments"]=arguments
                stream.write(json.dumps(msg).encode()+b"\n")
                stream.flush()
                while True:
                    reply=json.loads(stream.readline())
                    if reply.get("id")==name:
                        if "error" in reply: raise RuntimeError(reply["error"])
                        return reply["return"]
            execute("qmp_capabilities")
            yield execute


def change_iso(sock_path,old,new):
    with qmp_commands(sock_path) as execute:
        devices=[b["device"] for b in execute("query-block") if b.get("removable") and
                 b.get("inserted") and Path(b["inserted"]["file"]).resolve()==old.resolve()]
        if len(devices)!=1: raise RuntimeError("Could not identify the test CD by its backing file")
        execute("blockdev-change-medium",{"device":devices[0],"filename":str(new.resolve()),"format":"raw"})
        inserted=next(b["inserted"]["file"] for b in execute("query-block") if b["device"]==devices[0])
        if Path(inserted).resolve()!=new.resolve(): raise RuntimeError("CD change did not take effect")

def await_image(guest,serial,sock_path,current):
    # Only a kernel/activation failure reaches this point. PCI or firmware discovery failures
    # return immediately to the outer host restoration service.
    guest.expect_exact(b"m0> ",timeout=15)
    here=serial.parent
    ready=here/"awaiting-image"
    ready.write_text(str(current.resolve())+"\n")
    try:
        until=time.monotonic()+300
        while time.monotonic()<until:
            request=here/"next-iso"
            if request.exists():
                image=Path(request.read_text().strip()).resolve(strict=True)
                if not image.is_file() or image.suffix!=".iso": raise ValueError("Expected an ISO")
                change_iso(sock_path,current,image)
                os.replace(request,here/"used-image")
                return image
            if (here/"release").exists(): break
            time.sleep(1)
    finally:
        ready.unlink(missing_ok=True)
    guest.send(b"shutdown\r")
    guest.expect_exact(b"ACPI S5 shutdown",timeout=10)
    raise RuntimeError("Released the failed guest without another image")
