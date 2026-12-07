"""Execute the staged target preload and router binding with CPU-side copy events."""
import argparse
import ctypes as ct
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from check_prefill_gather import assemble
import check_ordinary_expert_bindings
import check_target_deltanet_bindings
import check_target_mixer_bindings
import check_target_sparse_bindings


def check(image, nasm):
    fw = image / "firmware"
    layout = json.loads((image / "reload/resident-target-trunk.json").read_bytes())
    sizes = json.loads((image / "reload/verification.json").read_bytes())["resident_weight_pool_bytes"]
    driver = fw / "drivers/nvidia_ga10x"
    flags = json.loads((fw / "build/s2_target_flags.json").read_bytes())
    assert "QFN_RESIDENT_TARGET_TRUNK" in flags
    begin = (driver / "verify_dma.inc").read_text().split("vf_begin:\n")[1]
    assert begin.index("call tt_preload_all") < begin.index("mov byte [wf_active],1")
    src = (driver / "ga10x_pair.inc").read_text()
    mtp_source = driver / "mtp_prefill_target_dn.inc"
    resident_mtp = mtp_source.exists() and "call tt_select_target_layer" in mtp_source.read_text()
    mtp_layer = "fm_desc" if resident_mtp else "tr_slab+12"
    prefill_layer = "bl_layer" if "call tt_select_prefill_layer" in (driver/"ga10x_batch_mixer.inc").read_text() else "tr_slab+12"
    selector = ""
    if resident_mtp:
        start = src.index("tt_select_target_layer:")
        selector = "global tt_select_target_layer, fm_desc\n" + src[start:src.index("%endif", start)]
    if prefill_layer == "bl_layer":
        start = src.index("tt_select_prefill_layer:")
        selector += "global tt_select_prefill_layer, bl_layer\n" + src[start:src.index("tt_select_target_layer:", start)]
    code = src[src.index("; All four earlier preload receipts"):].split("tt_records: incbin", 1)[0]
    code += 'tt_records: incbin "build/tt_records.bin"\n'
    src = """
default rel
%include "build/tt_constants.inc"
%define QFN_Q_BYTES 5242880
%define QFN_S_BYTES 163840
section .text
global tt_preload_all, tt_bind_router, red_select
tr_load:
    inc dword [reads]
    mov [layer],edi
    cmp edi,[bad_layer]
    je fail
    mov eax,1
    ret
red_select:
    mov eax,edi
    lea rdi,[ga10x_state_begin]
    add rdi,rax
ga10x_select:
    mov [active_ga10x_context],rdi
    ret
pm_upload:
    mov ecx,[copies]
    cmp ecx,[bad_copy]
    je fail
    cmp ecx,4*48*TT_FIELDS
    jae fail
    imul rax,rcx,32
    lea r8,[events]
    add r8,rax
    mov eax,[layer]
    mov [r8],rax
    lea rax,[ga10x_state_begin]
    mov r9,[active_ga10x_context]
    sub r9,rax
    mov [r8+8],r9d
    mov [r8+12],edx
    mov [r8+16],rdi
    lea rax,[tr_slab]
    sub rsi,rax
    mov [r8+24],rsi
    inc dword [copies]
    mov eax,1
    ret
fail:
    xor eax,eax
    ret
section .data
global wf_rank_bytes, bad_layer, bad_copy
wf_rank_bytes: dq """ + ",".join(map(str, sizes)) + """
bad_layer: dd -1
bad_copy: dd -1
section .bss
global re_bound, active_ga10x_context, tt_ready, wf_active, reads, copies, events
re_bound: resq 4
tt_bound: resq 4
active_ga10x_context: resq 1
ga10x_state_begin: resb 1
ga10x_state_end: resb 3
global tr_slab, lp_weights
tr_slab: resb 16
lp_weights: resb 1
tt_ready: resb 1
wf_active: resb 1
times (-($-$$) & 7) resb 1
reads: resd 1
copies: resd 1
layer: resd 1
bl_layer: resd 1
fm_desc: resd 1
events: resb 48*4*TT_FIELDS*32
section .note.GNU-stack noalloc noexec nowrite progbits
section .text
""" + code + selector
    has_ple = "tt_ple_address:" in code
    if has_ple:
        src += "global tt_ple_address\n"
    map_sites = []
    if "tt_expert_map_address:" in code:
        src = "%define BJ_MAX_GROUPS 642\n" + src
        src += 'align 4\nre_index: incbin "build/re_preload.bin",0,800\n'
        for name, path, layer_arg, pointer, count in (
            ("map_prefill", driver/"ga10x_batch_experts.inc", "mov [bl_layer],esi", 0x168, 0x188),
            ("map_decode", fw/"target_layer0_forward.inc", "mov r13d,esi", 0x1b8, 0x1d8),
        ):
            text = path.read_text()
            marker = "    call tt_expert_map_address\n"
            assert text.count(marker) == 1
            before, after = text.split(marker)
            setup = before.splitlines()[-1]
            check, fail, store_map, store_count = after.splitlines()[:4]
            assert check.strip() == "test rax,rax" and fail.strip().startswith("jz .")
            assert store_map.strip() == f"mov [rdi+{pointer:#x}],rax"
            assert store_count.strip() == f"mov [rdi+{count:#x}],edx"
            src += (f"global {name}\n{name}:\n    push r13\n    {layer_arg}\n{setup}\n" + marker
                    + "\n".join((check,fail,store_map,store_count,"    mov eax,1",
                                 fail.split()[-1]+":","    pop r13","    ret","")))
            map_sites.append((name,pointer,count))
        starts = struct.unpack("<200I", (fw/"build/re_preload.bin").read_bytes()[:800])
    controls = [("prefill", driver / "ga10x_batch_router.inc", "mov [bl_layer],esi"),
                ("decode", fw / "target_layer0_forward.inc", "mov r13d,esi")]
    for name, path, layer_arg in controls:
        text = path.read_text()
        head, tail = text.split("    call tt_bind_router\n")
        setup = head[head.rindex("%ifdef QFN_RESIDENT_TARGET_TRUNK\n"):].splitlines()[1:]
        branch = tail[:tail.index("%else")].strip().splitlines()
        assert len(branch) == 2 and branch[0] == "test eax,eax"
        failure_label = branch[1].strip().split("jz ")[1]
        src += (f"global {name}\n{name}:\n    push r13\n    {layer_arg}\n"
                + "\n".join(setup) + "\n    call tt_bind_router\n    " + "\n".join(branch)
                + f"\n    mov eax,1\n{failure_label}:\n    pop r13\n    ret\n")
    src += check_ordinary_expert_bindings.controls(fw)
    mixer_code, mixers = check_target_mixer_bindings.controls(fw, mtp_layer, prefill_layer)
    src += mixer_code
    sparse_code, sparse_sites = check_target_sparse_bindings.controls(fw, mtp_layer, prefill_layer)
    src += sparse_code
    dn_sites = []
    if "tt_dn_params_address:" in code:
        dn_code, dn_sites = check_target_deltanet_bindings.controls(fw, mtp_layer)
        src += dn_code
    matrix_sites = []
    if "tt_dn_input_address:" in code:
        matrix_code, matrix_sites = check_target_deltanet_bindings.matrix_controls(fw, mtp_layer)
        src += matrix_code
    with TemporaryDirectory() as tmp:
        lib = assemble(fw, Path(tmp) / "guest", src, nasm)
    for bind in (lib.prefill, lib.decode, *(getattr(lib, name) for name, _, _ in map_sites)):
        bind.argtypes = [ct.c_void_p, ct.c_uint]
    u32 = lambda name: ct.c_uint32.in_dll(lib, name)
    bases = (ct.c_uint64 * 4).in_dll(lib, "re_bound")
    reads, copies = u32("reads"), u32("copies")
    ready = ct.c_uint8.in_dll(lib, "tt_ready")
    active = ct.c_uint8.in_dll(lib, "wf_active")
    context = ct.c_uint64.in_dll(lib, "active_ga10x_context")
    args = (ct.c_uint64 * 64)()
    lib.red_select(2)
    original = context.value
    if prefill_layer == "bl_layer":
        prefill_selected = u32("bl_layer")
        prefill_selected.value = 91
        assert not lib.tt_select_prefill_layer(0) and prefill_selected.value == 91
    if resident_mtp:
        selected = ct.c_uint32.in_dll(lib, "fm_desc")
        selected.value = 0
        assert not lib.tt_select_target_layer(0)
    assert not lib.tt_preload_all() and not reads.value and not lib.decode(args, 0)
    for rank in range(4):
        bases[rank] = (rank + 1) << 36
    active.value = 1
    assert not lib.tt_preload_all() and not reads.value
    active.value = 0
    u32("bad_layer").value = 2
    assert not lib.tt_preload_all() and reads.value == 3 and not ready.value and context.value == original
    u32("bad_layer").value = 0xffffffff
    copies.value = reads.value = 0
    u32("bad_copy").value = 19
    assert not lib.tt_preload_all() and copies.value == 19 and not ready.value and context.value == original
    u32("bad_copy").value = 0xffffffff
    copies.value = reads.value = 0
    assert lib.tt_preload_all() and ready.value and reads.value == 48 and context.value == original
    actual = (ct.c_uint64 * (copies.value * 4)).in_dll(lib, "events")
    expected = []
    payload = 0
    for layer in layout["layers"]:
        for rank in range(4):
            base = bases[rank] + sizes[rank] - layout["bytes_per_rank"]
            for w in layer["weights"].values():
                count = w["bytes_per_rank"]
                payload += count
                packet_offset = w["disk_byte_offset"] - 512 * layer["packet_sector"]
                expected.extend((layer["layer"], (count << 32) | rank, base + w["rank_pool_offset"],
                                 packet_offset + rank * w["rank_source_stride"]))
            lib.red_select(rank)
            ptr = base + layer["weights"]["FM_ROUTER"]["rank_pool_offset"]
            for bind in (lib.prefill, lib.decode):
                ct.memset(args, 0, ct.sizeof(args))
                assert bind(args, layer["layer"])
                assert args[0x160 // 8] == ptr and args[0x168 // 8] == ptr + 528 * 2560
            for name, pointer, count_offset in map_sites:
                ct.memset(args, 0, ct.sizeof(args))
                assert getattr(lib,name)(args, layer["layer"])
                assert args[pointer//8] == base + layer["weights"]["FM_MAPS"]["rank_pool_offset"]
                i = 50*rank + layer["layer"]
                assert ct.c_uint32.from_buffer(args, count_offset).value == starts[i+1]-starts[i]
    if has_ple:
        bundle = layout["ple_projection_bytes_per_rank"]
        lib.tt_ple_address.restype = ct.c_uint64
        blob = ct.addressof(ct.c_char.in_dll(lib, "lp_weights"))
        slab = ct.addressof(ct.c_char.in_dll(lib, "tr_slab"))
        for rank in range(4):
            lib.red_select(rank)
            base = bases[rank] + sizes[rank] - layout["bytes_per_rank"] - bundle
            assert lib.tt_ple_address() == base
            expected.extend((47, (bundle << 32) | rank, base, blob - slab))
            payload += bundle
        lib.red_select(4)
        assert not lib.tt_ple_address()
    assert list(actual) == expected
    ordinary = check_ordinary_expert_bindings.check(lib, fw, layout, bases, sizes)
    mixer_result = check_target_mixer_bindings.check(lib, mixers, layout, bases, sizes)
    sparse_result = check_target_sparse_bindings.check(lib, sparse_sites, layout, bases, sizes)
    dn_result = (check_target_deltanet_bindings.check(lib, dn_sites, layout, bases, sizes)
                 if dn_sites else None)
    matrix_result = (check_target_deltanet_bindings.check_matrices(lib, matrix_sites, layout, bases, sizes)
                     if matrix_sites else None)
    count = copies.value
    active.value = 1
    if prefill_layer == "bl_layer":
        for layer in (*range(48), 0, 2, 1):
            assert lib.tt_select_prefill_layer(layer) and prefill_selected.value == layer
        for invalid in (48, 0xffffffff):
            assert not lib.tt_select_prefill_layer(invalid) and prefill_selected.value == 1
    if resident_mtp:
        for layer in range(48):
            selected.value = layer
            assert lib.tt_select_target_layer(layer)
            assert not lib.tt_select_target_layer((layer + 1) % 48)
        for invalid in (48, 0xffffffff):
            selected.value = invalid
            assert not lib.tt_select_target_layer(invalid)
    assert lib.tt_preload_all() and copies.value == count and reads.value == 48
    for name, _, _ in map_sites:
        assert not getattr(lib,name)(args,48)
    assert not lib.prefill(args, 48)
    context.value = 0
    for name, _, _ in map_sites:
        assert not getattr(lib,name)(args,0)
    assert not lib.decode(args, 0)
    # Each extended dense parameter shard holds two read-only initial prefill controls.
    initial_controls = sum(4 * 8 for row in layout["layers"]
                           if row["weights"].get("DN_PARAMS", {}).get("bytes_per_rank") == 184680)
    return dict(packet_reads=reads.value, field_uploads=count, immutable_payload_bytes=payload-initial_controls,
                prefill_control_bytes=initial_controls,
                expert_map_bindings=48*4*len(map_sites), ordinary_decode_experts=ordinary, router_bindings_per_path=48*4, router_paths=["prefill", "decode"], second_preload_reads=0, second_preload_uploads=0,
                packet_and_upload_errors_rejected=True, mixer_control=mixer_result, sparse_control=sparse_result,
                deltanet_parameter_control=dn_result, deltanet_matrix_control=matrix_result, physical_gpu_execution=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("nasm", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    print(json.dumps(check(args.image.resolve(), args.nasm.resolve()), indent=2))
