"""Build the single-vCPU x86-64 UEFI PMA probe from an existing OpenRM and GNU-EFI tree."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from guest_pe import pe_include, relative_pointers

HERE = Path(__file__).resolve().parent
PMA = Path("src/kernel/gpu/mem_mgr/phys_mem_allocator")
MODULES = ("phys_mem_allocator", "phys_mem_allocator_util", "regmap", "numa")
# The probe never runs a Linux NUMA or hardware scrub service. Trap if the
# allocator requests one, and treat an upstream assertion as a failed test.
UNSUPPORTED = ("osAllocAcquirePage osAllocPagesNode osAllocReleasePage osCountTailPages "
               "osGetNumaMemoryUsage osGetPageRefcount osGetPageShift osGetPageSize "
               "osOfflinePageAtAddress osSchedule scrubCheck scrubCheckAndWaitForSize "
               "scrubSubmitPages scrubWaitPages nvAssertFailedNoLog nvAssertOkFailedNoLog "
               "nvCheckOkFailedNoLog").split()


def build_module(root, efi, sizes, out):
    out.mkdir(parents=True, exist_ok=True)
    if len(sizes) != 4 or any(type(n) is not int or not (12 << 30) < n < (24 << 30) for n in sizes):
        raise ValueError("This fragmentation probe expects four model pools between 12 and 24 GiB")
    constants = ", ".join(f"{n}ULL" for n in sizes)
    (out/"rank_pool_sizes.h").write_text("static const NvU64 rankPoolBytes[4] = {" + constants + "};\n")
    nv = root/"src/nvidia"
    def run(*args):
        subprocess.run(args, cwd=nv, check=True)
    # Use the pinned driver's own configuration and include paths. The kernel
    # module's high-half addressing is replaced by GNU-EFI's PIC ABI.
    dry = subprocess.check_output(["make", "-Bns", "CC=cc", f"OUTPUTDIR={out}",
                                  str(out/"phys_mem_allocator.o")], cwd=nv, text=True)
    line, = [line for line in dry.splitlines() if " && cc " in line and " -c " in line]
    args = iter(shlex.split(line.split(" && cc ", 1)[1].split(" && ", 1)[0]))
    config = []
    for arg in args:
        if arg in ("-include", "-I", "-D"):
            config.extend((arg, next(args)))
        elif arg.startswith(("-I", "-D")):
            config.append(arg)
    common = ["-O2", "-ffreestanding", "-fpic", "-fno-stack-protector", "-fshort-wchar",
              "-mno-red-zone", "-mgeneral-regs-only",
              "-fno-strict-aliasing", "-Werror=implicit-function-declaration"]
    if efi is None:
        common += ["-ffunction-sections", "-fdata-sections"]
    objects = []
    def compile_file(source, extra):
        dest = out/(source.stem+".o")
        run("cc", *common, *extra, "-c", source, "-o", dest)
        objects.append(dest)
    def keep_exports(source, entries):
        # A vendor translation unit can also define facilities that the guest
        # does not use yet. Link only the named entry points and dependencies.
        compile_file(source, config)
        compiled = objects.pop()
        retained = out/(source.stem + "_selected.o")
        roots = [arg for entry in entries for arg in ("-u", entry)]
        run("ld", "-r", "--gc-sections", *roots, compiled, "-o", retained)
        objects.append(retained)
    for name in MODULES:
        compile_file(PMA/(name+".c"), config)
    compile_file(HERE/"resident_pool.c", config)
    probe_options = ["-DQFN_GUEST_VENDOR_MEMORY"] if efi is None else []
    compile_file(HERE/"pma_probe.c", [*config, "-I", out, *probe_options])
    compile_file(HERE/"guest_os_spinlock.c", config)
    if efi is None:
        compile_file(Path("src/libraries/nvport/sync/sync_unix_kernel_os.c"), config)
        compile_file(Path("src/kernel/diagnostics/nvlog.c"), config)
        keep_exports(Path("arch/nvalloc/unix/src/os.c"), ["osDeleteRecordForCrashLog"])
        compile_file(HERE/"guest_os_locks.c", config)
        compile_file(HERE/"guest_logger.c", config)
        keep_exports(Path("src/kernel/diagnostics/nvlog_printf.c"), ["nvDbgInit", "nvDbgDestroy"])
        compile_file(Path("src/libraries/tls/tls.c"), config)
        compile_file(Path("src/libraries/containers/map.c"), config)
        compile_file(HERE/"guest_metadata.c", [])
        memory = Path("src/libraries/nvport/memory")
        compile_file(memory/"memory_tracking.c", config)
        compile_file(memory/"memory_unix_kernel_os.c", config)
        compile_file(HERE/"guest_os_memory.c", config)
        compile_file(HERE/"resident_local_va.c", config)
        keep_exports(Path("arch/nvalloc/unix/src/osapi.c"), ["rm_is_supported_pci_device",
                     "rm_init_event_locks", "rm_destroy_event_locks"])
        compile_file(HERE/"guest_rm_pci.c", config)
        compile_file(HERE/"guest_chassis.c", config)
        compile_file(HERE/"guest_ovmf.c", [])
        compile_file(HERE/"guest_acpi.c", config)
        compile_file(HERE/"guest_os_clock.c", config)
        nvport = Path("src/libraries/nvport")
        for source in ("core/core.c", "cpu/cpu_common.c", "crypto/crypto_random_xorshift.c",
                       "time/time_unix_kernel_os.c"):
            compile_file(nvport/source, config)
        compile_file(Path("generated/g_object_nvoc.c"), config)
        compile_file(Path("src/libraries/nvoc/src/runtime.c"), config)
        compile_file(HERE/"guest_object.c", config)
        for source in ("generated/g_hal_mgr_nvoc.c", "src/kernel/core/hal_mgr.c",
                       "generated/g_platform_nvoc.c", "src/kernel/platform/platform.c",
                       "src/kernel/platform/nbsi/nbsi_init.c",
                       "generated/g_hypervisor_nvoc.c",
                       "src/kernel/virtualization/hypervisor/hypervisor.c",
                       "src/kernel/virtualization/hypervisor/hyperv/hyperv.c",
                       "src/kernel/virtualization/hypervisor/kvm/kvm.c",
                       "src/kernel/virtualization/hypervisor/vmware/vmware.c",
                       "src/kernel/virtualization/hypervisor/xen/xen.c",
                       "arch/nvalloc/unix/src/asm/x86/nv_cpuid.c"):
            compile_file(Path(source), config)
        compile_file(HERE/"guest_system_children.c", config)
    else:
        inc = efi/"include/efi"
        compile_file(HERE/"efi_probe.c", ["-DGNU_EFI_USE_MS_ABI","-I",inc,"-I",inc/"x86_64"])
    stubs = out/"probe_traps.c"
    stubs.write_text("extern __attribute__((noreturn)) void probe_stop(const char *);\n" +
                     "".join(f'void {name}(void) {{ probe_stop("{name}"); }}\n'
                             for name in UNSUPPORTED) +
                     'void nvDbg_Printf(const char *file, int line, const char *function, '
                     'int level, const char *fmt, ...) { (void)fmt; }\n')
    compile_file(stubs, [])
    if efi is None:
        # All references must resolve within the two sections. The NASM stage
        # below checks the same distance in the final inference PE.
        image = out/"guest.elf"
        entries = ("guest_metadata_init", "guest_metadata_control", "guest_port_object_control",
                   "guest_clock_init", "os_get_monotonic_time_ns_hr", "guest_clock_check",
                   "portInitialize", "portShutdown",
                   "resident_local_va_open", "resident_local_va_allocate", "resident_local_va_close",
                   "guest_rm_bind_pci", "guest_rm_pci_device", "guest_rm_pci_identity",
                   "guest_rm_init_event_locks", "guest_rm_release_event_locks",
                   "os_pci_init_handle",
                   "os_pci_read_byte", "os_pci_read_word", "os_pci_read_dword",
                   "guest_rm_set_chassis", "nv_is_chassis_notebook", "guest_rm_ovmf_attribute",
                   "guest_rm_begin_acpi", "guest_rm_inspect_sdt", "guest_rm_battery_checked_blocks",
                   "nv_acpi_is_battery_present")
        roots = [arg for entry in entries for arg in ("-u", entry)]
        run("ld", "--gc-sections", *roots, "-nostdlib", "-pie", "--no-dynamic-linker", "--no-undefined", "-z", "text",
            "-T", HERE/"guest_layout.ld", *objects, "-o", image)
        relocs = subprocess.check_output(["readelf","-Wr",image],text=True,env={**os.environ,"LC_ALL":"C"})
        offsets = {}
        symbols = subprocess.check_output(["nm","-n",image],text=True)
        for line in symbols.splitlines():
            word = line.split()
            if len(word)==3:
                offsets[word[2]]=int(word[0],16)
        for name in ("text","data"):
            run("objcopy","-O","binary","-j",".guest_"+name,image,out/("pma-"+name+".bin"))
        data_start = offsets["pma_data_start"]
        text_bytes = (out/"pma-text.bin").stat().st_size
        data_bytes = (out/"pma-data.bin").stat().st_size
        pairs = relative_pointers(relocs,text_bytes,data_start,data_bytes)
        (out/"pma-pe.inc").write_text(pe_include(pairs,data_start,data_bytes))
        (out/"pma-symbols.inc").write_text("".join(f"{e} equ pma_text + {offsets[e]}\n" for e in entries)
                                            +f"PMA_DATA_OFFSET equ {offsets['pma_data_start']}\n")
        return
    lib = efi/"lib"
    image = out/"pma.so"
    run("ld","-nostdlib","-shared","-Bsymbolic","--no-undefined",
        "-T",lib/"elf_x86_64_efi.lds",lib/"crt0-efi-x86_64.o",*objects,
        "-L",lib,"-lgnuefi","-o",image)
    sections = [v for section in (".text",".sdata",".data",".dynamic",".dynsym",
                                  ".rel",".rela",".reloc") for v in ("-j",section)]
    run("objcopy",*sections,"--target=efi-app-x86_64",image,out/"BOOTX64.EFI")


def build(root, efi, config_path, out):
    cfg = json.loads(config_path.read_bytes())
    sizes = cfg["resident_weight_pool_bytes"] if "resident_weight_pool_bytes" in cfg else cfg["expert_and_draft_head_pool_bytes"]
    build_module(root, efi, sizes, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("openrm", "gnu_efi_usr", "verification_json", "output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    build(args.openrm.resolve(),args.gnu_efi_usr.resolve(),args.verification_json.resolve(),args.output.resolve())
