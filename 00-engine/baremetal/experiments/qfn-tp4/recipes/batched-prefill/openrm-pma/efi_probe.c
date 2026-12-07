/* Single-vCPU OVMF probe. The PMA frame numbers below are synthetic. */
#include <efi.h>
#include <efilib.h>

static EFI_BOOT_SERVICES *boot;
static UINTN live_allocations;
extern int check_pma(void);
extern int check_nested_spinlocks(int interrupts_enabled);

void probe_message(const char *s)
{
    while (*s) {
        __asm__ volatile("outb %b0,$0xe9" :: "a"(*s++));
    }
    __asm__ volatile("outb %b0,$0xe9" :: "a"('\n'));
}

__attribute__((noreturn)) void probe_stop(const char *reason)
{
    probe_message(reason);
    __asm__ volatile("outl %0,$0xf4" :: "a"(2));
    for (;;)
        __asm__ volatile("hlt");
}

void *probe_alloc(UINTN bytes)
{
    void *data = NULL;
    if (EFI_ERROR(uefi_call_wrapper(boot->AllocatePool, 3, EfiLoaderData, bytes, &data)))
        return NULL;
    ++live_allocations;
    return data;
}

void probe_free(void *data)
{
    if (data != NULL) {
        if (!live_allocations || EFI_ERROR(uefi_call_wrapper(boot->FreePool, 1, data)))
            probe_stop("UEFI metadata free failed");
        --live_allocations;
    }
}

EFI_STATUS efi_main(EFI_HANDLE image, EFI_SYSTEM_TABLE *system)
{
    (void)image;
    boot = system->BootServices;
    probe_message("UEFI OpenRM PMA start");
    if (!check_nested_spinlocks(1))
        probe_stop("Firmware IRQ lock restoration failed");
    probe_message("Nested spinlocks restored enabled IRQs");
    if (!check_pma() || live_allocations)
        probe_stop("UEFI OpenRM PMA failed");
    probe_message("UEFI OpenRM PMA PASS");
    __asm__ volatile("outl %0,$0xf4" :: "a"(1));
    return EFI_SUCCESS;
}
