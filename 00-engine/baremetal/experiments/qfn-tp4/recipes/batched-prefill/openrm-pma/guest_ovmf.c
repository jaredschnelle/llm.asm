/* Read-only adapter for the dynamic PCD service on the DHD OVMF build. */
#include <stddef.h>
#include <stdint.h>
#include "ovmf_pcd_identity.h"

#define EFIAPI __attribute__((ms_abi))
#define EFI_ERROR_CODE(n) ((UINT64_C(1) << 63) | (n))
#define EFI_UNSUPPORTED EFI_ERROR_CODE(3)
#define EFI_NOT_FOUND EFI_ERROR_CODE(14)
#define EFI_SECURITY_VIOLATION EFI_ERROR_CODE(26)

typedef uint64_t EfiStatus;
typedef struct {
    uint32_t a;
    uint16_t b, c;
    uint8_t tail[8];
} Guid;

typedef EfiStatus (EFIAPI *LocateHandles)(unsigned, const Guid *, void *, size_t *, void ***);
typedef EfiStatus (EFIAPI *HandleProtocol)(void *, const Guid *, void **);
typedef EfiStatus (EFIAPI *LocateProtocol)(const Guid *, void *, void **);
typedef EfiStatus (EFIAPI *FreePool)(void *);

typedef struct Volume Volume;
struct Volume {
    void (*preceding[3])(void);
    EfiStatus (EFIAPI *read_section)(Volume *, const Guid *, uint8_t, size_t,
                                     void **, size_t *, uint32_t *);
};
typedef struct {
    uint32_t type;
    size_t size;
    char *name;
} TokenInfo;
typedef struct {
    EfiStatus (EFIAPI *get_info)(size_t, TokenInfo *);
} PcdInfo;
typedef struct {
    void (*preceding[4])(void);
    uint64_t (EFIAPI *get64)(size_t);
} Pcd;

static const Guid fv_guid = {0x220e73b6,0x6bdb,0x4413,{0x84,0x05,0xb9,0x74,0xb1,0x08,0x61,0x9a}};
static const Guid pcd_guid = {0x11b34006,0xd85b,0x4d0a,{0xa2,0x90,0xd5,0xa5,0x71,0x31,0x0e,0xf7}};
static const Guid info_guid = {0x5be40f57,0xfa68,0x4610,{0xbb,0xbf,0xe9,0xc5,0xfc,0xda,0xd3,0x65}};

static const struct {
    Guid guid;
    const uint8_t *raw;
    size_t size;
} database[] = {
    {{0x9b3ada4f,0xae56,0x4c24,{0x8d,0xea,0xf0,0x3b,0x75,0x58,0xae,0x50}}, pei_pcd, sizeof(pei_pcd)},
    {{0x80cf7257,0x87ab,0x47f9,{0xa3,0xfe,0xd5,0x0b,0x76,0xd8,0x95,0x41}}, dxe_pcd, sizeof(dxe_pcd)}
};

typedef struct {
    LocateHandles handles_for;
    HandleProtocol open;
    FreePool release;
    LocateProtocol locate;
} FirmwareApi;

static int same_bytes(const void *left, const void *right, size_t length)
{
    const uint8_t *a = left, *b = right;
    for (size_t i = 0; i < length; ++i)
        if (a[i] != b[i]) return 0;
    return 1;
}

/* PcdPeim saves its original file in the second database HOB when it exists.
 * PcdDxe also uses the second HOB for this purpose. The first holds live data. */
static EfiStatus inspect_pei_hob(const void *list)
{
    typedef struct { uint16_t type, length; uint32_t reserved; } Hob;
    static const Guid database_hob = {0xea296d92,0x0b69,0x423c,{0x8c,0x28,0x33,0xb4,0xe0,0xa9,0x12,0x68}};
    uintptr_t cursor = (uintptr_t)list;
    if (!cursor) return EFI_NOT_FOUND;
    if (cursor & 7) return EFI_UNSUPPORTED;
    const Hob *first = list;
    if (first->type != 1 || first->length < 56) return EFI_UNSUPPORTED;
    /* DXE relocates the list with a byte copy. The physical addresses in its
     * PHIT still describe the PEI heap. Use its span only as an upper bound,
     * and stop at the PI end-of-list HOB in the relocated copy. */
    const uint64_t *phit = list;
    uintptr_t bottom = phit[3], free_bottom = phit[5];
    if (free_bottom <= bottom || free_bottom > phit[2] ||
        free_bottom - bottom > UINTPTR_MAX - cursor) return EFI_UNSUPPORTED;
    uintptr_t end = cursor + (free_bottom - bottom);
    unsigned occurrence = 0;
    while (cursor < end) {
        if (end - cursor < sizeof(Hob)) return EFI_UNSUPPORTED;
        const Hob *hob = (const Hob *)cursor;
        size_t length = hob->length;
        if (length < sizeof(Hob) || (length & 7) || length > end - cursor)
            return EFI_UNSUPPORTED;
        if (hob->type == 0xffff) return EFI_NOT_FOUND;
        if (hob->type == 4 && length >= 24 &&
            same_bytes((const void *)(cursor + 8), &database_hob, sizeof(Guid))) {
            if (++occurrence == 2) {
                if (length - 24 != sizeof(pei_pcd) ||
                    !same_bytes((const void *)(cursor + 24), pei_pcd, sizeof(pei_pcd)))
                    return EFI_SECURITY_VIOLATION;
                return 0;
            }
        }
        cursor += length;
    }
    return EFI_NOT_FOUND;
}

static EfiStatus inspect_volume(Volume *volume, FreePool release, uint32_t *matched)
{
    for (unsigned i = 0; i < sizeof(database) / sizeof(database[0]); ++i) {
        void *raw = NULL;
        size_t length = 0;
        uint32_t authentication = 0;
        EfiStatus status = volume->read_section(volume, &database[i].guid, 0x19, 0,
                                                &raw, &length, &authentication);
        if (status == EFI_NOT_FOUND) continue;
        if (status != 0) return status;
        if (!raw) return EFI_UNSUPPORTED;
        int valid = !(authentication & 8) && length == database[i].size &&
                    same_bytes(raw, database[i].raw, length);
        release(raw);
        if (!valid) return EFI_SECURITY_VIOLATION;
        *matched |= 1U << i;
    }
    return 0;
}

/* On failure leave the caller's attribute untouched. matched reports which
 * factory databases were verified, independently of the active PCD value. */
EfiStatus guest_rm_ovmf_attribute(const FirmwareApi *api, const void *hob_list,
                                  uint64_t *attribute, uint32_t *matched)
{
    void **handles = NULL;
    size_t count = 0;
    *matched = 0;
    EfiStatus status = api->handles_for(2, &fv_guid, NULL, &count, &handles);
    if (status) return status;
    for (size_t i = 0; i < count; ++i) {
        Volume *volume = NULL;
        status = api->open(handles[i], &fv_guid, (void **)&volume);
        if (status) break;
        status = inspect_volume(volume, api->release, matched);
        if (status) break;
    }
    if (handles) api->release(handles);
    if (status) return status;
    if (!(*matched & 1)) {
        status = inspect_pei_hob(hob_list);
        if (status) return status;
        *matched |= 1;
    }
    if (*matched != 3) return EFI_NOT_FOUND;

    PcdInfo *info = NULL;
    Pcd *pcd = NULL;
    status = api->locate(&info_guid, NULL, (void **)&info);
    if (status) return status;
    status = api->locate(&pcd_guid, NULL, (void **)&pcd);
    if (status) return status;
    TokenInfo token = {0};
    status = info->get_info(ovmf_guest_attribute_token, &token);
    if (status) return status;
    if (token.name) api->release(token.name);
    if (token.type != 3 || token.size != sizeof(uint64_t)) return EFI_UNSUPPORTED;
    *attribute = pcd->get64(ovmf_guest_attribute_token);
    return 0;
}
