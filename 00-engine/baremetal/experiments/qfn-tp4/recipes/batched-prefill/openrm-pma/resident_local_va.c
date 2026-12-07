#include "resident_local_va.h"
#include "rmapi/rmapi.h"
#include "class/cl50a0.h"

NV_STATUS resident_local_va_close(ResidentLocalVa *state)
{
    if (state == NULL)
        return NV_ERR_INVALID_ARGUMENT;
    if (state->reservation == 0)
        return NV_OK;

    if (state->mapped) {
        NVOS47_PARAMETERS params = {
            .hClient = state->client, .hDevice = state->device,
            .hDma = state->reservation, .hMemory = state->memory,
            .dmaOffset = state->address, .size = state->bytes
        };
        NV_STATUS status = state->api->Unmap(state->api, &params);
        if (status != NV_OK)
            return status;
        state->mapped = NV_FALSE;
        state->address = 0;
    }
    NV_STATUS status = state->api->Free(state->api, state->client, state->reservation);
    if (status == NV_OK)
        *state = (ResidentLocalVa){0};
    return status;
}

NV_STATUS resident_local_va_open(ResidentLocalVa *state, RM_API *api,
                                 NvHandle client, NvHandle device, NvHandle vaspace,
                                 NvHandle memory, NvU64 bytes)
{
    if (!state || !api || !api->Alloc || !api->Free || !api->Map || !api->Unmap ||
        !client || !device || !vaspace || !memory || !bytes)
        return NV_ERR_INVALID_ARGUMENT;
    if (state->reservation)
        return NV_ERR_INVALID_STATE;

    NV_MEMORY_ALLOCATION_PARAMS reserve = {
        .owner = client, .type = NVOS32_TYPE_IMAGE, .size = bytes,
        .flags = NVOS32_ALLOC_FLAGS_VIRTUAL, .hVASpace = vaspace
    };
    NvHandle reservation = 0;
    NV_STATUS status = api->Alloc(api, client, device, &reservation,
                                  NV50_MEMORY_VIRTUAL, &reserve, sizeof(reserve));
    if (status != NV_OK)
        return status;
    *state = (ResidentLocalVa){
        .api = api, .client = client, .device = device, .memory = memory,
        .reservation = reservation, .bytes = bytes
    };

    /* A zero relative offset binds the allocation at the start of the
     * driver-chosen virtual reservation. Only publish the VA returned by Map. */
    NVOS46_PARAMETERS map = {
        .hClient = client, .hDevice = device, .hDma = reservation,
        .hMemory = memory, .length = bytes
    };
    status = api->Map(api, &map);
    if (status != NV_OK) {
        resident_local_va_close(state);
        return status;
    }
    state->address = map.dmaOffset;
    state->mapped = NV_TRUE;
    return NV_OK;
}
