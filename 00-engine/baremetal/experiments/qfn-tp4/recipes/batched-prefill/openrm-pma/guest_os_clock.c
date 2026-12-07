/* Monotonic nanoseconds for the stock NVPort runtime on the guest vCPU. */
#include <stdint.h>
#include "os-interface.h"

#define PM_HZ 3579545ULL
#define NS_PER_SECOND 1000000000ULL

static NvU64 (*read_ticks)(void);
static NvU64 epoch;
static NvU64 frequency;
extern __attribute__((noreturn)) void probe_stop(const char *reason);

int guest_clock_init(NvU64 cycles, NvU32 pm_ticks, NvU64 (*counter)(void))
{
    if (read_ticks || !counter || !pm_ticks || cycles > UINT64_MAX / PM_HZ)
        return 0;
    NvU64 hz = cycles * PM_HZ / pm_ticks;
    if (!hz || hz > UINT64_MAX / NS_PER_SECOND)
        return 0;
    frequency = hz;
    epoch = counter();
    read_ticks = counter;
    return 1;
}

NvU64 NV_API_CALL os_get_monotonic_time_ns_hr(void)
{
    if (!read_ticks)
        probe_stop("NVPort requested time before clock initialization");
    NvU64 elapsed = read_ticks() - epoch;
    /* Splitting whole seconds out avoids overflowing on a long decode. */
    return (elapsed / frequency) * NS_PER_SECOND +
           (elapsed % frequency) * NS_PER_SECOND / frequency;
}

/* Compare the public clock with a second independent ACPI timer interval.
 * The two calls include a little overhead around the 50 ms measurement. */
NvU64 guest_clock_check(NvU64 start, NvU32 pm_ticks)
{
    NvU64 end = os_get_monotonic_time_ns_hr();
    if (end <= start || !pm_ticks)
        return 0;
    NvU64 observed = end - start;
    NvU64 expected = (NvU64)pm_ticks * NS_PER_SECOND / PM_HZ;
    NvU64 error = observed > expected ? observed - expected : expected - observed;
    return error <= expected / 10 ? observed : 0;
}
