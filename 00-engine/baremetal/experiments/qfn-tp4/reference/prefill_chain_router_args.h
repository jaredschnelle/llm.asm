#pragma once
namespace prefill_trace {
struct ChainRouterArgs {
    const void *q,*scale,*input,*partials,*counter,*logits,*ids,*weights,*shared,*stats,*map,*groups;
    const void *cold_ptr,*cold_touch;
    int resident;
    const void *jobs,*job_weights,*count,*cold_count;
};
}
