#pragma once
namespace prefill_trace {
struct FinalMixerBuffers {
    const void *down_weights, *down_scales, *up_weights, *up_scales, *norm;
    const void *residual, *partial, *hidden, *inverse, *hu, *hss, *injection;
    const void *x, *xh;
};
}
