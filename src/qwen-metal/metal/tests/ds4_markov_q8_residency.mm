// metal/tests/ds4_markov_q8_residency.mm - the residency-set hook for ds4_markov_q8_parity.cpp.
//
// mtl_rt's STRATA_DS4_RUNTIME build asks the engine for a residency set (ds4_gpu_residency_set, defined in
// metal/src/gpu/runtime.cpp for the engine); raw gpuAddress dereferences in a job struct are only valid for
// allocations resident on the queue, so the standalone test provides its own set on the default device.
// zc_map adds each mapped buffer to it and commits.
#import <Metal/Metal.h>

extern "C" void* ds4_gpu_residency_set() {
    static id<MTLResidencySet> rs = nil;
    if (rs == nil) {
        MTLResidencySetDescriptor* d = [[MTLResidencySetDescriptor alloc] init];
        d.label = @"ds4-markov-q8-parity";
        NSError* err = nil;
        rs = [MTLCreateSystemDefaultDevice() newResidencySetWithDescriptor:d error:&err];
        if (rs == nil) {
            NSLog(@"ds4_markov_q8_parity: residency set failed: %@", err);
            return nullptr;
        }
    }
    return (__bridge void*) rs;
}
