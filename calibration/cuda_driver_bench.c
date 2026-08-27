/*
 * Minimal CUDA Driver API calibration benchmark.
 *
 * No CUDA toolkit is required: the PTX is JIT-compiled by libcuda and the
 * small subset of Driver API declarations is reproduced from the public ABI.
 * This benchmark is deliberately single-GPU.  It measures device-memory copy
 * bandwidth and persistent-kernel launch cost; it is never presented as an
 * NVLink/NVSwitch multi-GPU measurement.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUevent_st *CUevent;
typedef uint64_t CUdeviceptr;

extern CUresult cuInit(unsigned int Flags);
extern CUresult cuDeviceGetCount(int *count);
extern CUresult cuDeviceGet(CUdevice *device, int ordinal);
extern CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
extern CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev);
extern CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
extern CUresult cuCtxDestroy_v2(CUcontext ctx);
extern CUresult cuModuleLoadData(CUmodule *module, const void *image);
extern CUresult cuModuleUnload(CUmodule hmod);
extern CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                    const char *name);
extern CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
extern CUresult cuMemFree_v2(CUdeviceptr dptr);
extern CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc,
                              size_t N);
extern CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags);
extern CUresult cuEventRecord(CUevent hEvent, void *hStream);
extern CUresult cuEventSynchronize(CUevent hEvent);
extern CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart,
                                   CUevent hEnd);
extern CUresult cuEventDestroy_v2(CUevent hEvent);
extern CUresult cuLaunchKernel(CUfunction f,
                               unsigned int gridDimX,
                               unsigned int gridDimY,
                               unsigned int gridDimZ,
                               unsigned int blockDimX,
                               unsigned int blockDimY,
                               unsigned int blockDimZ,
                               unsigned int sharedMemBytes,
                               void *hStream,
                               void **kernelParams,
                               void **extra);
extern CUresult cuGetErrorName(CUresult error, const char **pStr);

#define CUDA_SUCCESS 0

static void check(CUresult result, const char *what) {
    if (result != CUDA_SUCCESS) {
        const char *name = "unknown";
        cuGetErrorName(result, &name);
        fprintf(stderr, "%s failed: %s (%d)\n", what, name, result);
        exit(2);
    }
}

static const char *ptx_source =
    ".version 7.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry empty_kernel()\n"
    "{\n"
    "  ret;\n"
    "}\n"
    "\n"
    ".visible .entry copy_kernel(\n"
    "  .param .u64 p_dst,\n"
    "  .param .u64 p_src,\n"
    "  .param .u64 p_nbytes)\n"
    "{\n"
    "  .reg .pred %p<2>;\n"
    "  .reg .b32 %r<9>;\n"
    "  .reg .b64 %rd<9>;\n"
    "  ld.param.u64 %rd1, [p_dst];\n"
    "  ld.param.u64 %rd2, [p_src];\n"
    "  ld.param.u64 %rd3, [p_nbytes];\n"
    "  mov.u32 %r1, %ctaid.x;\n"
    "  mov.u32 %r2, %ntid.x;\n"
    "  mov.u32 %r3, %tid.x;\n"
    "  mad.lo.s32 %r4, %r1, %r2, %r3;\n"
    "  mul.wide.u32 %rd4, %r4, 16;\n"
    "  setp.ge.u64 %p1, %rd4, %rd3;\n"
    "  @%p1 bra DONE;\n"
    "  add.s64 %rd5, %rd2, %rd4;\n"
    "  ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd5];\n"
    "  add.s64 %rd6, %rd1, %rd4;\n"
    "  st.global.v4.u32 [%rd6], {%r5, %r6, %r7, %r8};\n"
    "DONE:\n"
    "  ret;\n"
    "}\n";

int main(int argc, char **argv) {
    int ordinal = argc > 1 ? atoi(argv[1]) : 0;
    int count = 0;
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction copy_function, empty_function;
    CUdeviceptr src, dst;
    CUevent start, stop;
    char name[128] = {0};
    size_t total_memory = 0;
    const size_t bytes = (size_t)256 * 1024 * 1024;
    const int iterations = 50;
    const int launch_iterations = 10000;
    const unsigned int threads = 256;
    const unsigned int blocks = (unsigned int)((bytes / 16 + threads - 1) /
                                                threads);
    uint64_t parameter_bytes = (uint64_t)bytes;
    void *parameters[] = {&dst, &src, &parameter_bytes};
    float elapsed_ms = 0.0f;
    float launch_ms = 0.0f;
    int index;

    check(cuInit(0), "cuInit");
    check(cuDeviceGetCount(&count), "cuDeviceGetCount");
    if (ordinal < 0 || ordinal >= count) {
        fprintf(stderr, "GPU ordinal %d is invalid; visible count is %d\n",
                ordinal, count);
        return 2;
    }
    check(cuDeviceGet(&device, ordinal), "cuDeviceGet");
    check(cuDeviceGetName(name, (int)sizeof(name), device), "cuDeviceGetName");
    check(cuDeviceTotalMem_v2(&total_memory, device), "cuDeviceTotalMem");
    check(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate");
    check(cuModuleLoadData(&module, ptx_source), "cuModuleLoadData");
    check(cuModuleGetFunction(&copy_function, module, "copy_kernel"),
          "cuModuleGetFunction(copy)");
    check(cuModuleGetFunction(&empty_function, module, "empty_kernel"),
          "cuModuleGetFunction(empty)");
    check(cuMemAlloc_v2(&src, bytes), "cuMemAlloc(src)");
    check(cuMemAlloc_v2(&dst, bytes), "cuMemAlloc(dst)");
    check(cuMemsetD8_v2(src, 0x5a, bytes), "cuMemsetD8");
    check(cuEventCreate(&start, 0), "cuEventCreate(start)");
    check(cuEventCreate(&stop, 0), "cuEventCreate(stop)");

    for (index = 0; index < 5; ++index) {
        check(cuLaunchKernel(copy_function, blocks, 1, 1, threads, 1, 1,
                             0, NULL, parameters, NULL), "copy warmup");
    }
    check(cuEventRecord(start, NULL), "cuEventRecord(start copy)");
    for (index = 0; index < iterations; ++index) {
        check(cuLaunchKernel(copy_function, blocks, 1, 1, threads, 1, 1,
                             0, NULL, parameters, NULL), "copy launch");
    }
    check(cuEventRecord(stop, NULL), "cuEventRecord(stop copy)");
    check(cuEventSynchronize(stop), "cuEventSynchronize(copy)");
    check(cuEventElapsedTime(&elapsed_ms, start, stop),
          "cuEventElapsedTime(copy)");

    check(cuEventRecord(start, NULL), "cuEventRecord(start launch)");
    for (index = 0; index < launch_iterations; ++index) {
        check(cuLaunchKernel(empty_function, 1, 1, 1, 1, 1, 1,
                             0, NULL, NULL, NULL), "empty launch");
    }
    check(cuEventRecord(stop, NULL), "cuEventRecord(stop launch)");
    check(cuEventSynchronize(stop), "cuEventSynchronize(launch)");
    check(cuEventElapsedTime(&launch_ms, start, stop),
          "cuEventElapsedTime(launch)");

    printf("{\n");
    printf("  \"marker\": \"SINGLE_GPU_CALIBRATION_ONLY\",\n");
    printf("  \"gpu_index\": %d,\n", ordinal);
    printf("  \"gpu_name\": \"%s\",\n", name);
    printf("  \"total_memory_bytes\": %llu,\n",
           (unsigned long long)total_memory);
    printf("  \"buffer_bytes\": %llu,\n", (unsigned long long)bytes);
    printf("  \"iterations\": %d,\n", iterations);
    printf("  \"elapsed_ms\": %.6f,\n", elapsed_ms);
    printf("  \"copy_bandwidth_GBps_read_plus_write\": %.3f,\n",
           (2.0 * (double)bytes * iterations) / (elapsed_ms / 1000.0) / 1.0e9);
    printf("  \"empty_kernel_launch_us\": %.6f,\n",
           launch_ms * 1000.0 / launch_iterations);
    printf("  \"scope\": \"one physical GPU; not NVLink or multi-GPU\"\n");
    printf("}\n");

    check(cuEventDestroy_v2(start), "cuEventDestroy(start)");
    check(cuEventDestroy_v2(stop), "cuEventDestroy(stop)");
    check(cuMemFree_v2(src), "cuMemFree(src)");
    check(cuMemFree_v2(dst), "cuMemFree(dst)");
    check(cuModuleUnload(module), "cuModuleUnload");
    check(cuCtxDestroy_v2(context), "cuCtxDestroy");
    return 0;
}
