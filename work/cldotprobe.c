/* probe: does cl_khr_integer_dot_product compile? which signature? */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <CL/cl.h>
#define CLFN(ret, name, args) ret (*clf_##name) args
CLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id*, cl_uint*));
CLFN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*));
CLFN(cl_context, clCreateContext, (const cl_context_properties*, cl_uint, const cl_device_id*, void (*)(const char*, const void*, size_t, void*), void*, cl_int*));
CLFN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_command_queue_properties, cl_int*));
CLFN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char* const*, const size_t*, cl_int*));
CLFN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id*, const char*, void (*)(cl_program, void*), void*));
CLFN(cl_kernel, clCreateKernel, (cl_program, const char*, cl_int*));
CLFN(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void*, cl_int*));
CLFN(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void*));
CLFN(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*));
CLFN(cl_int, clFinish, (cl_command_queue));
CLFN(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*));
CLFN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*));
#define LOAD(s) do { *(void**)&clf_##s = dlsym(clh, #s); if (!*(void**)&clf_##s) { printf("missing " #s "\n"); return 1; } } while (0)
#define clGetPlatformIDs clf_clGetPlatformIDs
#define clGetDeviceIDs clf_clGetDeviceIDs
#define clCreateContext clf_clCreateContext
#define clCreateCommandQueue clf_clCreateCommandQueue
#define clCreateProgramWithSource clf_clCreateProgramWithSource
#define clBuildProgram clf_clBuildProgram
#define clCreateKernel clf_clCreateKernel
#define clCreateBuffer clf_clCreateBuffer
#define clSetKernelArg clf_clSetKernelArg
#define clEnqueueNDRangeKernel clf_clEnqueueNDRangeKernel
#define clFinish clf_clFinish
#define clEnqueueReadBuffer clf_clEnqueueReadBuffer
#define clGetProgramBuildInfo clf_clGetProgramBuildInfo
static void *clh;
int main(void) {
    dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL_adreno.so", RTLD_NOW | RTLD_GLOBAL);
    clh = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
    if (!clh) { printf("no ICD\n"); return 1; }
    LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clCreateContext); LOAD(clCreateCommandQueue);
    LOAD(clCreateProgramWithSource); LOAD(clBuildProgram); LOAD(clCreateKernel); LOAD(clCreateBuffer);
    LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel); LOAD(clFinish); LOAD(clEnqueueReadBuffer); LOAD(clGetProgramBuildInfo);
    cl_platform_id plat; cl_uint n = 0;
    clGetPlatformIDs(1, &plat, &n);
    cl_device_id dev; cl_uint nd = 0;
    clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, NULL);
    /* test kernel: char16 dot with the int8 dot product extension */
    const char *src =
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "__kernel void t(__global const char16 *a, __global const char16 *b, __global int *o) {\n"
        "  int acc = dot_acc_sat_act8(a[0], b[0], 0);\n"
        "  o[0] = acc;\n"
        "}\n";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, NULL);
    cl_int rc = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) {
        char log[8192]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        printf("char16 dot build FAILED:\n%s\n", log);
        return 1;
    }
    cl_kernel k = clCreateKernel(prog, "t", &rc);
    char a[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    char b[16] = {1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    cl_mem ma = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, 16, &a, NULL);
    cl_mem mb = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, 16, &b, NULL);
    cl_mem mo = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, 4, NULL, NULL);
    clSetKernelArg(k, 0, sizeof(ma), &ma); clSetKernelArg(k, 1, sizeof(mb), &mb); clSetKernelArg(k, 2, sizeof(mo), &mo);
    size_t gsz = 1;
    rc = clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, NULL, 0, NULL, NULL);
    clFinish(q);
    int out = 0;
    clEnqueueReadBuffer(q, mo, CL_TRUE, 0, 4, &out, 0, NULL, NULL);
    printf("char16 dot test: %s (out=%d, expect 1+6+11+16=34)\n", out == 34 ? "PASS" : "FAIL", out);
    return 0;
}
