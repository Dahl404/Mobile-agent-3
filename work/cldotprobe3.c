/* probe cl_qcom_dot_product8 signatures */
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
    if (!clh) return 1;
    LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clCreateContext); LOAD(clCreateCommandQueue);
    LOAD(clCreateProgramWithSource); LOAD(clBuildProgram); LOAD(clCreateKernel); LOAD(clCreateBuffer);
    LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel); LOAD(clFinish); LOAD(clEnqueueReadBuffer); LOAD(clGetProgramBuildInfo);
    cl_platform_id plat; cl_uint n = 0; clGetPlatformIDs(1, &plat, &n);
    cl_device_id dev; cl_uint nd = 0; clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, NULL);
    const char *srcs[] = {
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "int f(uchar8 a, uchar8 b) { return dot_product8(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "int f(uchar16 a, uchar16 b) { return dot_product8(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "int f(uchar16 a, uchar16 b) { return dot_product_4x8packed(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "int f(char8 a, char8 b) { return dot_product8(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n"
        "int f(uchar4 a, uchar4 b) { return dot_product8(a, b, 0); }\n",
        /* try without the qcom pragma but with khr pragma */
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "int f(char4 a, char4 b) { return dot_acc_sat_act8(a, b, 0); }\n",
    };
    int compiled[6] = {0};
    for (int i = 0; i < 6; i++) {
        cl_program p = clCreateProgramWithSource(ctx, 1, &srcs[i], NULL, NULL);
        cl_int rc = clBuildProgram(p, 1, &dev, NULL, NULL, NULL);
        compiled[i] = (rc == CL_SUCCESS);
        printf("variant %d: %s\n", i, rc == CL_SUCCESS ? "COMPILES" : "fails");
    }
    /* run the uchar16 dot if it compiled */
    if (compiled[1]) {
        cl_program p = clCreateProgramWithSource(ctx, 1, &srcs[1], NULL, NULL);
        clBuildProgram(p, 1, &dev, NULL, NULL, NULL);
        cl_kernel k = clCreateKernel(p, "f", NULL);
        unsigned char a[16] = {1,2,3,4,5,6,7,8, 9,10,11,12,13,14,15,16};
        unsigned char b[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        cl_mem ma = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, 16, a, NULL);
        cl_mem mb = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, 16, b, NULL);
        clSetKernelArg(k, 0, sizeof(ma), &ma); clSetKernelArg(k, 1, sizeof(mb), &mb);
        size_t gsz = 1;
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, NULL, 0, NULL, NULL);
        clFinish(q);
        printf("ran uchar16 variant (expect 1+6+11+16=34, but uchar dot = 34)\n");
    }
    return 0;
}
