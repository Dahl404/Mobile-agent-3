/* list dot-product-ish extensions + probe signatures */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <CL/cl.h>
#define CLFN(ret, name, args) ret (*clf_##name) args
CLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id*, cl_uint*));
CLFN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*));
CLFN(cl_int, clGetDeviceInfo, (cl_device_id, cl_device_info, size_t, void*, size_t*));
CLFN(cl_context, clCreateContext, (const cl_context_properties*, cl_uint, const cl_device_id*, void (*)(const char*, const void*, size_t, void*), void*, cl_int*));
CLFN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_command_queue_properties, cl_int*));
CLFN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char* const*, const size_t*, cl_int*));
CLFN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id*, const char*, void (*)(cl_program, void*), void*));
CLFN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*));
#define LOAD(s) do { *(void**)&clf_##s = dlsym(clh, #s); if (!*(void**)&clf_##s) { printf("missing " #s "\n"); return 1; } } while (0)
#define clGetPlatformIDs clf_clGetPlatformIDs
#define clGetDeviceIDs clf_clGetDeviceIDs
#define clGetDeviceInfo clf_clGetDeviceInfo
#define clCreateContext clf_clCreateContext
#define clCreateCommandQueue clf_clCreateCommandQueue
#define clCreateProgramWithSource clf_clCreateProgramWithSource
#define clBuildProgram clf_clBuildProgram
#define clGetProgramBuildInfo clf_clGetProgramBuildInfo
static void *clh;
int main(void) {
    dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL_adreno.so", RTLD_NOW | RTLD_GLOBAL);
    clh = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
    if (!clh) return 1;
    LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clGetDeviceInfo); LOAD(clCreateContext);
    LOAD(clCreateCommandQueue); LOAD(clCreateProgramWithSource); LOAD(clBuildProgram); LOAD(clGetProgramBuildInfo);
    cl_platform_id plat; cl_uint n = 0; clGetPlatformIDs(1, &plat, &n);
    cl_device_id dev; cl_uint nd = 0; clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    char ext[8192]; clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext), ext, NULL);
    printf("--- dot-ish extensions ---\n");
    char *save = NULL;
    for (char *tok = strtok_r(ext, " ", &save); tok; tok = strtok_r(NULL, " ", &save))
        if (strstr(tok, "dot") || strstr(tok, "int8") || strstr(tok, "qcom"))
            printf("  %s\n", tok);
    printf("---\n");
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    /* try several signatures */
    const char *srcs[] = {
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "int f(char16 a, char16 b) { return dot_acc_sat_act8(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "int f(char8 a, char8 b) { return dot_acc_sat_act8(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "int f(int16 a, int16 b) { return dot_acc_sat_act8(a, b, 0); }\n",
        "int f(char16 a, char16 b) { return dot_acc_sat_act8(a, b, 0); }\n",
        "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
        "int f(char16 a, char16 b) { return dot_4x8packed_act8(a, b, 0); }\n",
    };
    for (int i = 0; i < 5; i++) {
        cl_program p = clCreateProgramWithSource(ctx, 1, &srcs[i], NULL, NULL);
        cl_int rc = clBuildProgram(p, 1, &dev, NULL, NULL, NULL);
        char log[2048];
        if (rc != CL_SUCCESS) clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        printf("variant %d: %s\n", i, rc == CL_SUCCESS ? "COMPILES" : "fails");
    }
    return 0;
}
