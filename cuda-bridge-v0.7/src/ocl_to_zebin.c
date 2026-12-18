/*
 * ocl_to_zebin.c — Compile an OpenCL C file using the Intel Arc OpenCL NEO JIT
 * into a native ZeBin ELF binary (.zebin) for Level Zero ZE_MODULE_FORMAT_NATIVE.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_program;
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;

#define CL_SUCCESS 0
#define CL_PLATFORM_NAME 0x0902
#define CL_DEVICE_TYPE_GPU ((cl_ulong)4)
#define CL_PROGRAM_BINARY_SIZES 0x1165
#define CL_PROGRAM_BINARIES 0x1166
#define CL_PROGRAM_BUILD_LOG 0x1183

typedef cl_int (__stdcall *PFN_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (__stdcall *PFN_clGetPlatformInfo)(cl_platform_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (__stdcall *PFN_clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *);
typedef cl_context (__stdcall *PFN_clCreateContext)(const void *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_program (__stdcall *PFN_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (__stdcall *PFN_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (__stdcall *PFN_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_int (__stdcall *PFN_clGetProgramInfo)(cl_program, cl_uint, size_t, void *, size_t *);
typedef cl_int (__stdcall *PFN_clReleaseProgram)(cl_program);
typedef cl_int (__stdcall *PFN_clReleaseContext)(cl_context);

typedef cl_int (__stdcall *PFN_clGetDeviceInfo)(cl_device_id,cl_uint,size_t,void*,size_t*);

static int arc_compile_ocl(const char *src,uint8_t **binary,size_t *size) {
    HMODULE h=LoadLibraryExW(L"OpenCL.dll",NULL,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!h) return 1;
    cl_context ctx=NULL;
    cl_program prog=NULL;
    cl_device_id target=NULL;
    int rc=1;
    cl_int status;
    cl_platform_id platforms[32];
    cl_uint count=0;
    uint8_t *data=NULL;
#define CL_LOAD(fn) PFN_##fn fn=(PFN_##fn)(uintptr_t)GetProcAddress(h,#fn); if(!fn) goto done
    CL_LOAD(clReleaseContext);
    CL_LOAD(clReleaseProgram);
    CL_LOAD(clGetPlatformIDs);
    CL_LOAD(clGetDeviceIDs);
    CL_LOAD(clGetDeviceInfo);
    CL_LOAD(clCreateContext);
    CL_LOAD(clCreateProgramWithSource);
    CL_LOAD(clBuildProgram);
    CL_LOAD(clGetProgramBuildInfo);
    CL_LOAD(clGetProgramInfo);
#undef CL_LOAD
    if(clGetPlatformIDs(32,platforms,&count)) goto done;
    for(unsigned i=0; i<count && i<32 && !target;i++){
        cl_device_id devices[16];
        cl_uint n=0;
        if(clGetDeviceIDs(platforms[i],CL_DEVICE_TYPE_GPU,16,devices,&n)) continue;
        for(unsigned j=0;j<n && j<16;j++){
            char name[256]={0};
            if(!clGetDeviceInfo(devices[j],0x102B,sizeof(name)-1,name,NULL) && strstr(name,"B580")){
                target=devices[j];break;
            }
        }
    }
    if(!target) goto done;
    ctx=clCreateContext(NULL,1,&target,NULL,NULL,&status);
    if(!ctx || status) goto done;
    prog=clCreateProgramWithSource(ctx,1,&src,NULL,&status);
    if(!prog || status) goto done;
    if(clBuildProgram(prog,1,&target,"-cl-std=CL2.0",NULL,NULL)){
        char log[4096]={0};
        clGetProgramBuildInfo(prog,target,CL_PROGRAM_BUILD_LOG,sizeof(log)-1,log,NULL);
        fprintf(stderr,"[arc07] OpenCL build failed: %s\n",log);goto done;
    }
    if(clGetProgramInfo(prog,CL_PROGRAM_BINARY_SIZES,sizeof(*size),size,NULL) || *size<16) goto done;
    data=malloc(*size);
    if(!data || clGetProgramInfo(prog,CL_PROGRAM_BINARIES,sizeof(data),&data,NULL) || memcmp(data,"\177ELF",4)) goto done;
    *binary=data;
    rc=0;
done:
    if(rc) free(data);
    if(prog) clReleaseProgram(prog);
    if(ctx) clReleaseContext(ctx);
    FreeLibrary(h);
    return rc;
}
