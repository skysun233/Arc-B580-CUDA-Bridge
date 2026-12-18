/* Native adapter only for the audited Windows Q4-lite ABI. */
#include "gr_source.h"
typedef struct {
    uint64_t r, ro;
    uint8_t apply, pad[7];
    uint64_t bo, prev, weights, down, up, inj;
    float epsilon;
    uint32_t pad2;
    uint64_t lo, rs, outinj, mixed, qdown, qup, qinj, quant, counter, sd, su;
} GrToken;
typedef struct {GrToken args[8]; uint64_t scratch; int32_t count, pad;} GrBatch;
_Static_assert(sizeof(GrToken)==168 && offsetof(GrToken,lo)==80 && offsetof(GrToken,su)==160,"GR ABI");
_Static_assert(sizeof(GrBatch)==1360 && offsetof(GrBatch,count)==1352,"multi ABI");
static ze_module_handle_t gr_mod;
static const char *const gr_names[]={"gr_norm","gr_down","gr_up","gr_pack","q4_embed","q4_broadcast","gr_parts","gr_reduce","arc_mmvq80","arc_conv","arc_ab","arc_step","arc_router_proj","arc_router_top","arc_publish","arc_act","arc_grouped","arc_hidden","arc_transfer","arc_rows","arc_combine","arc_post","arc_rowstats","arc_logits","arc_rope","arc_kv","arc_index","arc_score","arc_top","arc_chunk","arc_merge","arc_conv_saved","arc_copy_sel","arc_mmvq_xe","arc_gr_up_xe","arc_gr_parts4"};
enum { ARC_NATIVE_COUNT = sizeof(gr_names)/sizeof(*gr_names) };
static ze_kernel_handle_t gr_kernel[ARC_NATIVE_COUNT];
static void release_gr(void){
    for(int i=0;i<ARC_NATIVE_COUNT;i++)if(gr_kernel[i]){
        g_ze.zeKernelDestroy(gr_kernel[i]);gr_kernel[i]=NULL;
    }
    if(gr_mod){g_ze.zeModuleDestroy(gr_mod);gr_mod=NULL;}
}
static int prepare_gr(void){
    if(gr_mod)return 0;
    uint8_t *binary=NULL;size_t size=0;
    if(arc_compile_ocl(gr_source,&binary,&size))return CUDA_ERROR_INVALID_IMAGE;
    ze_module_desc_t desc={.stype=ZE_STRUCTURE_TYPE_MODULE_DESC,.format=ZE_MODULE_FORMAT_NATIVE,.inputSize=size,.pInputModule=binary};
    ze_result_t ret=g_ze.zeModuleCreate(g_context,g_device,&desc,&gr_mod,NULL);
    free(binary);
    if(ret)return map_ze_result(ret);
    for(int i=0;i<ARC_NATIVE_COUNT;i++){
        ze_kernel_desc_t kd={.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC,.pKernelName=gr_names[i]};
        ret=g_ze.zeKernelCreate(gr_mod,&kd,&gr_kernel[i]);
        if(!ret)ret=g_ze.zeKernelSetGroupSize(gr_kernel[i],(i==3||i==15||i==16||i==17)?32:(i==12||i==13)?256:128,1,1);
        if(!ret)ret=g_ze.zeKernelSetIndirectAccess(gr_kernel[i],ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE|ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST);
        if(ret){release_gr();return map_ze_result(ret);}
    }
    return 0;
}
static int gr_valid(uint64_t p,size_t n){
    if(!p||p>UINT64_MAX-n)return 0;
    return find_dev_range(p,n)>=0||is_pinned_host_ptr((const void*)(uintptr_t)p,n);
}
#include "mmvq_native.h"
#include "gdn_native.h"
#include "router_native.h"
static int arc_check_ptrs(const uint64_t *a,const char *types);
#include "commit_native.h"
#include "qsa_native.h"
#include "post_native.h"
#include "moe_native.h"
#include "expert_native.h"
static size_t arc_remaining(uint64_t p){
    const AllocSlot *tables[]={g_dev_allocs,g_host_allocs};
    const int caps[]={DEVICE_ALLOC_LIMIT,HOST_ALLOC_LIMIT};
    for(int j=0;j<2;j++)for(int i=0;i<caps[j];i++){
        const AllocSlot *slot=&tables[j][i];
        uint64_t base=(uintptr_t)slot->address;
        if(slot->used && p>=base && p-base<slot->size)return slot->size-(p-base);
    }
    return 0;
}
/* The source address stays in the captured command. No snapshot on the CPU. */
EXPORT arcQ4Input(int op,void **args,uint32_t tokens,void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    if(!args||!tokens||tokens>131072||op<0||op>3)return 1;
    int argc=op==1?6:op==2?4:3;
    uint64_t a[6]={0},values[4]={0};
    for(int i=0;i<argc;i++){
        if(!args[i])return 1;
        memcpy(&a[i],args[i],(op==1&&i==0)||(op==2&&i==3)||(op==3&&i==2)?4:8);
    }
    if(op==0){
        if(!a[2]||a[2]>SIZE_MAX/4||!is_pinned_host_ptr((const void*)(uintptr_t)a[1],4*a[2]))return 1;
        return cuMemcpyHtoDAsync_v2(a[0],(void*)(uintptr_t)a[1],4*a[2],stream);
    }
    if(op==1){
        if(a[0]!=8||a[4]!=2048||a[2]!=2176)return 801;
        values[0]=a[1];values[1]=a[3];values[2]=a[5];values[3]=arc_remaining(a[1])/2176;
        if(!values[3]||!gr_valid(a[3],tokens*4ull)||!gr_valid(a[5],tokens*8192ull))return 1;
    }else if(op==3){
        if(!a[2]||a[2]>INT32_MAX||a[2]%32||!gr_valid(a[0],a[2]*4)||!gr_valid(a[1],a[2]/32*36))return 1;
        values[0]=a[0];values[1]=a[1];
    }else{
        if(a[2]!=2048||a[3]!=4)return 801;
        values[0]=a[0];values[1]=a[1];
        if(!gr_valid(a[0],tokens*8192ull)||!gr_valid(a[1],tokens*32768ull))return 1;
    }
    int ok=0,ordered=0,capturing=0;
    GraphCmdList *capture=NULL;
    ze_command_list_handle_t cmd=resolve_stream_ex(stream,&ok,&ordered,&capturing,&capture);
    if(!ok)return 1;
    int rc=prepare_gr();if(rc)return rc;
    if(!capturing&&(rc=sync_graph_queue_if_dirty()))return rc;
    ze_kernel_handle_t k=gr_kernel[op==3?3:op+3];
    for(int i=0;i<(op==1?4:2);i++){
        ze_result_t r=g_ze.zeKernelSetArgumentValue(k,i,8,&values[i]);
        if(r)return map_ze_result(r);
    }
    ze_group_count_t grid={op==3?(uint32_t)(a[2]/32):tokens*(op==1?16u:64u),1,1};
    ze_result_t r=g_ze.zeCommandListAppendLaunchKernel(cmd,k,&grid,NULL,0,NULL);
    if(!r&&capture)post_append_capture_step(capture);
    else if(!r&&!ordered)r=g_ze.zeCommandListAppendBarrier(cmd,NULL,0,NULL);
    return map_ze_result(r);
}
static int check_gr(const GrToken *a,int op,uint64_t scratch){
    if(!gr_valid(a->r,8192*4)||!gr_valid(a->weights,8192*4)||!gr_valid(a->rs,4*4))return 1;
    if(a->apply && (!gr_valid(a->bo,2048*4)||!gr_valid(a->prev,4*4)))return 1;
    if(scratch && !gr_valid(scratch,a->qdown?8*260*4:8192*4))return 1;
    if(op==0)return 0;
    if(!gr_valid(a->lo,256*4))return 1;
    if(a->qdown){
        if(!gr_valid(a->qdown,65536*34)||!gr_valid(a->qup,65536*34)||!gr_valid(a->counter,8*4))return 1;
        if(a->qinj&&!gr_valid(a->qinj,1024*34))return 1;
        if(!a->qinj&&a->inj&&!gr_valid(a->inj,65536))return 1;
        if((a->qinj||a->inj)&&!gr_valid(a->outinj,16))return 1;
    }else if(op==1){
        if(!gr_valid(a->down,8192*256*(a->sd?1:2))||(a->sd&&!gr_valid(a->sd,8192*256/8)))return 1;
        if(a->inj&&(!gr_valid(a->inj,4*8192*2)||!gr_valid(a->outinj,4*4)))return 1;
    }
    if(op==2){
        if(!a->qup&&(!gr_valid(a->up,8192*256*(a->su?1:2))||(a->su&&!gr_valid(a->su,8192*256/8))))return 1;
        if(!gr_valid(a->mixed,2048*4)||(a->apply&&!gr_valid(a->ro,8192*4)))return 1;
        if(a->quant&&!gr_valid(a->quant,64*36))return 1;
    }
    return 0;
}
static int submit_gr(int stage,const GrToken *a,uint64_t scratch,ze_command_list_handle_t cmd,GraphCmdList *capture,int ordered){
    int xe=stage==2&&!getenv("ARC07_GR_REFERENCE");
    int four=stage==6&&!getenv("ARC07_GR_REFERENCE");
    ze_kernel_handle_t kernel=gr_kernel[xe?34:four?35:stage];
    uint32_t apply=a->apply;
    const void *values[]={&a->r,&a->ro,&apply,&a->bo,&a->prev,&a->weights,&a->down,&a->up,&a->inj,&a->epsilon,
                         &a->lo,&a->rs,&a->outinj,&a->mixed,&a->sd,&a->su,&scratch,&a->quant,&a->qdown,&a->qup,&a->qinj,&a->counter};
    if(stage==3){values[0]=&a->mixed;values[1]=&a->quant;}
    for(unsigned i=0;i<(stage==3?2:sizeof(values)/sizeof(*values));i++){
        ze_result_t rc=g_ze.zeKernelSetArgumentValue(kernel,i,(i==2||i==9)?4:8,values[i]);
        if(rc)return map_ze_result(rc);
    }
    uint32_t groups[]={4,a->inj?260:256,2048,64,0,0,8*261,3};
    ze_group_count_t grid={xe?256:four?8*66:groups[stage],1,1};
    ze_result_t rc=g_ze.zeCommandListAppendLaunchKernel(cmd,kernel,&grid,NULL,0,NULL);
    if(!rc&&capture)post_append_capture_step(capture);
    else if(!rc&&!ordered)rc=g_ze.zeCommandListAppendBarrier(cmd,NULL,0,NULL);
    return map_ze_result(rc);
}
/* op 0 norm, 1 down, 2 up, 3 combined single-token norm + down */
EXPORT arcGrQ4(int op,int multi,int scaled,const void *params,void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    if(!params||op<0||op>3)return 1;
    const GrBatch *batch=params;
    int n=multi?batch->count:1;
    if(n<=0||n>8)return 1;
    if(scaled==2){
        if(!multi||(op!=1&&op!=2)||!gr_valid(batch->scratch,(size_t)n*8*261*4))return 1;
    }else if(multi && op!=2 && !gr_valid(batch->scratch,(size_t)n*8192*4))return 1;
    GrToken local[8];
    uint64_t scratch[8];
    for(int i=0;i<n;i++){
        GrToken *a=&local[i];
        *a=multi?batch->args[i]:*(const GrToken*)params;
        if(multi){
            const GrToken *base=&batch->args[0];
            a->down=base->down;a->inj=base->inj;a->up=base->up;a->sd=base->sd;a->su=base->su;
        }else a->quant=0;
        if(scaled!=1){a->sd=0;a->su=0;}
        if(scaled==1 && ((op!=2&&!a->sd)||(op==2&&!a->su)))return 1;
        if(scaled==2){
            if(!a->qdown||!a->qup)return 1;
            scratch[i]=batch->scratch+i*8*260*4;
            /* Local argument copy: reuse the spare counter slot for the squares base. */
            a->counter=batch->scratch+(n*260+i)*8*4;
        }else{
            a->qdown=a->qup=a->qinj=a->counter=0;
            scratch[i]=multi && op!=2?batch->scratch+i*8192*4:0;
        }
        int rc=check_gr(a,op==3?1:op,scratch[i]);
        if(rc)return rc;
    }
    int ok=0,ordered=0,capturing=0;
    GraphCmdList *capture=NULL;
    ze_command_list_handle_t cmd=resolve_stream_ex(stream,&ok,&ordered,&capturing,&capture);
    if(!ok)return 1;
    int rc=prepare_gr();if(rc)return rc;
    if(!capturing&&(rc=sync_graph_queue_if_dirty()))return rc;
    for(int i=0;i<n;i++){
        if(op==3 && (rc=submit_gr(0,&local[i],0,cmd,capture,ordered)))return rc;
        if(scaled==2&&op==2&&(rc=submit_gr(7,&local[i],scratch[i],cmd,capture,ordered)))return rc;
        int stage=scaled==2&&op==1?6:op==3?1:op;
        if((rc=submit_gr(stage,&local[i],scratch[i],cmd,capture,ordered)))return rc;
        if(op==2 && local[i].quant && (rc=submit_gr(3,&local[i],0,cmd,capture,ordered)))return rc;
    }
    return 0;
}
