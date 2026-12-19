/* CUDA 12 Windows fatbinary wrapper + PTX records. Never execute SASS.
   Native callers own the image and must keep it valid until unregistration. */
typedef struct { unsigned magic, version; const unsigned char *data; void *reserved; } FatWrapper;
typedef struct KernelRegistration {
    const void *host;
    const char *name;
    void *fn;
    struct KernelRegistration *next;
} KernelRegistration;
typedef struct Fat {
    const void *image;
    char *ptx;
    void *mod;
    int sealed;
    KernelRegistration *kernels;
    struct Fat *next;
} Fat;
static Fat *fat_list;
static SRWLOCK registry_lock=SRWLOCK_INIT;
static unsigned read32(const unsigned char *p){unsigned x;memcpy(&x,p,4);return x;}
static size_t read64(const unsigned char *p){size_t x;memcpy(&x,p,8);return x;}
static unsigned read16(const unsigned char *p){return p[0]|((unsigned)p[1]<<8);}
#define MAX_PTX_BYTES (16u*1024*1024)
static int extend_length(const unsigned char **p,const unsigned char *end,size_t *n){
    if(*n!=15)return 1;
    unsigned z;
    do{
        if(*p==end || *n>MAX_PTX_BYTES)return 0;
        z=*(*p)++;*n+=z;
    }while(z==255);
    return 1;
}
static int unpack_lz4(const unsigned char *p,size_t n,char *out,size_t capacity){
    const unsigned char *end=p+n;
    size_t pos=0;
    while(p<end){
        unsigned code=*p++;
        size_t literal=code>>4,match=code&15;
        if(!extend_length(&p,end,&literal)||literal>(size_t)(end-p)||literal>capacity-pos)return 0;
        memcpy(out+pos,p,literal);pos+=literal;p+=literal;
        if(p==end)break;
        if(end-p<2)return 0;
        unsigned offset=read16(p);p+=2;
        if(!offset||offset>pos||!extend_length(&p,end,&match)||match+4>capacity-pos)return 0;
        for(size_t i=0;i<match+4;i++,pos++)out[pos]=out[pos-offset];
    }
    return pos==capacity;
}
static char *get_ptx(const void *image){
    const unsigned char *p=image;
    if(!p)return NULL;
    if(*p=='.'||*p=='/'||*p==' '||*p=='\n'){
        size_t n=strnlen((const char*)p,MAX_PTX_BYTES);
        return n<MAX_PTX_BYTES?_strdup((const char*)p):NULL;
    }
    if(read32(p)==0x466243b1u)p=((const FatWrapper*)image)->data;
    if(!p||read32(p)!=0xba55ed50u||read16(p+4)!=1||read16(p+6)!=16)return NULL;
    size_t left=read64(p+8);
    if(left>1024u*1024*1024)return NULL;
    p+=16;
    while(left>=64){
        size_t h=read32(p+4),size=read64(p+8);
        if(h<64||h>left||size>left-h)return NULL;
        if(read16(p)==1){
            unsigned compressed=read32(p+40)&0x2000;
            size_t count=compressed?read32(p+16):size;
            size_t n=compressed?read64(p+56):size;
            if(!n||count>size||n>MAX_PTX_BYTES)return NULL;
            char *text=malloc(n+1);
            if(!text)return NULL;
            if(!compressed)memcpy(text,p+h,n);
            else if(!unpack_lz4(p+h,count,text,n)){free(text);return NULL;}
            text[n]=0;return text;
        }
        left-=h+size;p+=h+size;
    }
    return NULL;
}
RT_EXPORT void **__cudaRegisterFatBinary(const void *image){
    if(!image)return NULL;
    Fat *f=calloc(1,sizeof(*f));if(!f)return NULL;
    f->image=image;
    AcquireSRWLockExclusive(&registry_lock);
    f->next=fat_list;fat_list=f;
    ReleaseSRWLockExclusive(&registry_lock);
    return (void**)f;
}
RT_EXPORT void __cudaRegisterFatBinaryEnd(void **h){
    if(h)((Fat*)h)->sealed=1;
}
RT_EXPORT void __cudaRegisterFunction(void **h,const void *host,const char *device,const char *name,
                                    int limit,void *tid,void *bid,void *bd,void *gd,void *ws){
    (void)limit;(void)tid;(void)bid;(void)bd;(void)gd;(void)ws;
    if(!h||!host||(!device&&!name))return;
    KernelRegistration *k=calloc(1,sizeof(*k));if(!k)return;
    k->host=host;k->name=name?name:device;
    Fat *f=(Fat*)h;
    AcquireSRWLockExclusive(&registry_lock);
    k->next=f->kernels;f->kernels=k;
    ReleaseSRWLockExclusive(&registry_lock);
}
RT_EXPORT void __cudaRegisterVar(void **h,void *host,void *address,const char *name,int ext,size_t bytes,int constant,int global){
    /* No symbol transfers: cudaGetSymbolAddress / cudaMemcpyFromSymbol return 801. */
    (void)h;(void)host;(void)address;(void)name;(void)ext;(void)bytes;(void)constant;(void)global;
}
typedef int (WINAPI *Load7)(void**,const void*);
typedef int (WINAPI *Get7)(void**,void*,const char*);
typedef int (WINAPI *Launch7)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
typedef int (WINAPI *Unload7)(void*);
#define DRIVER7(type,name) ((type)(uintptr_t)GetProcAddress(g_rt.mod,#name))
RT_EXPORT void __cudaUnregisterFatBinary(void **h){
    AcquireSRWLockExclusive(&registry_lock);
    Fat **pp=&fat_list;
    while(*pp && *pp!=(Fat*)h)pp=&(*pp)->next;
    Fat *f=*pp;
    if(f){
        *pp=f->next;
        if(f->mod&&g_rt.mod){
            Unload7 unload=DRIVER7(Unload7,cuModuleUnload);
            if(unload){g_rt.cuCtxSynchronize();unload(f->mod);}
        }
        while(f->kernels){KernelRegistration *k=f->kernels;f->kernels=k->next;free(k);}
        free(f->ptx);free(f);
    }
    ReleaseSRWLockExclusive(&registry_lock);
}
typedef struct {unsigned x,y,z;} Dim7;
typedef struct {Dim7 grid,block; size_t shared;void *stream;} Config7;
typedef struct {Config7 cfg;void *attrs; unsigned count;} ConfigEx7;
static _Thread_local Config7 stack7[32];
static _Thread_local unsigned depth7;
RT_EXPORT unsigned __cudaPushCallConfiguration(Dim7 grid,Dim7 block,size_t shared,void *stream){
    if(depth7==32)return set_err(1);
    stack7[depth7++]=(Config7){grid,block,shared,stream};return 0;
}
RT_EXPORT int __cudaPopCallConfiguration(Dim7 *grid,Dim7 *block,size_t *shared,void **stream){
    if(!depth7||!grid||!block||!shared||!stream)return set_err(1);
    Config7 cfg=stack7[--depth7];*grid=cfg.grid;*block=cfg.block;*shared=cfg.shared;*stream=cfg.stream;return 0;
}
static KernelRegistration *lookup7(const void *key,Fat **owner){
    for(Fat *f=fat_list;f;f=f->next)for(KernelRegistration *k=f->kernels;k;k=k->next)
        if(k->host==key){*owner=f;return k;}
    return NULL;
}
RT_EXPORT int cudaFuncGetName(const char **name,const void *key){
    if(!name)return set_err(1);
    AcquireSRWLockShared(&registry_lock);
    Fat *f;KernelRegistration *k=lookup7(key,&f);
    *name=k?k->name:NULL;
    ReleaseSRWLockShared(&registry_lock);
    return set_err(k?0:801);
}
static int compile7(Fat *f,KernelRegistration *k){
    int rc;
    Load7 load=DRIVER7(Load7,cuModuleLoadData);
    Get7 get=DRIVER7(Get7,cuModuleGetFunction);
    if(!k||!load||!get)return 801;
    if(!f->ptx)f->ptx=get_ptx(f->image);
    if(!f->ptx)return 801;
    if(!f->mod && (rc=load(&f->mod,f->ptx)))return rc;
    if(!k->fn && (rc=get(&k->fn,f->mod,k->name)))return rc;
    return 0;
}
RT_EXPORT int cudaFuncGetAttributes(void *attr,const void *key){
    if(!attr)return set_err(1);
    if(ensure_init())return set_err(3);
    AcquireSRWLockExclusive(&registry_lock);
    Fat *f=NULL;KernelRegistration *k=lookup7(key,&f);
    int rc=compile7(f,k);
    if(!rc){
        typedef int (WINAPI *Info)(void*,size_t*,size_t*,unsigned*);
        Info info=DRIVER7(Info,arcKernelInfo);
        size_t local=0,priv=0;unsigned threads=0;
        rc=info?info(k->fn,&local,&priv,&threads):801;
        if(!rc){
            unsigned char *p=attr;memset(p,0,144);
            memcpy(p,&local,8);memcpy(p+16,&priv,8);memcpy(p+24,&threads,4);
        }
    }
    if(rc&&k)fprintf(stderr,"[arc07] cannot compile %.160s (PTX bytes: %zu, status %d)\n",k->name,f->ptx?strlen(f->ptx):0,rc);
    ReleaseSRWLockExclusive(&registry_lock);
    return set_err(map_cu_err(rc));
}
#include "gr_dispatch.h"
#include "mmvq_dispatch.h"
#include "gdn_dispatch.h"
#include "router_dispatch.h"
#include "expert_dispatch.h"
#include "pf_dispatch.h"
static int input_op7(const KernelRegistration *k){
    static const char *const names[]={
        "_ZN6strata7kernels27copy_i32_from_mapped_kernelEPiPVKix",
        "_ZN6strata7kernels46_GLOBAL__N__038c98a7_13_iq_kernels_cu_8289e10f17embed_rows_kernelEiPKhyPKixPf",
        "_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b424broadcast_streams_kernelEPKfPfxi",
        "_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c27native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi"
    };
    if(k&&k->name)for(int i=0;i<4;i++)if(!strcmp(k->name,names[i]))return i;
    return -1;
}
RT_EXPORT int cudaLaunchKernel(const void *key,Dim7 grid,Dim7 block,void **args,size_t shared,void *stream){
    if(ensure_init())return set_err(cudaErrorInitializationError);
    AcquireSRWLockExclusive(&registry_lock);
    Fat *f=NULL;KernelRegistration *k=lookup7(key,&f);
    const GrSpec *g=gr_lookup(k);
    int input=input_op7(k);
    MmvqSpec mm=match_mmvq(k);
    int gdn=gdn_match(k);
    int router=router_match(k);
    int expert=expert_match(k);
    int rc;
    if(!grid.x||!grid.y||!grid.z||!block.x||!block.y||!block.z)rc=1;
    else if(pf_match(k)>=0)rc=pf_launch(pf_match(k),grid,args,stream); else if(g)rc=gr_launch(g,args,stream);
    else if(mm.cols)rc=launch_mmvq(mm,args,stream);
    else if(gdn)rc=gdn_launch(gdn,grid,args,stream);
    else if(router>=0)rc=router_launch(router,grid,args,stream);
    else if(expert>=0)rc=expert_launch(expert,grid,args,stream);
    else if(input>=0){
        typedef int(WINAPI *InputFn)(int,void**,unsigned,void*);
        InputFn run=DRIVER7(InputFn,arcQ4Input);
        rc=run?run(input,args,grid.y,stream):801;
        static int seen[4];
        if(!seen[input]++ && getenv("ARC07_GR_TRACE"))fprintf(stderr,"[arc07] Q4 input op=%d status=%d\n",input,rc);
    }
    else{
        rc=shared?801:compile7(f,k);
        Launch7 launch=DRIVER7(Launch7,cuLaunchKernel);
        if(!rc)rc=launch?launch(k->fn,grid.x,grid.y,grid.z,block.x,block.y,block.z,0,stream,args,NULL):801;
    }
#ifdef ARC_INTERNAL_DIAG
    if(rc&&k&&getenv("ARC07_AUDIT_CAPTURE")){
        typedef int(WINAPI *Reject)(void*,int);
        Reject reject=DRIVER7(Reject,arcRejectCapture);
        if(reject&&!reject(stream,rc)){
            static const void *keys[256];static int n;
            int j=0;while(j<n&&keys[j]!=key)j++;
            if(j==n&&n<256){
                keys[n++]=key;
                static const char *const probe[]={
        "_ZN6strata7kernels47_GLOBAL__N__5c048236_14_native_rope_cu_7790182816norm_rope_kernelILb0EEEvPKfiS4_PfiifffffffPKiS7_NS0_7RopeTabE",
        "_ZN6strata7kernels40_GLOBAL__N__1ee6c48a_8_kv_q8_cu_d6ef906319kv_append_q8_kernelILb1EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib",
        "_ZN6strata7kernels54_GLOBAL__N__b117042c_21_native_qsa_indexer_cu_a917396e6appendILb0EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE",
        "_ZN6strata7kernels46_GLOBAL__N__3b0b8c5f_13_qsa_select_cu_3fed58be25block_scores_multi_kernelEPKfS3_S3_PKiixPfbNS0_12QsaScoreRowsE",
        "_ZN6strata7kernels46_GLOBAL__N__3b0b8c5f_13_qsa_select_cu_3fed58be21block_topk_reg_kernelILi33EEEvPKfPKixxPi",
        "_ZN6strata7kernels51_GLOBAL__N__96d4f9cf_18_qsa_decode_attn_cu_1052447217attn_chunk_kernelILi1ELb0ELb0ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix",
        "_ZN6strata7kernels51_GLOBAL__N__96d4f9cf_18_qsa_decode_attn_cu_1052447217attn_merge_kernelEPKfS3_S3_iPfx"
                };
                static const char *const codes[]={"pippiifffffffpp","ppppppppiiih iib","ppiiipfppppiffffffp","ppppippbR","ppppp","pAppiifpppiip","pppipp"};
                for(int r=0;r<7;r++)if(!strcmp(probe[r],k->name)){
                    fprintf(stderr,"[arc07] geometry %d",r);
                    int col=0;
                    for(const char *q=codes[r];*q;q++){
                        if(*q==' ')continue;
                        void *p=args[col++];
                        if(*q=='f')fprintf(stderr," %.8g",*(float*)p);
                        else if(*q=='i')fprintf(stderr," %d",*(int*)p);
                        else if(*q=='b')fprintf(stderr," %u",*(unsigned char*)p);
                        else for(int z=0;z<(*q=='h'?8:*q=='R'?17:*q=='A'?10:1);z++){
                            uint64_t u;memcpy(&u,(char*)p+8*z,8);
                            if(u<0x10000000)fprintf(stderr," %llu",(unsigned long long)u);
                            else fprintf(stderr," p");
                        }
                    }
                    fprintf(stderr,"\n");
                }
                fprintf(stderr,"[arc07] unresolved %.340s grid=%u,%u,%u block=%u,%u,%u error=%d\n",k->name,grid.x,grid.y,grid.z,block.x,block.y,block.z,rc);
            }
            rc=0;  /* recorded as an invalid node, surfaced at cudaStreamEndCapture */
        }
    }
#endif
    if(rc&&k)fprintf(stderr,"[arc07] kernel %.340s rejected (%d)\n",k->name,rc);
    ReleaseSRWLockExclusive(&registry_lock);
    return set_err(map_cu_err(rc));
}
RT_EXPORT int cudaLaunchKernelExC(const ConfigEx7 *cfg,const void *key,void **args){
    if(!cfg)return set_err(1);
    if(cfg->count)return set_err(801);
    return cudaLaunchKernel(key,cfg->cfg.grid,cfg->cfg.block,args,cfg->cfg.shared,cfg->cfg.stream);
}
