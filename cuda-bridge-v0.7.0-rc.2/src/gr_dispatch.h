/* Only the verified Win64 Q4-lite symbols. limit = -1 single, 0 runtime count, >0 exact count. */
typedef struct {const char *name; int op,scaled,limit;} GrSpec;
static const GrSpec specs[]={
    {"17gr_down_q8_kernelILi1EEEvNS1_7GrMultiEPfS4_",1,2,1},
    {"15gr_up_q8_kernelILi1EEEvNS1_7GrMultiEPKfS5_",2,2,1},
    {"17gr_down_q8_kernelILi2EEEvNS1_7GrMultiEPfS4_",1,2,2},
    {"15gr_up_q8_kernelILi2EEEvNS1_7GrMultiEPKfS5_",2,2,2},
    {"17gr_down_q8_kernelILi3EEEvNS1_7GrMultiEPfS4_",1,2,3},
    {"15gr_up_q8_kernelILi3EEEvNS1_7GrMultiEPKfS5_",2,2,3},
    {"17gr_down_q8_kernelILi4EEEvNS1_7GrMultiEPfS4_",1,2,4},
    {"15gr_up_q8_kernelILi4EEEvNS1_7GrMultiEPKfS5_",2,2,4},
    {"17gr_down_q8_kernelILi5EEEvNS1_7GrMultiEPfS4_",1,2,5},
    {"15gr_up_q8_kernelILi5EEEvNS1_7GrMultiEPKfS5_",2,2,5},
    {"17gr_down_q8_kernelILi6EEEvNS1_7GrMultiEPfS4_",1,2,6},
    {"15gr_up_q8_kernelILi6EEEvNS1_7GrMultiEPKfS5_",2,2,6},
    {"17gr_down_q8_kernelILi7EEEvNS1_7GrMultiEPfS4_",1,2,7},
    {"15gr_up_q8_kernelILi7EEEvNS1_7GrMultiEPKfS5_",2,2,7},
    {"17gr_down_q8_kernelILi8EEEvNS1_7GrMultiEPfS4_",1,2,8},
    {"15gr_up_q8_kernelILi8EEEvNS1_7GrMultiEPKfS5_",2,2,8},
    {"20gr_norm_multi_kernelENS1_7GrMultiE",0,0,0},
    {"20gr_norm_split_kernelENS1_7GrMultiE",0,0,0},
    {"25gr_norm_split_fast_kernelENS1_7GrMultiE",0,0,0},
    {"20gr_down_multi_kernelILi1024ELi4ELb0EEEvNS1_7GrMultiE",1,0,0},
    {"20gr_down_multi_kernelILi1024ELi8ELb0EEEvNS1_7GrMultiE",1,0,0},
    {"20gr_down_multi_kernelILi2048ELi4ELb0EEEvNS1_7GrMultiE",1,0,0},
    {"20gr_down_multi_kernelILi2048ELi8ELb0EEEvNS1_7GrMultiE",1,0,0},
    {"14gr_down_kernelILb0EEEvNS0_11FusedGrArgsE",3,0,-1},
    {"12gr_up_kernelILb0EEEvNS0_11FusedGrArgsE",2,0,-1},
    {"20gr_down_multi_kernelILi1024ELi4ELb1EEEvNS1_7GrMultiE",1,1,0},
    {"20gr_down_multi_kernelILi1024ELi8ELb1EEEvNS1_7GrMultiE",1,1,0},
    {"20gr_down_multi_kernelILi2048ELi4ELb1EEEvNS1_7GrMultiE",1,1,0},
    {"20gr_down_multi_kernelILi2048ELi8ELb1EEEvNS1_7GrMultiE",1,1,0},
    {"14gr_down_kernelILb1EEEvNS0_11FusedGrArgsE",3,1,-1},
    {"12gr_up_kernelILb1EEEvNS0_11FusedGrArgsE",2,1,-1},
    {"18gr_up_multi_kernelILi1ELb1ELb0EEEvNS1_7GrMultiE",2,0,1},
    {"18gr_up_multi_kernelILi1ELb1ELb1EEEvNS1_7GrMultiE",2,1,1},
    {"21gr_down_staged_kernelILi1ELb1EEEvNS1_7GrMultiE",1,0,1},
    {"17gr_up_wide_kernelILi1ELb1EEEvNS1_7GrMultiE",2,0,1},
    {"18gr_up_multi_kernelILi2ELb1ELb0EEEvNS1_7GrMultiE",2,0,2},
    {"18gr_up_multi_kernelILi2ELb1ELb1EEEvNS1_7GrMultiE",2,1,2},
    {"21gr_down_staged_kernelILi2ELb1EEEvNS1_7GrMultiE",1,0,2},
    {"17gr_up_wide_kernelILi2ELb1EEEvNS1_7GrMultiE",2,0,2},
    {"18gr_up_multi_kernelILi3ELb1ELb0EEEvNS1_7GrMultiE",2,0,3},
    {"18gr_up_multi_kernelILi3ELb1ELb1EEEvNS1_7GrMultiE",2,1,3},
    {"21gr_down_staged_kernelILi3ELb1EEEvNS1_7GrMultiE",1,0,3},
    {"17gr_up_wide_kernelILi3ELb1EEEvNS1_7GrMultiE",2,0,3},
    {"18gr_up_multi_kernelILi4ELb1ELb0EEEvNS1_7GrMultiE",2,0,4},
    {"18gr_up_multi_kernelILi4ELb1ELb1EEEvNS1_7GrMultiE",2,1,4},
    {"21gr_down_staged_kernelILi4ELb1EEEvNS1_7GrMultiE",1,0,4},
    {"17gr_up_wide_kernelILi4ELb1EEEvNS1_7GrMultiE",2,0,4},
    {"18gr_up_multi_kernelILi5ELb1ELb0EEEvNS1_7GrMultiE",2,0,5},
    {"18gr_up_multi_kernelILi5ELb1ELb1EEEvNS1_7GrMultiE",2,1,5},
    {"21gr_down_staged_kernelILi5ELb1EEEvNS1_7GrMultiE",1,0,5},
    {"17gr_up_wide_kernelILi5ELb1EEEvNS1_7GrMultiE",2,0,5},
    {"18gr_up_multi_kernelILi6ELb1ELb0EEEvNS1_7GrMultiE",2,0,6},
    {"18gr_up_multi_kernelILi6ELb1ELb1EEEvNS1_7GrMultiE",2,1,6},
    {"21gr_down_staged_kernelILi6ELb1EEEvNS1_7GrMultiE",1,0,6},
    {"17gr_up_wide_kernelILi6ELb1EEEvNS1_7GrMultiE",2,0,6},
    {"18gr_up_multi_kernelILi8ELb0ELb0EEEvNS1_7GrMultiE",2,0,0},
    {"18gr_up_multi_kernelILi8ELb0ELb1EEEvNS1_7GrMultiE",2,1,0},
    {"21gr_down_staged_kernelILi8ELb0EEEvNS1_7GrMultiE",1,0,0},
    {"17gr_up_wide_kernelILi8ELb0EEEvNS1_7GrMultiE",2,0,0},
    {"21gr_down_staged_kernelILi4ELb0EEEvNS1_7GrMultiE",1,0,0},
};
static const GrSpec *gr_lookup(const KernelRegistration *k){
    const char prefix[]="_ZN6strata7kernels44_GLOBAL__N__59bbbfdc_11_fused_gr_cu_ba228eea";
    if(!k||!k->name||strncmp(k->name,prefix,sizeof(prefix)-1))return NULL;
    const char *suffix=k->name+sizeof(prefix)-1;
    for(unsigned i=0;i<sizeof(specs)/sizeof(specs[0]);i++)
        if(!strcmp(suffix,specs[i].name))return specs+i;
    return NULL;
}
RT_EXPORT int cudaFuncSetAttribute(const void *key,int attr,int value){
    AcquireSRWLockShared(&registry_lock);
    Fat *f=NULL;
    const GrSpec *g=gr_lookup(lookup7(key,&f));
    /* Replaced kernels use fixed local storage and need no dynamic allocation. */
    int rc=g && (attr==8||attr==9) ? (value<(attr==8?0:-1)||value>(attr==8?227328:100)?1:0) : 801;
    ReleaseSRWLockShared(&registry_lock);
    return set_err(rc);
}
static int gr_launch(const GrSpec *g,void **args,void *stream){
    if(!args||!args[0])return 1;
    int count=1;
    if(g->limit>=0)memcpy(&count,(const char*)args[0]+1352,4);
    if(g->limit>0 && count!=g->limit)return 1;
    if(g->scaled==2){
        uint64_t base,part,squares;
        if(!args[1]||!args[2])return 1;
        memcpy(&base,(const char*)args[0]+1344,8);
        memcpy(&part,args[1],8);memcpy(&squares,args[2],8);
        if(base!=part||squares!=part+count*8*260*4)return 1;
    }
    typedef int(WINAPI *GrFn)(int,int,int,const void*,void*);
    GrFn run=DRIVER7(GrFn,arcGrQ4);
    int rc=run?run(g->op,g->limit>=0,g->scaled,args[0],stream):801;
    static unsigned traced[sizeof(specs)/sizeof(specs[0])];
    if(!traced[g-specs]++ && getenv("ARC07_GR_TRACE"))
        fprintf(stderr,"[arc07] GR %s tokens=%d status=%d\n",g->name,count,rc);
    return rc;
}
