/* Exact suffixes of the audited Windows native_mmvq.cu kernels. */
typedef struct { unsigned cols,warps,pair; } MmvqSpec;
static MmvqSpec match_mmvq(const KernelRegistration *k){
    const char prefix[]="_ZN6strata7kernels47_GLOBAL__N__d061fa72_14_native_mmvq_cu_30eb090c24native_";
    MmvqSpec none={0};
    if(!k||!k->name||strncmp(k->name,prefix,sizeof(prefix)-1))return none;
    const char *s=k->name+sizeof(prefix)-1;
#define SINGLE(b) {"small_mmvq_kernelINS1_8Q80BlockELi8ELb" #b "EEEvPKT_PKNS1_8Q81BlockEPfii",{1,4,0}}
#define MULTI(n,w,r,t,p) {"mmvq_multi_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi" #n "ELi" #w "ELi" #r "ELb" #t "ELb" #p "EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfiiS9_SD_",{n,w,p}}
#define FOUR(n) MULTI(n,4,1,0,0),MULTI(n,4,1,0,1),MULTI(n,4,1,1,0),MULTI(n,4,1,1,1),MULTI(n,4,2,0,0),MULTI(n,4,2,1,0)
    static const struct {const char *name;MmvqSpec spec;} table[]={
        SINGLE(0),SINGLE(1),FOUR(2),FOUR(3),FOUR(4),FOUR(5),FOUR(6),FOUR(7),FOUR(8),
        MULTI(5,2,2,0,0),MULTI(6,2,2,0,0),MULTI(7,2,2,0,0),MULTI(8,2,2,0,0)
    };
#undef SINGLE
#undef MULTI
#undef FOUR
    for(unsigned i=0;i<sizeof(table)/sizeof(table[0]);i++)
        if(!strcmp(s,table[i].name))return table[i].spec;
    return none;
}
static int launch_mmvq(MmvqSpec spec,void **args,void *stream){
    typedef int(WINAPI *MmFn)(unsigned,unsigned,unsigned,void**,void*);
    MmFn run=DRIVER7(MmFn,arcMmvq80);
    int rc=run?run(spec.cols,spec.warps,spec.pair,args,stream):801;
    static int seen[9][2];
    if(!seen[spec.cols][spec.pair]++ && getenv("ARC07_GR_TRACE"))
        fprintf(stderr,"[arc07] MMVQ Q8_0 x Q8_1 tokens=%u pair=%u status=%d\n",spec.cols,spec.pair,rc);
    return rc;
}
