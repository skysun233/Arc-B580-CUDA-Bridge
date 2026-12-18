static int gdn_match(const KernelRegistration *k){
    const char prefix[]="_ZN6strata7kernels50_GLOBAL__N__fb9fa129_17_verify_kernels_cu_c77f32b4";
    if(!k||!k->name||strncmp(k->name,prefix,sizeof(prefix)-1))return 0;
    const char *s=k->name+sizeof(prefix)-1;
#define AB_VARIANTS(t,b) {"19gdn_ab_multi_kernelILi" #t "ELb" #b "EEEvPKfPKtS6_S4_S4_PfS7_iiii",2+16*t}, \
    {"18gdn_conv_ab_kernelILi" #t "ELb" #b "EEEviPfPKfS5_S3_iifibS5_PKtS7_S5_S5_S3_S3_iii",3+16*t}
#define STEP(a,q) {"26gdn_step_norm_multi_kernelILb" #a "ELb" #q "EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",4+a*2+q}
    static const struct {const char *name;int code;} specs[]={
        {"24gdn_conv_l2_multi_kernelEPfPKfS4_S2_iifib",1},
        {"20gdn_ab_tiled8_kernelEPKfPKtS5_S3_S3_PfS6_iiii",2},
        AB_VARIANTS(1,1),AB_VARIANTS(2,1),AB_VARIANTS(3,1),AB_VARIANTS(4,1),
        AB_VARIANTS(5,1),AB_VARIANTS(6,1),AB_VARIANTS(8,0),
        STEP(0,0),STEP(0,1),STEP(1,0),STEP(1,1)
    };
#undef AB_VARIANTS
#undef STEP
    for(unsigned i=0;i<sizeof(specs)/sizeof(specs[0]);i++)
        if(!strcmp(s,specs[i].name))return specs[i].code;
    return 0;
}
static int gdn_launch(int op,Dim7 grid,void **args,void *stream){
    typedef int(WINAPI *GdnFn)(int,unsigned,void**,void*);
    GdnFn run=DRIVER7(GdnFn,arcGdnQ4);
    int rc=run?run(op,grid.y,args,stream):801;
    static unsigned seen[144];
    if(!seen[op]++ && getenv("ARC07_GR_TRACE"))
        fprintf(stderr,"[arc07] GDN stage=%d variant=%d status=%d\n",op%16,op/16,rc);
    return rc;
}
