static int router_match(const KernelRegistration *k){
    if(!k||!k->name)return -1;
#define BF "_ZN6strata7kernels47_GLOBAL__N__a0fe9e85_14_native_bf16_cu_c122162e"
#define BF_MULTI(i,b) {BF "26bf16_f32_mmvf_multi_kernelILi256ELi" #i "ELb" #b "ELb0EEEvPKfxPKtPfxiii",i}
#define TOP "_ZN6strata7kernels48_GLOBAL__N__95207ea6_15_router_top10_cu_731ba723"
#define RTOP "_ZN6strata7kernels49_GLOBAL__N__9811e63f_16_native_router_cu_9ae99bdc"
    static const struct {const char *s;int code;} names[]={
        {BF "20bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfii",0},
        BF_MULTI(1,1),BF_MULTI(2,1),BF_MULTI(3,1),BF_MULTI(4,1),BF_MULTI(5,1),BF_MULTI(6,1),BF_MULTI(8,0),
        {TOP "19router_top10_kernelEPKfiiiPiPf",10},
        {TOP "24router_top10_fast_kernelILb0EEEvPKfiiiPiPf",10},
        {TOP "24router_top10_fast_kernelILb1EEEvPKfiiiPiPf",10},
        {RTOP "10route_topkILi256ELi8EEEvPKfPiPfi",11},
        {RTOP "17route_topk_logitsILi256ELi8EEEvPKfPiPfi",12}
    };
#undef BF
#undef BF_MULTI
#undef TOP
#undef RTOP
    for(unsigned i=0;i<sizeof(names)/sizeof(*names);i++)
        if(!strcmp(k->name,names[i].s))return names[i].code;
    return -1;
}
static int router_launch(int op,Dim7 grid,void **args,void *stream){
    typedef int(WINAPI *RouteFn)(unsigned,unsigned,void**,void*);
    RouteFn run=DRIVER7(RouteFn,arcRouterQ4);
    int rc=run?run(op,grid.x,args,stream):801;
    static int seen[13];
    if(!seen[op]++&&getenv("ARC07_GR_TRACE"))
        fprintf(stderr,"[arc07] router op=%d status=%d\n",op,rc);
    return rc;
}
