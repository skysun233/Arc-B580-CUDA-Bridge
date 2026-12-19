/* Decode the scalar CUDA kernel parameters using the stock Win64 PTX widths. */
static int unpack_gdn(uint64_t *a,void **args,const char *types){
    for(int i=0;types[i];i++){
        if(!args[i])return 1;
        memcpy(a+i,args[i],types[i]=='p'?8:types[i]=='b'?1:4);
    }
    return 0;
}
static int submit_gdn(int stage,uint64_t *a,const char *types,unsigned x,unsigned y,void *stream){
    int ok=0,ordered=0,capturing=0;
    GraphCmdList *cap=NULL;
    ze_command_list_handle_t cmd=resolve_stream_ex(stream,&ok,&ordered,&capturing,&cap);
    if(!ok)return 1;
    int rc=prepare_gr();if(rc)return rc;
    if(!capturing&&(rc=sync_graph_queue_if_dirty()))return rc;
    ze_kernel_handle_t k=gr_kernel[stage];
    for(unsigned j=0;types[j];j++){
        const void *value=types[j]=='v'?(const void *)(uintptr_t)a[j]:(const void *)(a+j);
        ze_result_t r=g_ze.zeKernelSetArgumentValue(k,j,types[j]=='v'?64:types[j]=='p'?8:4,value);
        if(r)return map_ze_result(r);
    }
    ze_group_count_t grid={x,y,1};
    ze_result_t r=arc_issue(cap,cmd,k,&grid);
    if(!r&&cap)post_append_capture_step(cap);
    else if(!r&&!ordered)r=g_ze.zeCommandListAppendBarrier(cmd,NULL,0,NULL);
    return map_ze_result(r);
}
EXPORT arcGdnQ4(int code,unsigned gy,void **args,void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    if(!args||!gy||gy>64||code<1||code>131)return 1;
    unsigned op=code%16,variant=code/16;
    uint64_t conv[9]={0},ab[10]={0},a[15]={0};
    if(op>=4&&op<=7){
        const char *types="ppippppfpiiipip";
        if(unpack_gdn(a,args,types)||!args[15])return 1;
        int groups=0;memcpy(&groups,(const char*)args[15]+192,4);
        if(groups||gy!=1)return 801;
        uint64_t c=a[2],hk=a[9],hv=a[10],n=a[11],begin=a[13];
        if(hk!=16||hv!=32||c!=8192||!n||n>64||begin>n)return 801;
        if(op>=6&&(begin||a[12]))return 1;
        if(!gr_valid(a[0],128*128*hv*4)||!gr_valid(a[1],c*n*4)||!gr_valid(a[3],hv*n*4)||!gr_valid(a[4],hv*n*4))return 1;
        if(a[12]&&!gr_valid(a[12],4))return 1;
        if(begin<n&&(!gr_valid(a[5],128*hv*n*4)||!gr_valid(a[6],128*4)||!gr_valid(a[8],128*hv*n*4)))return 1;
        if(!(op&1))a[14]=0;
        else if(!gr_valid(a[14],(n-begin)*hv*4*36))return 1;
        return submit_gdn(11,a,types,(unsigned)hv,1,stream);
    }
    if(op<1||op>3)return 801;
    if(op&1){
        if(unpack_gdn(conv,args+(op==3),"ppppiifib"))return 1;
        uint64_t c=conv[4],end=conv[7]+gy;
        if(c!=8192||conv[5]!=32||end>64||(conv[8]&&end!=1))return 801;
        if(!gr_valid(conv[0],c*12)||!gr_valid(conv[1],c*end*4)||!gr_valid(conv[2],c*16)||!gr_valid(conv[3],c*end*4))return 1;
    }
    if(op&2){
        if(unpack_gdn(ab,args+(op==3?10:0),"pppppppiii"))return 1;
        uint64_t w=ab[7],hv=ab[8],n=ab[9];
        if(w!=2048||hv!=32||n<1||n>64||(variant&&((variant!=8&&variant!=n)||n>variant))||(op==3&&n!=gy))return 801;
        if(!gr_valid(ab[0],w*n*4)||!gr_valid(ab[1],w*hv*2)||!gr_valid(ab[2],w*hv*2))return 1;
        if(!gr_valid(ab[3],hv*4)||!gr_valid(ab[4],hv*4)||!gr_valid(ab[5],n*hv*4)||!gr_valid(ab[6],n*hv*4))return 1;
    }
    int rc=0;
    if(op&1)rc=submit_gdn(9,conv,"ppppiifii",64,gy,stream);
    if(!rc&&(op&2))rc=submit_gdn(10,ab,"pppppppii",64,(unsigned)ab[9],stream);
    return rc;
}
