/* Q8_0 matrix and Q8_1 activation columns. Validate both outputs before enqueue. */
EXPORT arcMmvq80(unsigned cols,unsigned warps,unsigned pair,void **args,void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    if(!args||cols<1||cols>8||(warps!=2&&warps!=4)||pair>1||(cols==1&&pair))return 1;
    uint64_t a[7]={0};
    for(unsigned i=0;i<(pair?7u:5u);i++){
        if(!args[i])return 1;
        memcpy(&a[i],args[i],i==3||i==4?4:8);
    }
    if(!a[3]||a[3]>INT32_MAX||a[3]%32||!a[4]||a[4]>INT32_MAX)return 1;
    uint32_t blocks=(uint32_t)(a[3]/32),rows=(uint32_t)a[4];
    if(!gr_valid(a[1],36ull*blocks*cols))return 1;
    uint64_t w[]={a[0],a[5]},y[]={a[2],a[6]};
    for(unsigned i=0;i<=pair;i++){
        if(!gr_valid(w[i],34ull*blocks*rows)||!gr_valid(y[i],4ull*rows*cols))return 1;
        if((w[i]&1)||(y[i]&3)||(a[1]&1))return 1;
    }
    int ok=0,ordered=0,capturing=0;
    GraphCmdList *cap=NULL;
    ze_command_list_handle_t cmd=resolve_stream_ex(stream,&ok,&ordered,&capturing,&cap);
    if(!ok)return 1;
    int rc=prepare_gr();if(rc)return rc;
    if(!capturing&&(rc=sync_graph_queue_if_dirty()))return rc;
    int xe=!getenv("ARC07_MMVQ_REFERENCE");
    int tile=xe&&cols>=4&&!getenv("ARC07_NO_TILE");
    unsigned slot=tile?41:xe?33:8;
    int compact=xe && gr_q8_vec && cols<=4 && !(rows%32) && !(blocks%4)
             && !(a[1]&3) && !(w[0]&3) && (!pair || !(w[1]&3));
    if(compact){
        slot=ARC_NATIVE_COUNT-8+(gr_q8_vec==16?0:4)+(cols-1);
        tile=1;
    }
    ze_kernel_handle_t k=gr_kernel[slot];
    ze_group_count_t grid={compact?rows/32:xe?(rows+7)/8:rows,tile?1:cols,1};
    for(unsigned i=0;i<=pair;i++){
        const void *values[]={&w[i],&a[1],&y[i],&blocks,&rows,tile?&cols:&warps};
        for(unsigned j=0;j<6;j++){
            ze_result_t r=g_ze.zeKernelSetArgumentValue(k,j,j<3?8:4,values[j]);
            if(r)return map_ze_result(r);
        }
        ze_result_t r=arc_issue(cap,cmd,k,&grid);
        if(!r&&cap)post_append_capture_step(cap);
        else if(!r&&!ordered)r=g_ze.zeCommandListAppendBarrier(cmd,NULL,0,NULL);
        if(r)return map_ze_result(r);
    }
    return 0;
}
