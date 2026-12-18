EXPORT arcExpertQ4(int op,unsigned gx,unsigned gy,unsigned gz,void **args,void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    if(!args||!gx||!gy||gy>65536)return 1;
    uint64_t a[10]={0};
    if(op>=35)return commit_launch(op,gx,gy,gz,args,stream);
    if(op>=28)return qsa_launch(op,gx,gy,gz,args,stream);
    if(op>=19)return post_launch(op,gx,gy,args,stream);
    if(op>=9)return moe_launch(op,gx,gy,args,stream);
    if(op==6||op==8){
        if(unpack_gdn(a,args,op==6?"pi":"pippi"))return 1;
        if(op==8&&(!a[4]||a[4]>INT32_MAX||!is_pinned_host_ptr((void*)a[3],4*a[4])))return 1;
        int rc=arc_wait_capture(stream,a[0],(uint32_t)a[1]);
        if(op==6||rc)return rc;
        return cuMemcpyHtoDAsync_v2(a[2],(void*)a[3],4*a[4],stream);
    }
    if(op==7){
        if(unpack_gdn(a,args,"ppp")||!a[2]||a[2]>INT32_MAX)return 1;
        if(find_dev_range(a[1],16*a[2])>=0)return cuMemcpyDtoDAsync_v2(a[0],a[1],16*a[2],stream);
        if(!is_pinned_host_ptr((void*)a[1],16*a[2]))return 1;
        return cuMemcpyHtoDAsync_v2(a[0],(void*)a[1],16*a[2],stream);
    }
    if(op==0){
        const char *types="pppiiipppi";
        if(unpack_gdn(a,args,types))return 1;
        if(a[3]!=256||a[5]>1024||!a[5]||a[5]%8||a[4]!=a[5]*256)return 801;
        if(!gr_valid(a[0],a[4]*4)||!gr_valid(a[1],a[5]*4)||(a[2]&&!gr_valid(a[2],a[3]*4)))return 1;
        if(!gr_valid(a[6],a[4]*4)||!gr_valid(a[7],a[5]*4)||!gr_valid(a[8],4))return 1;
        return submit_gdn(14,a,types,1,1,stream);
    }
    if(op<1||op>5)return 801;
    if(unpack_gdn(a,args,op<3?"pppi":op==5?"ppp":"ppi"))return 1;
    uint64_t n=op<3?a[3]:op==4?a[2]*4:a[2];
    if(!n||n>INT32_MAX||n%32)return 801;
    if(op==3||op==4){
        if(!gr_valid(a[0],4*n*gy)||!gr_valid(a[1],4ull*gy))return 1;
        a[2]=0;a[3]=2;
    }else{
        if(gy!=1||!gr_valid(a[0],4*n))return 1;
        if(op==5){a[2]=a[1];a[1]=0;a[3]=3;}
        else{
            if(!gr_valid(a[1],4*n))return 1;
            a[3]=op-1;
        }
        if(!gr_valid(a[2],op==2?4*n:n/32*36))return 1;
    }
    return submit_gdn(15,a,"pppi",(unsigned)(n/32),gy,stream);
}
