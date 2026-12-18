static int commit_launch(int op,unsigned gx,unsigned gy,unsigned gz,void **args,void *stream){
    uint64_t a[20]={0};
    if(op==35){
        if(unpack_gdn(a,args,"ppppip")||a[4]!=8192||a[1]<24576||a[1]>INT32_MAX||a[3]>INT32_MAX||
           !gr_valid(a[0],4*((gy-1)*a[1]+24576))||!gr_valid(a[2],4*((gy-1)*a[3]+8192))||!gr_valid(a[5],4))return 1;
        return submit_gdn(31,a,"ppppip",64,gy,stream);
    }
    if(op==36){
        if(unpack_gdn(a,args,"ppppipppiip")||a[4]!=8192||a[8]!=16||a[9]!=32||!gz||gz>64||
           a[1]<524288||a[1]>INT32_MAX||a[3]>INT32_MAX||a[7]>INT32_MAX||!gr_valid(a[10],4))return 801;
        for(int i=0;i<4;i++){
            unsigned k=i<2?i*2:i+3;
            if(!gr_valid(a[k],4*((gz-1)*a[i<2?i*2+1:7]+(i==0?524288:i==1?8192:32))))return 1;
        }
        for(unsigned j=0;j<gz;j++){
            uint64_t v[]={a[0]+4*j*a[1],a[2]+4*j*a[3],8192,a[5]+4*j*a[7],a[6]+4*j*a[7],0,0,0,0,16,32,12,a[10],12,0};
            int rc=submit_gdn(11,v,"ppippppfpiiipip",32,1,stream);
            if(rc)return rc;
        }
        return 0;
    }
    if(op==37){
        if(gx>16||!args[7]||unpack_gdn(a,args,"pppiiif")||unpack_gdn(a+7,args+8,"iffffffp"))return 1;
        if(!a[4]||a[4]>12||a[3]!=1||a[1]>INT32_MAX||a[12]||a[7]>131072)return 801;
        uint64_t layout[6][16];
        memcpy(layout,args[7],sizeof layout);
        for(unsigned j=0;j<gx;j++){
            if(layout[1][j]&&layout[1][j]!=layout[2][j]){
                int rc=cuMemcpyDtoDAsync_v2(layout[2][j],layout[1][j],384*4,stream);
                if(rc)return rc;
            }
            uint64_t v[]={a[0]+j*a[1]*4,a[2],a[3],a[4],a[5],layout[0][j],a[6],layout[2][j],layout[3][j],layout[4][j],layout[5][j],a[7],a[8],a[9],a[13],a[14]};
            if(arc_check_ptrs(v,"ppiiipfpppp")||(a[14]&&!gr_valid(a[14],4)))return 1;
            int rc=submit_gdn(26,v,"ppiiipfppppifffp",1,1,stream);
            if(rc)return rc;
        }
        return 0;
    }
    if(op==38){
        if(unpack_gdn(a,args,"ppppp")||!a[4]||a[4]>INT32_MAX||a[2]>INT32_MAX||!gr_valid(a[0],4*a[4])||!gr_valid(a[1],4*a[4])||!gr_valid(a[3],4))return 1;
        return submit_gdn(32,a,"ppppp",gx*2,1,stream);
    }
    return 801;
}
