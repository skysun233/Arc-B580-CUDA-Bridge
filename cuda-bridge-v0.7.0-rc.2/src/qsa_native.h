static int arc_check_ptrs(const uint64_t *a,const char *types){
    for(int i=0;types[i];i++)if(types[i]=='p'&&!gr_valid(a[i],4))return 1;
    return 0;
}
static int qsa_launch(int op,unsigned gx,unsigned gy,unsigned gz,void **args,void *stream){
    uint64_t a[26]={0},v[18]={0};
    if(!gz||gz>(op==29?16:65535))return 801;
    if(op==28){
        if(unpack_gdn(a,args,"pippiifffffffpp")||!gx||gx>256||gy!=1||gz!=1)return 1;
        if((a[4]!=128&&a[4]!=256)||a[5]!=64||a[11]||a[1]<a[4]||a[1]>1024)return 801;
        if(!gr_valid(a[0],4*((gx-1)*a[1]+a[4]))||!gr_valid(a[2],4*a[4])||!gr_valid(a[3],4*a[4]*gx)||!gr_valid(a[13],4*gx)||(a[14]&&!gr_valid(a[14],4)))return 1;
        a[9]=a[12];a[10]=a[13];a[11]=a[14];
        return submit_gdn(24,a,"pippiiffffpp",gx,1,stream);
    }
    if(op==29){
        if(unpack_gdn(a,args,"ppppppppiii")||!args[11]||unpack_gdn(a+11,args+12,"iib"))return 1;
        uint64_t host[8];memcpy(host,args[11],64);
        for(int i=0;i<8;i++)if(host[i])return 801;
        if(a[8]!=2||a[9]!=256||a[10]!=4||a[13]||gx!=2||gy!=4||gz%2||a[11]!=4||a[12]!=512)return 801;
        if(arc_check_ptrs(a,"pppppppp"))return 1;
        a[8]=a[10];a[9]=a[11];a[10]=a[12];
        return submit_gdn(25,a,"ppppppppiii",8,gz/2,stream);
    }
    if(op==30){
        if(unpack_gdn(a,args,"ppiiipfppppiffffffp"))return 1;
        if((a[2]!=4&&!(a[2]==0&&a[3]==1))||!a[3]||a[3]>8||!a[11]||a[11]>131072||a[16])return 801;
        if(arc_check_ptrs(a,"ppiiipfpppp")||(a[18]&&!gr_valid(a[18],4)))return 1;
        a[14]=a[17];a[15]=a[18];
        return submit_gdn(26,a,"ppiiipfppppifffp",1,1,stream);
    }
    if(op==31){
        if(unpack_gdn(a,args,"ppppippb")||!args[8])return 1;
        if(!a[4]||a[4]>8192||a[5]<2||a[5]>32770)return 801;
        uint64_t rows[17];memcpy(rows,args[8],136);
        uint32_t own=(uint32_t)rows[16],n=(uint32_t)a[4];
        if(own&&(own!=n||n>8))return 801;
        for(unsigned j=0;j<n;j++){
            if(own){a[0]=rows[j];a[1]=rows[8+j];}
            a[4]=j;
            if(arc_check_ptrs(a,"ppppiip"))return 1;
            int rc=submit_gdn(27,a,"ppppiip",256,1,stream);
            if(rc)return rc;
        }
        return 0;
    }
    if(op==32){
        if(unpack_gdn(a,args,"ppppp")||arc_check_ptrs(a,"ppiip"))return 1;
        if(a[2]>32770||a[3]>2051||gx>8192)return 801;
        return submit_gdn(28,a,"ppiip",gx,1,stream);
    }
    if(op==33){
        if(!args[0]||!args[1]||unpack_gdn(a,args+2,"ppiifpppiip"))return 1;
        uint64_t pools[10];memcpy(pools,args[1],80);
        if((pools[9]&255)||a[2]!=2||a[3]!=4||a[8]!=gx||gy!=2||gx>33||a[9]>2051||a[10]>INT32_MAX)return 801;
        memcpy(v,args[0],8);
        for(int i=0;i<4;i++)v[i+1]=pools[i+2];
        v[5]=pools[8];v[6]=a[0];v[7]=a[1];
        for(int i=3;i<=10;i++)v[5+i]=a[i];
        if(arc_check_ptrs(v,"ppppppppifppp"))return 1;
        return submit_gdn(29,v,"ppppppppifpppiii",16*gx,gz,stream);
    }
    if(op==34){
        if(unpack_gdn(a,args,"pppipp")||arc_check_ptrs(a,"pppip"))return 1;
        if(gx!=16||!a[3]||a[3]>33||a[5]>INT32_MAX)return 801;
        return submit_gdn(30,a,"pppipi",gx,gy,stream);
    }
    return 801;
}
