typedef struct {
    int gu,d;
    uint64_t width,ff,gu_stride,d_stride,up_off,down_off,bytes,tail;
    uint32_t had;
    uint8_t nib,pad[3];
    uint64_t signs;
} ArcExpertLayout;
_Static_assert(sizeof(ArcExpertLayout)==88,"NativeExpertLayout ABI");
static int moe_launch(int op,unsigned gx,unsigned gy,void **args,void *stream){
    uint64_t a[12]={0};
    if(op==9||op==11||op==17||op==18){
        int down=op==11||op==18;
        if(unpack_gdn(a,args,"ppppp")||!args[5]||unpack_gdn(a+5,args+6,down?"p":"pp"))return 1;
        ArcExpertLayout l;
        memcpy(&l,args[5],sizeof l);
        if(l.width!=2048||l.ff!=512||l.had||l.nib||l.tail||l.gu!=(op>16?23:13)||l.d!=(op>16?12:13)||
           l.gu_stride!=(op>16?1088:1408)||l.d_stride!=(op>16?288:352)||l.up_off!=l.gu_stride*512||
           l.down_off!=l.up_off*2||l.bytes<l.down_off+l.d_stride*2048){
            if(getenv("ARC07_GR_TRACE"))fprintf(stderr,"[arc07] unsupported layout %d/%d width=%llu ff=%llu stride=%llu/%llu up=%llu down=%llu total=%llu had=%u nib=%u\n",
                l.gu,l.d,l.width,l.ff,l.gu_stride,l.d_stride,l.up_off,l.down_off,l.bytes,l.had,l.nib);
            return 801;
        }
        for(int i=0;i<(down?6:7);i++)if(!gr_valid(a[i],i==0?8:4))return 1;
        a[7]=down?l.d:l.gu;a[8]=down?l.d_stride:l.gu_stride;a[9]=l.down_off;
        int init=prepare_gr(); if(init)return init;
        return submit_gdn(16,a,"pppppppiii",(down?2048:1024)/(gr_xe_decode?gr_xe_decode:1),gy,stream);
    }
    if(op==10){
        if(unpack_gdn(a,args,"ppppip")||a[4]!=512||gx>4096)return 1;
        for(int i=0;i<6;i++)if(i!=4&&!gr_valid(a[i],4))return 1;
        return submit_gdn(17,a,"ppppip",gx*8,1,stream);
    }
    if(op==12||op==13){
        if(unpack_gdn(a,args,"ppppp")||!a[3]||a[3]>INT32_MAX||!gr_valid(a[0],8)||!gr_valid(a[1],4)||
           !gr_valid(a[2],a[3]*(op==12?16:1))||(a[4]&&!gr_valid(a[4],8)))return 1;
        a[5]=op==13;
        return submit_gdn(18,a,"pppppi",op==13?1:gx*2,1,stream);
    }
    if(op==14||op==15){
        if(op==14){
            if(unpack_gdn(a,args,"ppppppi")||a[2]!=512)return 1;
            if(a[5]){
                int rc=arc_wait_capture(stream,a[5],(uint32_t)a[6]);
                if(rc)return rc;
            }
            a[2]=a[3];a[3]=a[4];gy=gx;
        }else if(unpack_gdn(a,args,"ppppi")||a[4]!=2048)return 1;
        a[4]=op==15;
        if(!gr_valid(a[0],8192)||!gr_valid(a[1],8192)||!gr_valid(a[2],4)||!gr_valid(a[3],4))return 1;
        return submit_gdn(19,a,"ppppi",16,gy,stream);
    }
    if(op==16){
        if(unpack_gdn(a,args,"ppppp")||a[4]!=512)return 801;
        if(!gr_valid(a[0],65536ull*gy)||!gr_valid(a[1],32ull*gy)||(a[2]&&!gr_valid(a[2],8192ull*gy))||!gr_valid(a[3],8192ull*gy))return 1;
        return submit_gdn(20,a,"pppp",16,gy,stream);
    }
    return 801;
}
