static size_t arc_remaining(uint64_t p);
static int pf_opt(uint64_t addr,uint64_t bytes){return !addr||gr_valid(addr,bytes);}
EXPORT arcPrefill(int op,unsigned gx,unsigned gy,void **args,void *stream){
    static const char *const params[]={"pp","ppp","ppippppi","ppppppppp","ppp","pppp","ppp","pppp","ppp","pppiii","ppppp","ppp","ppp","ppp","ppp","ppp","ppp","pppppp","ppppp","pi","pppppp","ppippp","ppppppipppp","pppppi","ppp","ppppp","pppppp","pppppppi","pppp","pppp","pppp","pppppppp","pppp","pppppippppi","ppi","ppp","ppip","pppppppp","pppppppp","ppp","pppi","pppppi","ppi","ppppppppipiiiiiip","ppppppppppp","ppppp","pppppp","ppppp"};
    if(!g_context||!args||!gx||!gy||op<0||op>=(int)(sizeof(params)/sizeof(*params)))return 1;
    uint64_t a[20]={0};
    const char *types=params[op];
    if(unpack_gdn(a,args,types))return 1;
    if(op==47){
        if(!a[3]||a[3]>1048576||!a[4]||a[4]>8192||a[3]*a[4]>INT32_MAX||!gr_valid(a[0],a[4]*2)||!gr_valid(a[1],a[3]*4)||!gr_valid(a[2],a[3]*a[4]*2))return 1;
        a[5]=arc_remaining(a[0])/(a[4]*2);
        return submit_gdn(57,a,"pppppp",(a[3]*a[4]+127)/128,1,stream);
    }
    if(op==46){
        uint64_t mb=a[4];
        if(gy>8192||mb<2||mb>32770||!gr_valid(a[0],512)||!gr_valid(a[1],512)||!gr_valid(a[2],gy*2048ull)||!gr_valid(a[3],gy*16ull)||!gr_valid(a[5],gy*mb*4))return 1;
        a[6]=a[5];a[5]=mb;a[4]=0;
        return submit_gdn(27,a,"ppppiip",gx>256?256:gx,gy,stream);
    }
    if(op==43){
        uint64_t h=a[6],d=a[7];
        if(!h||h>16||gx%h||gx/h>8192||(d!=128&&d!=256)||a[14]||a[9]+gx/h>131072||a[9]>131072)return 801;
        uint64_t n=gx/h;
        if(a[2]<d||a[2]>512||a[1]<h*a[2]||a[1]>8192||a[4]<h*d||a[4]>8192)return 1;
        if(!gr_valid(a[0],((n-1)*a[1]+(h-1)*a[2]+d)*4)||!gr_valid(a[3],((n-1)*a[4]+h*d)*4)||!gr_valid(a[5],4*d)||!pf_opt(a[16],12*(a[9]+n)))return 1;
        a[12]=a[15];a[13]=a[16];
        return submit_gdn(55,a,"piipipiiiiiiip",gx,1,stream);
    }
    if(op==44){
        if(!args[11]||!args[12]||!args[13]||*(uint8_t*)args[13]||gx>8192||a[2]>131072-gx||a[4]!=4||gy!=2||a[5]||a[6])return 801;
        uint64_t host[16];
        memcpy(host,args[11],64);memcpy(host+8,args[12],64);
        for(int j=0;j<16;j++)if(host[j])return 801;
        uint64_t p[]={a[7],a[8],a[9],a[10],a[3],0,a[0],a[1],4,a[2],512};
        if(arc_check_ptrs(p,"pppppipp"))return 1;
        return submit_gdn(25,p,"ppppppppiii",8,gx,stream);
    }
    if(op==45){
        if(!a[3]||a[3]>(1u<<27)||a[3]%4096||a[4]<4096||a[4]>65536||!gr_valid(a[0],4*a[3])||!gr_valid(a[1],8*a[3])||!gr_valid(a[2],2*((a[3]/4096-1)*a[4]+4096)))return 1;
        return submit_gdn(56,a,types,a[3]/128,1,stream);
    }
    if(op==39){
        if(gx%4||gx>524288||!gr_valid(a[0],8192ull*gx)||!gr_valid(a[1],32768)||!gr_valid(a[2],8192ull*gx))return 1;
        float eps=1e-6f;a[3]=2048;memcpy(a+4,&eps,4);
        return submit_gdn(22,a,"pppifi",4,gx/4,stream);
    }
    if(op>=40){
        uint64_t n=a[op==40?3:op==41?5:2];
        if(!n||n>65535)return 1;
        if(op==40){
            if(!gr_valid(a[0],8192*n)||!gr_valid(a[1],16*n)||!gr_valid(a[2],32768*n))return 1;
            a[3]=0;
        }else{
            if(!gr_valid(a[0],9*32768)||!gr_valid(a[1],n*32768))return 1;
            if(op==41&&(!gr_valid(a[2],65536)||!gr_valid(a[3],32768*n)||!gr_valid(a[4],32768*n)))return 1;
            if(op==42)a[2]=0;
        }
        a[5]=n;a[6]=op;
        return submit_gdn(54,a,"pppppii",64,op==42?1:n,stream);
    }
    if(op==33){
        uint64_t n=gx/4;
        if(gx%4||gx>524288||a[3]<4||a[3]>8192||!gr_valid(a[1],n*8192)||!gr_valid(a[2],((n-1)*a[3]+4)*4))return 1;
        uint64_t r[]={a[0],a[1],a[2],a[3]};
        memmove(a+1,a+4,7*sizeof(*a));
        if(a[6]<8192||a[6]>32767||a[7]>1||!gr_valid(a[0],32768*n))return 1;
        if(!gr_valid(a[1],32768)||!gr_valid(a[3],4ull*gx)||!gr_valid(a[4],((n-1)*a[6]+8192)*2)||!pf_opt(a[5],((n-1)*a[6]+8192)*2))return 1;
        int rc=submit_gdn(42,r,"pppp",n*64,1,stream);
        if(rc)return rc;
        op=2;types=params[2];
    }
    if(op==34){
        if(!a[2]||a[2]>128||!gr_valid(a[1],a[2]*4))return 1;
        uint32_t data[128]={0};
        memcpy(data,args[0],4*a[2]);
        uint64_t rec[10];
        for(int j=0;j<8;j++)rec[j]=(uintptr_t)(data+16*j);
        rec[8]=a[1];rec[9]=a[2];
        return submit_gdn(59,rec,"vvvvvvvvpi",1,1,stream);
    }
    if(op==35){
        if(!a[2]||a[2]>(1u<<29)||a[2]%32||!gr_valid(a[0],a[2]*4)||!gr_valid(a[1],a[2]/32*36))return 1;
        return submit_gdn(50,a,"pp",a[2]/32,1,stream);
    }
    if(op==36){
        if(!a[2]||a[2]>256||!gr_valid(a[0],8)||!gr_valid(a[1],4)||!gr_valid(a[3],8))return 1;
        return submit_gdn(51,a,types,1,1,stream);
    }
    if(op==37||op==38){
        if(!args[8])return 1;
        ArcExpertLayout l;memcpy(&l,args[8],sizeof(l));
        int down=op==38;
        if(l.width!=2048||l.ff!=512||l.had||l.nib||l.tail||
           !((l.gu==23&&l.d==12&&l.gu_stride==1088&&l.d_stride==288)||
             (l.gu==13&&l.d==13&&l.gu_stride==1408&&l.d_stride==352))||
           l.up_off!=512*l.gu_stride||l.down_off!=2*l.up_off||l.bytes<l.down_off+2048*l.d_stride)return 801;
        uint64_t p[]={a[0],a[1],a[2],a[4],a[5],down?a[7]:a[6],down?l.d:l.gu,down?l.d_stride:l.gu_stride,down?l.down_off:l.up_off};
        for(int j=0;j<6;j++)if(!gr_valid(p[j],j==0?8:4))return 1;
        if(!getenv("ARC07_PF_SCALAR")&&!getenv("ARC07_PF_NO_DPAS"))
            return submit_gdn(down?64:63,p,"ppppppiip",down?16:64,gx>256?256:gx,stream);
        if(!getenv("ARC07_PF_SCALAR"))
            return submit_gdn(down?61:60,p,"ppppppiip",down?256:128,gx>256?256:gx,stream);
        return submit_gdn(down?53:52,p,"ppppppiip",down?2048:16,gx>256?256:gx,stream);
    }
    if(op==26){
        if(!a[4]||a[4]>4096||!a[3]||a[3]>524288||a[3]*a[4]>(1u<<26)||a[1]<a[4]*34||a[1]>1048576||a[2]>524288)return 1;
        if(!gr_valid(a[0],(a[2]+a[3]-1)*a[1]+a[4]*34)||!gr_valid(a[5],a[3]*a[4]*64))return 1;
        return submit_gdn(47,a,types,(a[3]*a[4]+3)/4,1,stream);
    }
    if(op==27){
        if(a[7]||a[6]!=a[4])return 801;
        uint64_t tmp=a[3];a[3]=a[5];a[5]=tmp;op=9;types=params[9];
    }
    if(op==28){
        uint64_t n=a[3];
        if(!n||n>131072||!gr_valid(a[0],1024*n)||!gr_valid(a[1],32*n)||!gr_valid(a[2],32*n))return 1;
        a[3]=0;
        return submit_gdn(13,a,"pppi",n,1,stream);
    }
    if(op==29||op==30){
        if(!a[3]||a[3]>(1u<<28))return 1;
        if(op==30)a[3]*=4;
        if(!gr_valid(a[0],4*a[3])||!gr_valid(a[1],4*a[3])||!gr_valid(a[2],2*a[3]))return 1;
        return submit_gdn(48,a,types,(a[3]+127)/128,1,stream);
    }
    if(op==31||op==32){
        if(op==32){memmove(a+3,a,4*sizeof(*a));memset(a,0,3*sizeof(*a));}
        uint64_t n=a[6];
        if(!n||n>131072||!gr_valid(a[3],8192*n)||!gr_valid(a[4],n*4)||!gr_valid(a[5],8192*n))return 1;
        if(op==31&&(!gr_valid(a[0],65536*n)||!gr_valid(a[1],32*n)||!gr_valid(a[2],32*n)||!pf_opt(a[7],32*n)))return 1;
        return submit_gdn(49,a,params[31],n*16,1,stream);
    }
    if(op==16){
        if(!a[2]||a[2]>(1u<<25)||!gr_valid(a[0],a[2]*34)||!gr_valid(a[1],a[2]*64))return 1;
        uint64_t p[]={a[0],a[1],0,a[2]*32,16};
        return submit_gdn(39,p,"ppppi",(p[3]+127)/128,1,stream);
    }
    if(op==17){
        uint64_t n=a[5];
        if(!n||n>65535||!gr_valid(a[0],n*256)||!gr_valid(a[1],128)||!gr_valid(a[2],128)||!gr_valid(a[3],n*128)||!gr_valid(a[4],n*128))return 1;
        return submit_gdn(43,a,types,(n+3)/4,1,stream);
    }
    if(op==18||(op>=23&&op<=25)){
        uint64_t n=op==24?a[2]:a[4];
        if(!n||n>65535||!gr_valid(a[0],8192*12)||!gr_valid(a[1],n*32768))return 1;
        if(op!=24){
            if(!gr_valid(a[2],32768*4)||!gr_valid(a[3],32768*n))return 1;
            uint64_t p[]={a[0],a[1],a[2],a[3],8192,op==23?32:0,a[5],0,0};
            int rc=submit_gdn(9,p,"ppppiiiii",64,n,stream);
            if(rc||op!=18)return rc;
        }
        uint64_t h[]={a[0],a[1],n};
        return submit_gdn(44,h,"ppp",64,1,stream);
    }
    if(op==19){
        if(gx!=32||gy>65535||!gr_valid(a[0],32768ull*gy))return 1;
        return submit_gdn(45,a,types,32,gy,stream);
    }
    if(op==20||op==22){
        uint64_t n=op==20?a[5]:a[9],y=op==20?a[4]:a[7];
        if(!n||n>65535||!gr_valid(a[0],4096*128*4)||!gr_valid(a[1],n*32768)||!gr_valid(a[2],n*128)||!gr_valid(a[3],n*128)||!gr_valid(y,n*16384))return 1;
        uint64_t p[]={a[0],a[1],8192,a[2],a[3],0,0,0,y,16,32,n,0,0,0};
        if(op==22&&(!gr_valid(a[4],n*16384)||!gr_valid(a[5],512)||a[10]<4096||a[10]>65536||!gr_valid(a[8],((n-1)*a[10]+4096)*2)))return 1;
        int rc;
        if(!getenv("ARC07_PF_SERIAL_REC")){
            uint64_t r[]={a[0],a[1],a[2],a[3],y,n};
            rc=submit_gdn(62,r,"pppppp",512,1,stream);
        }else rc=submit_gdn(11,p,"ppippppipiiipip",32,1,stream);
        if(op==20||rc)return rc;
        uint64_t q[]={a[4],a[5],a[6],a[7],a[8],a[10]};
        return submit_gdn(46,q,"ppippp",32,n,stream);
    }
    if(op==21){
        if((gy!=32&&gy!=8)||gx>65535||!gr_valid(a[0],16384ull*gx)||!gr_valid(a[1],512)||!gr_valid(a[3],16384ull*gx)||a[5]<4096||a[5]>65536||!gr_valid(a[4],((gx-1)*a[5]+4096)*2))return 1;
        return submit_gdn(46,a,types,32,gx,stream);
    }
    if(op==0){
        if(!a[1]||a[1]>1u<<27||!gr_valid(a[0],a[1]*4))return 1;
        return submit_gdn(36,a,types,(a[1]+127)/128,1,stream);
    }
    if(op==1){
        uint64_t n=a[2];
        if(!n||n>131072||!gr_valid(a[0],n*8192)||!gr_valid(a[1],n*32768))return 1;
        return submit_gdn(5,a,"pp",n*64,1,stream);
    }
    if(op==2){
        if(gx%4||gx>524288||a[6]<8192||a[6]>32767||a[7]>1)return 801;
        uint64_t bytes=((gx/4-1)*a[6]+8192)*2;
        if(!gr_valid(a[0],8192ull*gx)||!gr_valid(a[1],32768)||!gr_valid(a[3],4ull*gx)||!gr_valid(a[4],bytes)||!pf_opt(a[5],bytes))return 1;
        return submit_gdn(37,a,types,gx,1,stream);
    }
    if(op==3){
        uint64_t n=a[6];
        if(!n||n>131072||!gr_valid(a[0],n*32768)||!gr_valid(a[1],n*16)||!gr_valid(a[2],32768)||!gr_valid(a[3],n*32768))return 1;
        if(!pf_opt(a[4],n*8192)||!pf_opt(a[5],n*4096)||!pf_opt(a[7],n*4096)||!pf_opt(a[8],n*4096))return 1;
        return submit_gdn(38,a,types,n*16,1,stream);
    }
    if(op==8){
        if(!a[2]||a[2]>1u<<26||!gr_valid(a[0],a[2]*64)||!gr_valid(a[1],a[2]*36))return 1;
        return submit_gdn(40,a,"pp",a[2],1,stream);
    }
    if(op==9){
        uint64_t k=a[3],m=a[4],n=a[5];
        if(!k||k%32||k>65536||!m||m>524288||!n||n>131072)return 1;
        if(!gr_valid(a[0],m*(k/32)*34)||!gr_valid(a[1],n*(k/32)*36)||!gr_valid(a[2],m*n*4))return 1;
        a[3]/=32;
        return submit_gdn(41,a,types,(m+7)/8,(n+7)/8,stream);
    }
    if(op==10){
        uint64_t n=a[4];
        if(!n||n>131072||a[3]<4||a[3]>8192||!gr_valid(a[0],n*32768)||!gr_valid(a[1],n*8192)||!gr_valid(a[2],((n-1)*a[3]+4)*4))return 1;
        return submit_gdn(42,a,"pppp",n*64,1,stream);
    }
    int lo=op==5||op==7;
    uint64_t n=a[lo?3:2];
    if(!n||n>(1u<<29))return 1;
    if(op==4||op==15)n*=4;
    if(op==14||op==15){uint64_t dst=a[0];a[0]=a[1];a[1]=dst;}
    if(!gr_valid(a[0],n*((op>=11&&op<=13)?2:4))||!gr_valid(a[1],n*((op>=11&&op!=13)?4:2)))return 1;
    if(lo&&!pf_opt(a[2],n*2))return 1;
    if(!lo)a[2]=0;
    a[3]=n;a[4]=op;
    return submit_gdn(39,a,"ppppi",(n+127)/128,1,stream);
}
EXPORT arcXeGemm(const void *w,const void *x,void *y,int m,int n,int k,int lda,int ldb,int ldc,int bf,float alpha,float beta,void *stream){
    if(!g_context||m<16||m%16||n<1||k<16||k%16||lda<k||ldb<k||ldc<m)return 1;
    uint64_t nw=(uint64_t)(m-1)*lda+k,nx=(uint64_t)(n-1)*ldb+k,ny=(uint64_t)(n-1)*ldc+m;
    if(nw>INT32_MAX||nx>INT32_MAX||ny>INT32_MAX||!gr_valid((uintptr_t)w,nw*2)||!gr_valid((uintptr_t)x,nx*2)||!gr_valid((uintptr_t)y,ny*4))return 1;
    uint64_t a[]={(uintptr_t)w,(uintptr_t)x,(uintptr_t)y,m,n,k,lda,ldb,ldc,bf,0,0};
    memcpy(a+10,&alpha,4);memcpy(a+11,&beta,4);
    return submit_gdn(58,a,"pppiiiiiiiii",(m+63)/64,(n+31)/32,stream);
}
