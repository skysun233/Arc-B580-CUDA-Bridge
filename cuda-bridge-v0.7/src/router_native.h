EXPORT arcRouterQ4(unsigned code,uint32_t rows,void **args,void *stream){
    if(!g_context)return CUDA_ERROR_INVALID_CONTEXT;
    if(!args||!rows||rows>65536)return 1;
    uint64_t in[8]={0},a[6]={0};
    if(code<=8){
        if(unpack_gdn(in,args,code?"pppppiii":"pppii"))return 1;
        uint64_t n=code?in[6]:1,width=code?in[5]:in[3];
        uint64_t ldx=code?in[1]:width,ldy=code?in[4]:rows;
        if(!n||n>8||(code&&code<8&&code!=n)||width!=2048||ldx<width||ldy<rows||ldx>1048576||ldy>1048576)return 801;
        a[0]=in[0];a[1]=in[code?2:1];a[2]=in[code?3:2];
        a[3]=width;a[4]=ldx;a[5]=ldy;
        if(!gr_valid(a[0],((n-1)*ldx+width)*4)||!gr_valid(a[1],rows*width*2)||!gr_valid(a[2],((n-1)*ldy+rows)*4))return 1;
        return submit_gdn(12,a,"pppiii",rows,(unsigned)n,stream);
    }
    if(code<10||code>12)return 801;
    if(unpack_gdn(in,args,code==10?"piiipp":"pppi"))return 1;
    if(code==10&&(in[2]!=256||in[3]!=8))return 801;
    uint64_t n=in[code==10?1:3];
    a[0]=in[0];a[1]=in[code==10?4:1];a[2]=in[code==10?5:2];a[3]=code==12;
    if(!n||n>64||!gr_valid(a[0],n*256*4)||!gr_valid(a[1],n*8*4)||!gr_valid(a[2],n*8*4))return 1;
    return submit_gdn(13,a,"pppi",(unsigned)n,1,stream);
}
