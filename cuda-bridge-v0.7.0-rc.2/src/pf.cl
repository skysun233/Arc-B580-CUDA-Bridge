// CUDA Q4-lite prefill, width 2048 and four residual streams.
#define PF16(a) ((__global ushort*)(a))
inline ushort pf_bf(float x){
    uint u=as_uint(x);
    return (ushort)((u+0x7fffu+((u>>16)&1))>>16);
}
inline void pf_store(ulong p,ulong lo,uint i,float x){
    ushort b=pf_bf(x);
    PF16(p)[i]=b;
    if(lo)PF16(lo)[i]=pf_bf(x-as_float(((uint)b)<<16));
}
__kernel void pf_iota(ulong p,ulong n){
    uint i=get_global_id(0);
    if(i<n)((__global int*)p)[i]=i;
}
__kernel void pf_norm(ulong r,ulong w,float eps,ulong rs,ulong out,ulong low,ulong ld,uint img){
    uint row=get_group_id(0),t=get_local_id(0);
    __local float s[128];
    float acc=0;
    for(uint i=t;i<W;i+=128){float x=F(r)[row*W+i];acc=fma(x,x,acc);}
    s[t]=acc;tree(s,t,128);
    float z=rsqrt(s[0]/W+eps);
    if(!t)F(rs)[row]=z;
    for(uint i=t;i<W;i+=128){
        float x=F(r)[row*W+i]*z*F(w)[row%4*W+i];
        uint j=row/4*ld+row%4*W+i;
        pf_store(out,low,j,x);
        if(img)vstore_half_rte(clamp(as_float((uint)pf_bf(x)<<16),-65504.f,65504.f),j,(__global half*)out);
    }
}
__kernel void pf_mix(ulong r,ulong rs,ulong w,ulong gate,ulong out,ulong bf,ulong n,ulong hf,ulong low){
    uint i=get_global_id(0),b=i/W,k=i%W;
    float s=0;
    for(uint c=0;c<4;c++){
        uint j=b*D+c*W+k;
        s=fma(F(r)[j]*F(rs)[b*4+c]*F(w)[c*W+k],sig(F(gate)[j]),s);
    }
    s*=0.25f;
    if(out)F(out)[i]=s;
    if(bf)pf_store(bf,low,i,s);
    if(hf)vstore_half_rte(s,i,(__global half*)hf);
}
__kernel void pf_unary(ulong x,ulong y,ulong low,ulong n,uint op){
    uint i=get_global_id(0);
    if(i>=n)return;
    if(op==16){PF16(y)[i]=pf_bf(q80(x,i));return;}
    if(op==14||op==15){((__global uint*)y)[i]=((__global uint*)x)[i];return;}
    if(op==11){F(y)[i]=vload_half(i,(__global const half*)x);return;}
    if(op>=12){
        float s=as_float(((uint)U(x)[i])<<16);
        if(op==12)F(y)[i]=s;
        else vstore_half_rte(isfinite(s)?clamp(s,-65504.f,65504.f):s,i,(__global half*)y);
        return;
    }
    float s=F(x)[i];
    if(op==6)vstore_half_rte(s,i,(__global half*)y);
    else if(op==7)pf_store(y,low,i,s);
    else{
        // gr_silu and gr_silu4 average the four residual streams before SiLU.
        s*=0.25f;
        pf_store(y,low,i,s/(1+exp(-s)));
    }
}
__kernel void pf_quant(ulong x,ulong q){
    uint i=get_global_id(0),lane=get_local_id(0),b=i/32;
    float v=vload_half(i,(__global const half*)x);
    if(!isfinite(v))v=0;
    __local float mx[32],sum[32];
    mx[lane]=fabs(v);sum[lane]=v;
    for(uint step=16;step;step>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(lane<step){mx[lane]=fmax(mx[lane],mx[lane+step]);sum[lane]+=sum[lane+step];}
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Refine single precision division before tie-to-even quantization.
    float d=mx[0]/127.f;
    d=fma(fma(-d,127.f,mx[0]),1.f/127.f,d);
    float u=d>0?v/d:0.f;
    if(d>0)u=fma(fma(-u,d,v),1.f/d,u);
    __global char *dst=(__global char*)q+36*b;
    dst[4+lane]=convert_char_sat_rte(clamp(u,-127.f,127.f));
    if(!lane){
        vstore_half_rte(d,0,(__global half*)dst);
        vstore_half_rte(sum[0],1,(__global half*)dst);
    }
}
// A subgroup owns one output row and eight token columns. Read each
// weight vector once, then reuse it across all live columns in the tile.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_mmq(ulong weights,ulong input,ulong output,uint blocks,uint rows,uint tokens){
    uint lane=get_sub_group_local_id(),row=get_group_id(0)*8+get_sub_group_id();
    uint col=get_group_id(1)*8,off=lane%4*8;
    if(row>=rows)return;
    __global const char* w=(__global const char*)weights+(ulong)row*blocks*34;
    __global const char* x=(__global const char*)input+(ulong)col*blocks*36;
    float acc[8]={0};
    for(uint b=lane/4;b<blocks;b+=4){
        __global const char *p=w+b*34;
        char8 a=vload8(0,p+2+off);
        float dw=vload_half(0,(__global const half*)p);
        #pragma unroll
        for(uint c=0;c<8;c++)if(col+c<tokens){
            __global const char *q=x+(c*blocks+b)*36;
            int d=arc_dot8(a,vload8(0,q+4+off));
            acc[c]=fma(dw*vload_half(0,(__global const half*)q),(float)d,acc[c]);
        }
    }
    #pragma unroll
    for(uint c=0;c<8;c++)if(col+c<tokens){
        float z=acc[c];
        for(uint s=8;s;s>>=1)z+=intel_sub_group_shuffle_xor(z,s);
        if(!lane)F(output)[(ulong)(col+c)*rows+row]=z;
    }
}
__kernel void pf_write(ulong r,ulong bo,ulong inj,ulong ld){
    uint i=get_global_id(0),b=i/D;
    F(r)[i]=fma(F(bo)[b*W+i%W],2*sig(F(inj)[b*ld+i/W%4]*0.25f),F(r)[i]);
}
__kernel void pf_gates(ulong ab,ulong dt,ulong rate,ulong gate,ulong beta,ulong n){
    uint i=get_global_id(0);
    if(i>=n*32)return;
    uint j=i/32*64+i%32;
    float x=F(ab)[j]+F(dt)[i%32];
    F(gate)[i]=(x>20?x:log1p(exp(x)))*F(rate)[i%32];
    F(beta)[i]=sig(F(ab)[j+32]);
}
__kernel void pf_hist(ulong hist,ulong x,ulong n){
    uint i=get_global_id(0);
    for(uint j=0;j<3;j++){
        uint t=n+j;
        F(hist)[i*3+j]=t<3?F(hist)[i*3+t]:F(x)[(t-3)*8192+i];
    }
}
__kernel void pf_l2(ulong h,float eps){
    uint i=get_group_id(1)*8192+get_global_id(0),t=get_local_id(0);
    __local float d[128];
    float x=F(h)[i];d[t]=x*x;tree(d,t,128);
    F(h)[i]=x*rsqrt(d[0]+eps);
}
__kernel void pf_out(ulong z,ulong gamma,float eps,ulong y,ulong out,ulong ld){
    uint t=get_local_id(0),k=get_group_id(1),i=k*4096+get_global_id(0);
    __local float d[128];
    float x=F(y)[i];d[t]=x*x;tree(d,t,128);
    x*=rsqrt(d[0]/128+eps);
    vstore_half_rte(x*F(gamma)[t]*sig(F(z)[i]),k*ld+get_global_id(0),(__global half*)out);
}
__kernel void pf_dq(ulong w,ulong stride,ulong start,ulong rows,ulong groups,ulong dst){
    uint i=get_global_id(0),k=groups*32;
    if(i<rows*k)vstore_half_rte(q80(w+(start+i/k)*stride,i%k),i,(__global half*)dst);
}
__kernel void pf_swiglu(ulong a,ulong b,ulong y,ulong n){
    uint i=get_global_id(0);
    if(i<n){
        float x=F(a)[i];
        vstore_half_rte(clamp(x/(1+exp(-x))*F(b)[i],-65504.f,65504.f),i,(__global half*)y);
    }
}
__kernel void pf_combine(ulong dm,ulong slot,ulong w,ulong sh,ulong sg,ulong bo,ulong n,ulong sd){
    uint i=get_global_id(0),t=i/W;
    float x=0;
    if(dm)for(uint j=0;j<8;j++){
        uint k=t*8+j,r=ARCI(slot)[k];
        float v=r<n*8?F(dm)[r*W+i%W]*(sd?F(sd)[r]:1.f):NAN;
        x=fma(F(w)[k],v,x);
    }
    F(bo)[i]=x+F(sh)[i]*sig(F(sg)[t]);
}

inline void pf_i8pack(float x,ulong dst,uint i,__local float *m){
    uint lane=i%32;
    m[lane]=fabs(x);
    for(uint j=16;j;j>>=1){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(lane<j)m[lane]=fmax(m[lane],m[lane+j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float a=m[0],inv=a>0?127.f/a:0;
    ulong p=dst+(i/32)*36;
    ((__global char*)p)[4+lane]=convert_char_sat(round(x*inv));
    if(!lane)F(p)[0]=a>0?1.f/inv:0;
}
__kernel void pf_i8quant(ulong x,ulong dst){
    uint i=get_global_id(0);
    __local float m[32];
    pf_i8pack(F(x)[i],dst,i,m);
}
__kernel void pf_tiles(ulong starts,ulong count,uint bm,ulong dest){
    if(get_global_id(0))return;
    int j=0,ng=*ARCI(count);
    for(int g=0;g<ng;g++){
        ARCI(dest)[g]=j;
        j+=(ARCI(starts)[g+1]-ARCI(starts)[g]+bm-1)/bm;
    }
    ARCI(dest)[ng]=j;
}
#define PF_GROUP ulong blobs,ulong starts,ulong count,ulong idx,ulong act,ulong dst,uint type,uint stride,ulong offset
__kernel void pf_gu(PF_GROUP){
    uint t=get_local_id(0),row=get_group_id(0)*32+t%32;
    __local float a[128],b[128],mx[32];
    for(int g=get_group_id(1);g<*ARCI(count);g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+row*stride;
        for(int e=ARCI(starts)[g];e<ARCI(starts)[g+1];e++){
            __global const char *x=(__global const char*)act+ARCI(idx)[e]*2304;
            a[t]=moe_dot_scaled(w,x,type,8,t/32,4,1);
            b[t]=moe_dot_scaled(w+offset,x,type,8,t/32,4,1);
            barrier(CLK_LOCAL_MEM_FENCE);
            float z=0;
            if(t<32){
                float v=a[t]+a[t+32]+a[t+64]+a[t+96];
                z=v*sig(v)*(b[t]+b[t+32]+b[t+64]+b[t+96]);
            }
            // All work-items reach the same barriers. Only the first 32 write.
            if(t<32)mx[t]=fabs(z);
            for(uint j=16;j;j>>=1){
                barrier(CLK_LOCAL_MEM_FENCE);
                if(t<j)mx[t]=fmax(mx[t],mx[t+j]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if(t<32){
                float inv=mx[0]>0?127.f/mx[0]:0;
                ulong p=dst+(e*16+get_group_id(0))*36;
                ((__global char*)p)[4+t]=convert_char_sat(round(z*inv));
                if(!t)F(p)[0]=mx[0]>0?1.f/inv:0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
__kernel void pf_down(PF_GROUP){
    uint t=get_local_id(0),row=get_group_id(0);
    __local float s[32];
    for(int g=get_group_id(1);g<*ARCI(count);g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+offset+row*stride;
        for(int e=ARCI(starts)[g];e<ARCI(starts)[g+1];e++){
            __global const char* x=(__global const char*)act+e*576;
            s[t]=moe_dot_scaled(w,x,type,2,t,32,1);
            tree(s,t,32);
            if(!t)F(dst)[ARCI(idx)[e]*2048+row]=s[0];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
__kernel void pf_ple(ulong a,ulong b,ulong c,ulong d,ulong e,uint n,uint op){
    uint i=get_global_id(0),t=get_group_id(1),j=t*8192+i;
    if(op==40){
        F(c)[j]=F(a)[t*2048+i%2048]*F(b)[j/2048];
    }else if(op==41){
        float x=0;
        for(int k=0;k<4;k++){
            int p=(int)t-9+k*3;
            float z=p<0?F(a)[9*i+9+p]:F(b)[8192*p+i];
            x+=z*vload_half(i*4+k,(__global const half*)c);
        }
        F(d)[j]+=F(e)[j]+x/(1+exp(-x));
    }else{
        for(int k=0;k<9;k++){
            int p=(int)n-9+k;
            F(a)[9*i+k]=p<0?F(a)[9*i+k+n]:F(b)[8192*p+i];
        }
    }
}
__kernel void pf_rope(ulong x,uint st,uint sh,ulong dst,uint outst,ulong gamma,uint heads,uint n,float eps,uint base,float theta,float freq,float amp,ulong tab){
    uint r=get_group_id(0),t=get_local_id(0),u=r/heads,h=r%heads;
    uint p=u*st+h*sh,q=u*outst+h*n;
    __local float sq[128];
    float a=F(x)[p+t],b=n==256?F(x)[p+t+128]:0;
    float hi=t<32?F(x)[p+t+32]:0;
    sq[t]=a*a+b*b;
    tree(sq,t,128);
    float k=rsqrt(sq[0]/n+eps);
    if(t<32){
        float2 cs=arc_rot(k*a*F(gamma)[t],k*hi*F(gamma)[t+32],t,base+u,tab,theta,freq,amp);
        F(dst)[q+t]=cs.x;F(dst)[q+t+32]=cs.y;
    }else if(t>=64)F(dst)[q+t]=k*a*F(gamma)[t];
    if(n==256)F(dst)[q+t+128]=k*b*F(gamma)[128+t];
}
__kernel void pf_gate(ulong src,ulong qf,ulong dst,ulong n,ulong ld){
    uint i=get_global_id(0);
    if(i<n){
        float x=F(src)[i]*sig(F(qf)[i/256*512+i%256+256]);
        vstore_half_rte(x,i/4096*ld+i%4096,(__global half*)dst);
    }
}
__kernel void pf_gather(ulong src,ulong ids,ulong dst,ulong n,ulong width,ulong rows){
    uint i=get_global_id(0);
    if(i<n*width){
        uint r=ARCI(ids)[i/width];
        PF16(dst)[i]=r<rows?PF16(src)[r*width+i%width]:0x7e00;
    }
}
// Xe2 DPAS. Each lane supplies one K element of A and one packed column of B.
// A is token-major, B is read from transposed cuBLAS weights.
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_xmx(ulong w,ulong x,ulong y,uint m,uint n,uint k,uint lda,uint ldb,uint ldc,uint bf,float alpha,float beta){
    uint lane=get_sub_group_local_id(),sg=get_sub_group_id();
    uint r=get_group_id(0)*64+(sg%4)*16+lane;
    uint t=get_group_id(1)*32+(sg/4)*16;
    if(t>=n||r-lane>=m)return;
    float8 s0=0,s1=0;
    for(uint j=0;j<k;j+=16){
        int8 b=as_int8(vload16(0,(__global const short*)w+r*lda+j));
        short8 a0,a1;
        #pragma unroll
        for(uint i=0;i<8;i++){
            a0[i]=U(x)[min(t+i,n-1)*ldb+j+lane];
            a1[i]=U(x)[min(t+i+8,n-1)*ldb+j+lane];
        }
        if(bf){
            s0=intel_sub_group_bf16_bf16_matrix_mad_k16(a0,b,s0);
            s1=intel_sub_group_bf16_bf16_matrix_mad_k16(a1,b,s1);
        }else{
            s0=intel_sub_group_f16_f16_matrix_mad_k16(a0,b,s0);
            s1=intel_sub_group_f16_f16_matrix_mad_k16(a1,b,s1);
        }
    }
    for(uint i=0;i<16&&t+i<n;i++){
        uint z=(t+i)*ldc+r;
        F(y)[z]=alpha*(i<8?s0[i]:s1[i-8])+(beta==0?0:beta*F(y)[z]);
    }
}
// Mirror the 512-byte by-value I8RecArg. The launch owns its payload.
// Avoid draining the stream for each tiny pageable host-to-device copy.
__kernel void pf_record(uint16 a,uint16 b,uint16 c,uint16 d,uint16 e,uint16 f,uint16 g,uint16 h,ulong dst,uint nw){
    uint i=get_local_id(0);
    if(i>=nw)return;
    uint16 v;
    switch(i>>4){
        case 0:v=a;break; case 1:v=b;break; case 2:v=c;break; case 3:v=d;break;
        case 4:v=e;break; case 5:v=f;break; case 6:v=g;break; default:v=h;
    }
    ((__global uint*)dst)[i]=v[i&15];
}
// IQ4_XS x Q8_1. Decode each group of 32 weights once per four activations.
inline float4 pf_iq4x4(__global const uchar *w,ulong act,uint4 tokens,uint k){
    float4 acc=0;
    const char16 table=(char16)(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(;k<64;k+=4){
        uint j=k%8;
        __global const uchar *p=w+136*(k/8);
        int ls=((p[4+j/2]>>((j&1)*4))&15)|((((p[2]|(p[3]<<8))>>(j*2))&3)<<4);
        uchar16 pack=vload16(0,p+8+j*16);
        char16 lo=shuffle(table,pack&(uchar)15),hi=shuffle(table,pack>>4);
        float dw=vload_half(0,(__global const half*)p);
        #pragma unroll
        for(uint u=0;u<4;u++){
            __global const char *x=(__global const char*)act+tokens[u]*2304+k*36;
            char16 a=vload16(0,x+4),b=vload16(0,x+20);
            int dotp=arc_dot8(lo.lo,a.lo)+arc_dot8(lo.hi,a.hi)+arc_dot8(hi.lo,b.lo)+arc_dot8(hi.hi,b.hi);
            acc[u]+=dw*(*(__global const float*)x)*(float)(dotp*(ls-32));
        }
    }
    return acc;
}
// Extract both halves of a Q4_K or Q5_K group. The Q5 high bits are
// interleaved across all eight 32-element groups of each 256-value block.
inline float2 pf_kgroup(__global const uchar *p,uint j,uint five,char16 *lo,char16 *hi){
    __global const uchar *sc=p+4;
    int s=j<4?sc[j]&63:(sc[4+j]&15)|((sc[j-4]>>6)<<4);
    int m=j<4?sc[4+j]&63:(sc[4+j]>>4)|((sc[j]>>6)<<4);
    __global const uchar *low=p+(five?48:16)+(j/2)*32;
    uchar16 u=(vload16(0,low)>>(4*(j&1)))&(uchar)15;
    uchar16 v=(vload16(1,low)>>(4*(j&1)))&(uchar)15;
    if(five){
        u|=((vload16(0,p+16)>>j)&(uchar)1)<<4;
        v|=((vload16(1,p+16)>>j)&(uchar)1)<<4;
    }
    *lo=as_char16(u);*hi=as_char16(v);
    return (float2)(vload_half(0,(__global const half*)p)*s,vload_half(1,(__global const half*)p)*m);
}
inline float pf_kdot(char16 lo,char16 hi,float2 scales,__global const char *x){
    char16 a=vload16(0,x+4),b=vload16(0,x+20);
    int d=arc_dot8(lo.lo,a.lo)+arc_dot8(lo.hi,a.hi)+arc_dot8(hi.lo,b.lo)+arc_dot8(hi.hi,b.hi);
    int sum=arc_dot8((char8)1,a.lo)+arc_dot8((char8)1,a.hi)+arc_dot8((char8)1,b.lo)+arc_dot8((char8)1,b.hi);
    return (*(__global const float*)x)*(scales.x*d-scales.y*sum);
}
inline float4 pf_q5x4(__global const uchar *w,ulong act,uint4 tokens,uint k){
    float4 acc=0;
    for(;k<64;k+=4){
        char16 lo,hi;
        float2 scales=pf_kgroup(w+176*(k/8),k%8,1,&lo,&hi);
        #pragma unroll
        for(uint u=0;u<4;u++)
            acc[u]+=pf_kdot(lo,hi,scales,(__global const char*)act+tokens[u]*2304+k*36);
    }
    return acc;
}
__kernel void pf_gu4(PF_GROUP){
    uint t=get_local_id(0),tile=get_group_id(0),row=tile%16*32+t%32;
    __local float4 a[128],b[128],mx[32];
    for(int g=get_group_id(1);g<*ARCI(count);g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+row*stride;
        int stop=ARCI(starts)[g+1];
        for(int e=ARCI(starts)[g]+(tile/16)*4;e<stop;e+=32){
            uint4 tokens;
            for(int u=0;u<4;u++)tokens[u]=ARCI(idx)[min(e+u,stop-1)];
            if(type==23){
                a[t]=pf_iq4x4(w,act,tokens,t/32);
                b[t]=pf_iq4x4(w+offset,act,tokens,t/32);
            }else{
                a[t]=pf_q5x4(w,act,tokens,t/32);
                b[t]=pf_q5x4(w+offset,act,tokens,t/32);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float4 z=0;
            if(t<32){
                float4 v=a[t]+a[t+32]+a[t+64]+a[t+96];
                z=v/(1.f+exp(-v))*(b[t]+b[t+32]+b[t+64]+b[t+96]);
                mx[t]=fabs(z);
            }
            for(uint j=16;j;j>>=1){
                barrier(CLK_LOCAL_MEM_FENCE);
                if(t<j)mx[t]=fmax(mx[t],mx[t+j]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if(t<32)for(int u=0;u<4&&e+u<stop;u++){
                float m=mx[0][u],inv=m>0?127.f/m:0;
                ulong p=dst+((e+u)*16+tile%16)*36;
                ((__global char*)p)[4+t]=convert_char_sat(round(z[u]*inv));
                if(!t)F(p)[0]=m>0?1.f/inv:0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
// Q4_K / Q5_K x Q8_1. Each subgroup computes four columns of the same output row.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_down4(PF_GROUP){
    uint lane=get_sub_group_local_id(),row=get_group_id(0)*8+get_sub_group_id();
    for(int g=get_group_id(1);g<*ARCI(count);g+=get_num_groups(1)){
        __global const uchar *p=(__global const uchar*)ARCP(blobs)[g]+offset+row*stride+(lane/8)*(type==13?176:144);
        char16 lo,hi;
        float2 scales=pf_kgroup(p,lane%8,type==13,&lo,&hi);
        int stop=ARCI(starts)[g+1];
        for(int e=ARCI(starts)[g];e<stop;e+=4){
            float4 v;
            #pragma unroll
            for(int u=0;u<4;u++){
                __global const char *x=(__global const char*)act+min(e+u,stop-1)*576+lane*36;
                v[u]=pf_kdot(lo,hi,scales,x);
            }
            for(int u=0;u<4;u++){
                float z=v[u];
                for(int d=8;d;d>>=1)z+=intel_sub_group_shuffle_xor(z,d);
                if(!lane&&e+u<stop)F(dst)[ARCI(idx)[e+u]*2048+row]=z;
            }
        }
    }
}
// GDN prefill: a subgroup owns one independent value column. Distribute
// its state over 16 lanes to avoid spilling the 128-row recurrence.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_rec(ulong state,ulong h,ulong gate,ulong beta,ulong y,ulong count){
    uint lane=get_sub_group_local_id(),pos=get_group_id(0)*8+get_sub_group_id();
    uint head=pos/128,q=(head%16)*128+lane;
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++)a[i]=F(state)[(lane+16*i)*4096+pos];
    for(uint t=0;t<count;t++){
        __global const float *x=F(h)+8192*t;
        float decay=exp(F(gate)[t*32+head]),d=0,k[8];
        #pragma unroll
        for(int i=0;i<8;i++){
            k[i]=x[2048+q+16*i];
            d=fma(a[i],k[i],d);
        }
        for(int j=8;j;j>>=1)d+=intel_sub_group_shuffle_xor(d,j);
        float delta=(x[4096+pos]-decay*d)*F(beta)[t*32+head],v=0;
        #pragma unroll
        for(int i=0;i<8;i++){
            a[i]=fma(a[i],decay,k[i]*delta);
            v=fma(a[i],x[q+16*i],v);
        }
        for(int j=8;j;j>>=1)v+=intel_sub_group_shuffle_xor(v,j);
        if(!lane)F(y)[t*4096+pos]=v*rsqrt(128.f);
    }
    #pragma unroll
    for(int i=0;i<8;i++)F(state)[(lane+16*i)*4096+pos]=a[i];
}
// A contains eight Q8_1 rows, striped as 16 packed shorts. Each lane of B
// owns the 32 signed weights for one output. Keep scales outside the DPAS.
inline float8 pf_i8mad(__global const uchar *w,uint k,uint type,short8 a,float8 dx,int8 sums){
    char16 lo,hi;
    float2 sc;
    uint j=k%8;
    if(type==23){
        __global const uchar *p=w+(k/8)*136;
        int ls=((p[4+j/2]>>((j&1)*4))&15)|((((p[2]|(p[3]<<8))>>(j*2))&3)<<4);
        sc=(float2)(vload_half(0,(__global const half*)p)*(ls-32),0);
        const char16 table=(char16)(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
        uchar16 bits=vload16(0,p+8+j*16);
        lo=shuffle(table,bits&(uchar)15); hi=shuffle(table,bits>>4);
    }else sc=pf_kgroup(w+(k/8)*(type==13?176:144),j,type==13,&lo,&hi);
    int8 weights=(int8)(as_int4(lo),as_int4(hi));
    int8 dots=intel_sub_group_i8_i8_matrix_mad_k32(a,weights,(int8)0);
    return dx*(sc.x*convert_float8(dots)-sc.y*convert_float8(sums));
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gu8(PF_GROUP){
    uint t=get_local_id(0),lane=get_sub_group_local_id(),tile=get_group_id(0),row=tile%16*32+t%32;
    __local float8 a[128],b[128],mx[32];
    for(int g=get_group_id(1);g<*ARCI(count);g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+row*stride;
        int stop=ARCI(starts)[g+1];
        for(int e=ARCI(starts)[g]+(tile/16)*8;e<stop;e+=32){
            uint8 base;
            for(int u=0;u<8;u++)base[u]=ARCI(idx)[min(e+u,stop-1)]*2304;
            float8 va=0,vb=0;
            for(uint k=t/32;k<64;k+=4){
                short8 x;
                float8 dx;
                #pragma unroll
                for(int u=0;u<8;u++){
                    ulong p=act+base[u]+k*36;
                    x[u]=((__global const short*)p)[lane+2];dx[u]=F(p)[0];
                }
                int8 sums=0;
                if(type==13)sums=intel_sub_group_i8_i8_matrix_mad_k32(x,(int8)0x01010101,(int8)0);
                va+=pf_i8mad(w,k,type,x,dx,sums);
                vb+=pf_i8mad(w+offset,k,type,x,dx,sums);
            }
            a[t]=va;b[t]=vb;
            barrier(CLK_LOCAL_MEM_FENCE);
            float8 z=0;
            if(t<32){
                float8 v=a[t]+a[t+32]+a[t+64]+a[t+96];
                z=v/(1.f+exp(-v))*(b[t]+b[t+32]+b[t+64]+b[t+96]);
                mx[t]=fabs(z);
            }
            for(uint j=16;j;j>>=1){
                barrier(CLK_LOCAL_MEM_FENCE);
                if(t<j)mx[t]=fmax(mx[t],mx[t+j]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if(t<32)for(int u=0;u<8&&e+u<stop;u++){
                float m=mx[0][u],inv=m>0?127.f/m:0;
                ulong p=dst+((e+u)*16+tile%16)*36;
                ((__global char*)p)[4+t]=convert_char_sat(round(z[u]*inv));
                if(!t)F(p)[0]=m>0?1.f/inv:0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_down8(PF_GROUP){
    uint lane=get_sub_group_local_id(),row=get_group_id(0)*128+get_local_id(0);
    for(int g=get_group_id(1);g<*ARCI(count);g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+offset+row*stride;
        int stop=ARCI(starts)[g+1];
        for(int e=ARCI(starts)[g];e<stop;e+=8){
            // Accumulate both rounding errors when K groups cancel.
            float8 v=0,carry=0;
            for(int k=0;k<16;k++){
                short8 x;
                float8 dx;
                #pragma unroll
                for(int u=0;u<8;u++){
                    ulong p=act+min(e+u,stop-1)*576+k*36;
                    x[u]=((__global const short*)p)[lane+2];dx[u]=F(p)[0];
                }
                int8 sums=intel_sub_group_i8_i8_matrix_mad_k32(x,(int8)0x01010101,(int8)0);
                float8 dotv=pf_i8mad(w,k,type,x,(float8)1,sums);
                float8 term=dx*dotv;
                float8 next=v+term;
                float8 add=next-v;
                carry+=((v-(next-add))+(term-add))+fma(dx,dotv,-term);
                v=next;
            }
            v+=carry;
            for(int u=0;u<8&&e+u<stop;u++)F(dst)[ARCI(idx)[e+u]*2048+row]=v[u];
        }
    }
}
