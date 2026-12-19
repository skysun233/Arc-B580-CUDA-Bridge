// Q4-lite routed experts, IQ4_XS and K-quants. The group plan changes each replay.
#define ARCI(u) ((__global int*)(u))
#define ARCP(u) ((__global ulong*)(u))
__constant int iq4table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
inline float moe_dot_scaled(__global const uchar *w,__global const char *q,uint type,uint nb,uint t,uint step,int fp32){
    float total=0;
    if(type==23){
        for(uint k=t;k<nb*8;k+=step){
            uint j=k%8;
            __global const uchar *p=w+136*(k/8);
            __global const char *x=q+k*36;
            int ls=((p[4+j/2]>>((j&1)*4))&15)|((((p[2]|(p[3]<<8))>>(j*2))&3)<<4);
            int dotp=0;
            for(int i=0;i<16;i++){
                uchar a=p[8+j*16+i];
                dotp+=iq4table[a&15]*x[4+i]+iq4table[a>>4]*x[20+i];
            }
            total+=vload_half(0,(__global const half*)p)*(fp32?*(__global const float*)x:vload_half(0,(__global const half*)x))*(float)(dotp*(ls-32));
        }
    }else{
        for(uint k=t;k<nb*16;k+=step){
            uint b=k/16, pair=(k%16)/4, off=(k%4)*4;
            __global const uchar *p=w+b*(type==13?176:144);
            __global const uchar *sc=p+4;
            __global const uchar *low=p+(type==13?48:16)+pair*32;
            float pos=0,neg=0;
            for(uint h=0;h<2;h++){
                uint j=2*pair+h;
                int s=j<4?sc[j]&63:(sc[4+j]&15)|((sc[j-4]>>6)<<4);
                int m=j<4?sc[4+j]&63:(sc[4+j]>>4)|((sc[j]>>6)<<4);
                __global const char *x=q+(8*b+j)*36;
                int dp=0,sm=0;
                for(uint i=0;i<8;i++){
                    uint c=off+(i%4)+(i/4)*16;
                    int v=(low[c]>>(4*h))&15;
                    if(type==13)v|=((p[16+c]>>j)&1)<<4;
                    dp+=v*x[4+c];sm+=x[4+c];
                }
                float dx=(fp32?*(__global const float*)x:vload_half(0,(__global const half*)x));
                pos+=dx*(float)(s*dp);neg+=dx*(float)(m*sm);
            }
            total+=vload_half(0,(__global const half*)p)*pos-vload_half(1,(__global const half*)p)*neg;
        }
    }
    return total;
}
__kernel void arc_grouped(ulong blobs,ulong starts,ulong count,ulong indices,ulong xq,ulong y,ulong up,
                          uint type,uint stride,uint downoff){
    uint row=get_group_id(0),t=get_local_id(0),down=!up,cols=down?512:2048;
    __local float sums[32];
    int ng=*ARCI(count);
    for(int g=get_group_id(1);g<ng;g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+(down?downoff:0)+row*stride;
        for(int e=ARCI(starts)[g];e<ARCI(starts)[g+1];e++){
            int ix=ARCI(indices)[e];
            __global const char *x=(__global const char*)xq+(down?e:ix)*(cols/32)*36;
            sums[t]=moe_dot_scaled(w,x,type,cols/256,t,32,0);
            tree(sums,t,32);
            if(!t){
                if(down)F(y)[ix*2048+row]=sums[0];
                else F(row>=512?up:y)[e*512+(row%512)]=sums[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
// Xe2: one subgroup owns each output. The default SIMD32 path computes
// four rows per group. SIMD16 computes eight and folds lanes 0..15 and
// 16..31 exactly as the first level of the original reduction tree.
inline float arc_decode_lane(__global const uchar *w,__global const char *q,
                             uint type,uint nb,uint t){
    float total=0;
    if(type==23){
        const char16 table=(char16)(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
        for(uint k=t;k<nb*8;k+=32){
            uint j=k%8;
            __global const uchar *p=w+136*(k/8);
            __global const char *x=q+k*36;
            int ls=((p[4+j/2]>>((j&1)*4))&15)|((((p[2]|(p[3]<<8))>>(j*2))&3)<<4);
            uchar16 bits=vload16(0,p+8+j*16);
            char16 a=shuffle(table,bits&(uchar)15),b=shuffle(table,bits>>4);
            char16 lo=vload16(0,x+4),hi=vload16(0,x+20);
            int dp=arc_dot8(a.lo,lo.lo)+arc_dot8(a.hi,lo.hi)
                  +arc_dot8(b.lo,hi.lo)+arc_dot8(b.hi,hi.hi);
            total+=vload_half(0,(__global const half*)p)*vload_half(0,(__global const half*)x)*(float)(dp*(ls-32));
        }
    }else{
        for(uint k=t;k<nb*16;k+=32){
            uint b=k/16, pair=(k%16)/4, off=(k%4)*4;
            __global const uchar *p=w+b*(type==13?176:144);
            __global const uchar *sc=p+4;
            __global const uchar *low=p+(type==13?48:16)+pair*32+off;
            uchar8 bits=(uchar8)(vload4(0,low),vload4(0,low+16));
            uchar8 extra=(uchar8)0;
            if(type==13) extra=(uchar8)(vload4(0,p+16+off),vload4(0,p+32+off));
            float pos=0,neg=0;
            for(uint h=0;h<2;h++){
                uint j=2*pair+h;
                int s=j<4?sc[j]&63:(sc[4+j]&15)|((sc[j-4]>>6)<<4);
                int m=j<4?sc[4+j]&63:(sc[4+j]>>4)|((sc[j]>>6)<<4);
                __global const char *x=q+(8*b+j)*36;
                char8 u=(char8)(vload4(0,x+4+off),vload4(0,x+20+off));
                uchar8 val=((bits>>(uchar)(h*4))&(uchar)15)|(((extra>>(uchar)j)&(uchar)1)<<4);
                int dp=arc_dot8(as_char8(val),u),sm=arc_dot8((char8)1,u);
                float dx=vload_half(0,(__global const half*)x);
                pos+=dx*(float)(s*dp);neg+=dx*(float)(m*sm);
            }
            total+=vload_half(0,(__global const half*)p)*pos-vload_half(1,(__global const half*)p)*neg;
        }
    }
    return total;
}
inline void arc_grouped_vec(ulong blobs,ulong starts,ulong count,ulong indices,ulong xq,ulong y,ulong up,
                             uint type,uint stride,uint downoff,uint lanes){
    uint row=get_group_id(0)*(128/lanes)+get_sub_group_id(), t=get_sub_group_local_id();
    uint down=!up,cols=down?512:2048;
    int ng=*ARCI(count);
    for(int g=get_group_id(1);g<ng;g+=get_num_groups(1)){
        __global const uchar *w=(__global const uchar*)ARCP(blobs)[g]+(down?downoff:0)+row*stride;
        for(int e=ARCI(starts)[g];e<ARCI(starts)[g+1];e++){
            int ix=ARCI(indices)[e];
            __global const char *x=(__global const char*)xq+(down?e:ix)*(cols/32)*36;
            float v=arc_decode_lane(w,x,type,cols/256,t);
            if(lanes==16)v+=arc_decode_lane(w,x,type,cols/256,t+16);
            for(uint d=lanes/2;d;d>>=1)v+=intel_sub_group_shuffle_xor(v,d);
            if(!t){
                if(down)F(y)[ix*2048+row]=v;
                else F(row>=512?up:y)[e*512+(row%512)]=v;
            }
        }
    }
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void arc_grouped_xe(ulong b,ulong s,ulong n,ulong i,ulong x,ulong y,ulong u,uint q,uint st,uint d){
    arc_grouped_vec(b,s,n,i,x,y,u,q,st,d,16);
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void arc_grouped_xe32(ulong b,ulong s,ulong n,ulong i,ulong x,ulong y,ulong u,uint q,uint st,uint d){
    arc_grouped_vec(b,s,n,i,x,y,u,q,st,d,32);
}
__kernel void arc_hidden(ulong gate,ulong up,ulong starts,ulong count,uint nff,ulong q){
    uint t=get_local_id(0);
    __local float mx[32],sum[32];
    for(uint b=ARCI(starts)[0]*(nff/32)+get_group_id(0); b<ARCI(starts)[*ARCI(count)]*(nff/32);b+=get_num_groups(0)){
        uint i=b*32+t;
        float v=F(gate)[i];
        pack_block((v/(1.0f+exp(-v)))*F(up)[i],q,b,t,mx,sum);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
__kernel void arc_transfer(ulong ptrs,ulong count,ulong base,ulong per,ulong alt,uint rebase){
    int n=*ARCI(count);
    if(rebase){
        uint k=get_global_id(0);
        if((int)k<n)ARCP(ptrs)[k]=(alt&&ARCP(alt)[k])?ARCP(alt)[k]:base+k*per;
    }else{
        for(int k=0;k<n;k++){
            ulong target=(alt&&ARCP(alt)[k])?ARCP(alt)[k]:base+k*per*16;
            __global const uint4 *src=(__global const uint4*)ARCP(ptrs)[k];
            for(ulong i=get_global_id(0);i<per;i+=get_global_size(0))((__global uint4*)target)[i]=src[i];
        }
    }
}
__kernel void arc_rows(ulong outp,ulong src,ulong ids,ulong count,uint add){
    int r=get_group_id(1),idx=get_global_id(0);
    if(add){
        if(r>=*ARCI(count))return;
        idx+=ARCI(ids)[r]*2048;
        F(outp)[idx]+=F(src)[idx];
    }else{
        int hit=0;
        for(int j=0;j<*ARCI(count);j++)hit|=ARCI(ids)[j]==r;
        idx+=r*2048;
        F(outp)[idx]=hit?0.0f:F(src)[idx];
    }
}
__kernel void arc_combine(ulong parts,ulong weights,ulong sh,ulong output){
    uint tk=get_group_id(1),i=get_global_id(0);
    float v=F(parts)[tk*16384+i]*F(weights)[tk*8];
    for(int k=1;k<8;k++)v=fma(F(parts)[tk*16384+k*2048+i],F(weights)[tk*8+k],v);
    F(output)[tk*2048+i]=sh?v+F(sh)[tk*2048+i]:v;
}
