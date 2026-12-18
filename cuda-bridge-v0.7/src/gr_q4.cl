// Q4-lite, 4 residual streams of width 2048, rank 256.
// Each stage owns its outputs. No host round trips or cross-block spin barriers.
#pragma OPENCL FP_CONTRACT OFF
#define W 2048
#define D 8192
#define L 256
#define H 4
__kernel void q4_embed(ulong table,ulong idx,ulong dst,ulong rows){
    uint i=get_global_id(0);
    uint token=((__global const uint*)idx)[i/W];
    float val=NAN;
    if(token<rows){
        __global const char *block=(__global const char*)table+((ulong)token*(W/32)+(i%W)/32)*34;
        val=vload_half(0,(__global const half*)block)*block[2+i%32];
    }
    ((__global float*)dst)[i]=val;
}
__kernel void q4_broadcast(ulong x,ulong dst){
    uint i=get_global_id(0);
    ((__global float*)dst)[i]=((__global const float*)x)[i/D*W+i%W];
}
#define F(a) ((__global float *)(a))
#define U(a) ((__global const ushort *)(a))
#define GR_ARGS ulong r,ulong ro,uint apply,ulong bo,ulong prev,ulong weights,ulong down,ulong up,ulong inj,float eps,ulong lo,ulong rs,ulong outinj,ulong mixed,ulong sd,ulong su,ulong scratch,ulong quant,ulong qd,ulong qu,ulong qi,ulong squares
inline float q80(ulong p,uint i){
    __global const char *b=(__global const char*)p+34*(i/32);
    return vload_half(0,(__global const half*)b)*b[2+i%32];
}
inline float sig(float x){return 1.0f/(1.0f+exp(-x));}
inline float residual(ulong r,ulong bo,ulong prev,uint apply,uint i){
    float x=F(r)[i];
    if(apply)x=fma(2.0f*sig(0.25f*F(prev)[i/W]),F(bo)[i%W],x);
    return x;
}
inline float matrix(ulong p,ulong scales,uint i){
    if(scales)return (float)((__global const char*)p)[i]*F(scales)[i/32];
    return as_float(((uint)U(p)[i])<<16);
}
inline void tree(__local float *sum,uint lane,uint n){
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=n/2;step;step>>=1){
        if(lane<step)sum[lane]+=sum[lane+step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
__kernel void gr_norm(GR_ARGS){
    uint h=get_group_id(0),t=get_local_id(0);
    __local float s[128];
    float sum=0;
    for(uint i=h*W+t;i<(h+1)*W;i+=128){
        float x=residual(r,bo,prev,apply,i);
        sum=fma(x,x,sum);
    }
    s[t]=sum;
    tree(s,t,128);
    float inv=rsqrt(s[0]*(1.0f/W)+eps);
    if(t==0)F(rs)[h]=inv;
    if(scratch)for(uint i=h*W+t;i<(h+1)*W;i+=128)
        F(scratch)[i]=residual(r,bo,prev,apply,i)*F(weights)[i]*inv;
}
__kernel void gr_down(GR_ARGS){
    uint row=get_group_id(0),t=get_local_id(0);
    __local float s[128];
    int gate=row>=L;
    uint base=(gate?row-L:row)*D;
    float sum=0;
    for(uint i=t;i<D;i+=128){
        float x=scratch?F(scratch)[i]:residual(r,bo,prev,apply,i)*F(weights)[i]*F(rs)[i/W];
        sum=fma(matrix(gate?inj:down,gate?0:sd,base+i),x,sum);
    }
    s[t]=sum;
    tree(s,t,128);
    if(!t){
        if(gate)F(outinj)[row-L]=s[0];
        else{float z=s[0]*0.25f;F(lo)[row]=z*sig(z);}
    }
}
// Eight contiguous 1024-column chunks. Each has 256 down + 4 injection sums.
__kernel void gr_parts(GR_ARGS){
    uint t=get_local_id(0),gid=get_group_id(0),chunk=gid/261,row=gid%261;
    if(row>=256&&row<260&&!inj&&!qi)return;
    __local float sums[128];
    float acc=0;
    for(uint j=t;j<1024;j+=128){
        uint i=chunk*1024+j;
        float x=residual(r,bo,prev,apply,i);
        if(row==260)acc=fma(x,x,acc);
        else{
            uint col=(row%256)*D+i;
            float w=row<256?q80(qd,col):(qi?q80(qi,col):matrix(inj,0,col));
            acc=fma(x*F(weights)[i],w,acc);
        }
    }
    sums[t]=acc;
    tree(sums,t,128);
    if(!t){
        if(row==260)F(squares)[chunk]=sums[0];
        else F(scratch)[260*chunk+row]=sums[0];
    }
}
// Reuse each residual and norm weight across four Q8 rows; keep the FP32
// reduction order identical to the single-row kernel.
__kernel void arc_gr_parts4(GR_ARGS){
    uint t=get_local_id(0),gid=get_group_id(0),chunk=gid/66,row=(gid%66)*4;
    __local float4 sums[128];
    if(row==256&&!inj&&!qi)return;
    float4 acc=0;
    for(uint j=t;j<1024;j+=128){
        uint i=chunk*1024+j;
        float x=residual(r,bo,prev,apply,i);
        if(row==260)acc.x=fma(x,x,acc.x);
        else{
            uint col=(row%256)*D+i;
            float4 w;
            #pragma unroll
            for(uint k=0;k<4;k++){
                uint idx=col+D*k;
                w[k]=row<256?q80(qd,idx):(qi?q80(qi,idx):matrix(inj,0,idx));
            }
            acc=fma((float4)(x*F(weights)[i]),w,acc);
        }
    }
    sums[t]=acc;
    for(uint j=64;j;j/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(t<j)sums[t]+=sums[t+j];
    }
    if(!t){
        if(row==260)F(squares)[chunk]=sums[0].x;
        else vstore4(sums[0],0,F(scratch)+260*chunk+row);
    }
}
__kernel void gr_reduce(GR_ARGS){
    uint row=get_global_id(0);
    if(row>=260||(row>=256&&!inj&&!qi))return;
    float z=0;
    for(uint h=0;h<H;h++){
        float inv=rsqrt((F(squares)[2*h]+F(squares)[2*h+1])*(1.0f/W)+eps);
        if(row==0)F(rs)[h]=inv;
        z=fma(inv,F(scratch)[h*520+row]+F(scratch)[h*520+260+row],z);
    }
    if(row<256)F(lo)[row]=z*0.25f*sig(z*0.25f);
    else F(outinj)[row-256]=z;
}
__kernel void gr_up(GR_ARGS){
    uint col=get_group_id(0),t=get_local_id(0);
    __local float partial[128];
    float combined=0.0f;
    for(uint h=0;h<H;h++){
        uint i=h*W+col;
        float acc=0;
        for(uint j=t;j<L;j+=128)acc=fma(qu?q80(qu,i*L+j):matrix(up,su,i*L+j),F(lo)[j],acc);
        partial[t]=acc;
        tree(partial,t,128);
        if(!t){
            float value=residual(r,bo,prev,apply,i);
            if(apply)F(ro)[i]=value;
            combined+=(value*F(weights)[i]*F(rs)[h])*sig(partial[0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!t)F(mixed)[col]=combined*0.25f;
}
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void arc_gr_up_xe(GR_ARGS){
    uint lane=get_sub_group_local_id(),col=get_group_id(0)*8+get_sub_group_id();
    float combined=0;
    for(uint h=0;h<H;h++){
        uint i=h*W+col;
        float v[8];
        #pragma unroll
        for(uint a=0;a<8;a++){
            uint j=lane+16*a;
            float w0=qu?q80(qu,i*L+j):matrix(up,su,i*L+j);
            float w1=qu?q80(qu,i*L+j+128):matrix(up,su,i*L+j+128);
            v[a]=fma(w1,F(lo)[j+128],w0*F(lo)[j]);
        }
        float z=((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
        for(uint step=8;step;step/=2)z+=intel_sub_group_shuffle_xor(z,step);
        if(!lane){
            float value=residual(r,bo,prev,apply,i);
            if(apply)F(ro)[i]=value;
            combined+=(value*F(weights)[i]*F(rs)[h])*sig(z);
        }
    }
    if(!lane)F(mixed)[col]=combined*0.25f;
}
inline void pack_block(float x,ulong quant,uint block,uint t,__local float *mx,__local float *sum){
    mx[t]=fabs(x);sum[t]=x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=16;step;step/=2){
        if(t<step){mx[t]=fmax(mx[t],mx[t+step]);sum[t]+=sum[t+step];}
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    __global char *q=(__global char*)quant+block*36;
    float d=fmin(mx[0]/127.0f,65504.0f);
    q[t+4]=d>0?convert_char(clamp(round(x/d),-127.0f,127.0f)):0;
    if(!t){
        vstore_half_rte(fmin(d,65504.0f),0,(__global half*)q);
        vstore_half_rte(clamp(sum[0],-65504.0f,65504.0f),1,(__global half*)q);
    }
}
__kernel void gr_pack(ulong mixed,ulong quant){
    __local float mx[32],sum[32];
    pack_block(F(mixed)[get_global_id(0)],quant,get_group_id(0),get_local_id(0),mx,sum);
}
