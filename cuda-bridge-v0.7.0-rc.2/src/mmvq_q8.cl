// Each group owns one (row, token). Four lanes consume a 32-element block.
// Q8_0: FP16 scale, 32 signed bytes. Q8_1 adds a half sum before the bytes.
__kernel void arc_mmvq80(ulong weights,ulong input,ulong output,uint blocks,uint rows,uint warps){
    uint row=get_group_id(0), col=get_group_id(1), t=get_local_id(0);
    __global const char *w=(__global const char*)weights+(ulong)row*blocks*34;
    __global const char *x=(__global const char*)input+(ulong)col*blocks*36;
    __local float partial[128];
    float acc=0.0f;
    uint off=(t%4)*8;
    if(t<warps*32)for(uint b=t/4;b<blocks;b+=warps*8){
        __global const char *p=w+(ulong)b*34;
        __global const char *q=x+(ulong)b*36;
        int8 a=convert_int8(vload8(0,p+2+off));
        int8 v=convert_int8(vload8(0,q+4+off));
        int8 products=a*v;
        int4 halves=products.lo+products.hi;
        int2 pairs=halves.lo+halves.hi;
        float d=vload_half(0,(__global const half*)p)*vload_half(0,(__global const half*)q);
        acc+=d*(float)(pairs.x+pairs.y);
    }
    partial[t]=acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(t<32){
        float total=partial[t]+partial[t+32];
        if(warps==4)total=(total+partial[t+64])+partial[t+96];
        partial[t]=total;
    }
    tree(partial,t,32);
    if(!t)((__global float*)output)[(ulong)col*rows+row]=partial[0];
}

// Xe2: one 16-lane subgroup per row. Use integer dot when available.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif
inline int arc_dot8(char8 a,char8 b){
#ifdef cl_khr_integer_dot_product
    return dot(a.lo,b.lo)+dot(a.hi,b.hi);
#else
    int8 v=convert_int8(a)*convert_int8(b);
    int4 w=v.lo+v.hi;
    int2 z=w.lo+w.hi;
    return z.x+z.y;
#endif
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void arc_mmvq_xe(ulong weights,ulong input,ulong output,uint blocks,uint rows,uint warps){
    uint lane=get_sub_group_local_id(),row=get_group_id(0)*8+get_sub_group_id(),col=get_group_id(1);
    if(row>=rows)return;
    __global const char *w=(__global const char*)weights+(ulong)row*blocks*34;
    __global const char *x=(__global const char*)input+(ulong)col*blocks*36;
    uint off=(lane%4)*8;
    float acc=0;
    for(uint j=lane/4;j<blocks;j+=4){
        __global const char *p=w+j*34;
        __global const char *q=x+j*36;
        int v=arc_dot8(vload8(0,p+2+off),vload8(0,q+4+off));
        float d=vload_half(0,(__global const half*)p)*vload_half(0,(__global const half*)q);
        acc=fma(d,(float)v,acc);
    }
    for(uint s=8;s;s/=2)acc+=intel_sub_group_shuffle_xor(acc,s);
    if(!lane)F(output)[(ulong)col*rows+row]=acc;
}

// Four lanes own a row. Preserve all 16 independent chains from the
// original SIMD16 kernel, folding XOR-8 and XOR-4 across lanes, followed
// by XOR-2 and XOR-1 within each lane.
inline void arc_q8_row(ulong weights,ulong input,ulong output,uint blocks,
                       uint rows,uint columns){
    uint local_row=(get_sub_group_id()*get_sub_group_size()+get_sub_group_local_id())/4;
    uint row=get_group_id(0)*32+local_row;
    uint lane=get_sub_group_local_id()&3;
    __global const ushort *w=(__global const ushort*)weights+(ulong)row*blocks*17;
    __global const uint *x=(__global const uint*)input;
    float4 acc[4]={0};
    #pragma unroll 2
    for(uint b=lane;b<blocks;b+=4){
        __global const ushort *p=w+17*b;
        // Even blocks start with an aligned scale; odd ones have
        // aligned quants. No read beyond the last block.
        uint8 v=vload8(0,(__global const uint*)(p+(b&1)));
        if(!(b&1)){
            uint8 next=(uint8)(v.s1234,v.s56,v.s7,(uint)p[16]);
            v=(v>>16)|(next<<16);
        }
        char16 al=as_char16(v.lo),ah=as_char16(v.hi);
        float dw=vload_half(0,(__global const half*)p);
        #pragma unroll
        for(uint j=0;j<columns;j++){
            __global const uint *q=x+9*(j*blocks+b);
            float d=dw*vload_half(0,(__global const half*)q);
            uint8 xv=vload8(0,q+1);
            char16 xl=as_char16(xv.lo),xh=as_char16(xv.hi);
            int4 dp=(int4)(arc_dot8(al.lo,xl.lo),arc_dot8(al.hi,xl.hi),
                           arc_dot8(ah.lo,xh.lo),arc_dot8(ah.hi,xh.hi));
            acc[j]=fma((float4)d,convert_float4(dp),acc[j]);
        }
    }
    #pragma unroll
    for(uint j=0;j<columns;j++){
        float4 z=acc[j];
        for(uint step=2;step;step>>=1){
            z.x+=intel_sub_group_shuffle_xor(z.x,step);
            z.y+=intel_sub_group_shuffle_xor(z.y,step);
            z.z+=intel_sub_group_shuffle_xor(z.z,step);
            z.w+=intel_sub_group_shuffle_xor(z.w,step);
        }
        if(!lane)F(output)[(ulong)j*rows+row]=(z.x+z.z)+(z.y+z.w);
    }
}
#define ARC_Q8_ROW(size,cols) \
__attribute__((intel_reqd_sub_group_size(size))) \
__kernel void arc_row_##size##_##cols(ulong w,ulong x,ulong y,uint b,uint r,uint n){arc_q8_row(w,x,y,b,r,cols);}
ARC_Q8_ROW(16,1)
ARC_Q8_ROW(16,2)
ARC_Q8_ROW(16,3)
ARC_Q8_ROW(16,4)
ARC_Q8_ROW(32,1)
ARC_Q8_ROW(32,2)
ARC_Q8_ROW(32,3)
ARC_Q8_ROW(32,4)
