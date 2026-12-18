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
