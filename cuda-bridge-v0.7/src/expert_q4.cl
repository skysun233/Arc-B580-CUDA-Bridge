// Publish ids on every step. Only a cache miss requires the CPU input vectors.
__kernel void arc_publish(ulong x,ulong ids,ulong resident,uint ne,uint width,uint k,ulong xdst,ulong idst,ulong seq,uint after){
    uint t=get_local_id(0);
    __local uint flags[128];
    uint miss=0;
    for(uint j=t;j<k;j+=128){
        int id=((__global const int*)ids)[j];
        ((__global int*)idst)[j]=id;
        if(!resident||id<0||id>=(int)ne||((__global const int*)resident)[id]<0)miss=1;
    }
    flags[t]=miss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=64;step;step>>=1){
        if(t<step)flags[t]|=flags[t+step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(flags[0])for(uint j=t;j<width;j+=128)F(xdst)[j]=F(x)[j];
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE,memory_order_release,memory_scope_all_svm_devices);
    barrier(CLK_GLOBAL_MEM_FENCE);
    if(!t){
        volatile __global uint *n=(volatile __global uint*)seq;
        *n=*n+1;
        if(after)atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE,memory_order_seq_cst,memory_scope_all_svm_devices);
    }
}
__kernel void arc_act(ulong gate,ulong up,ulong dst,uint mode){
    uint i=get_global_id(0)+get_global_size(0)*get_group_id(1),t=get_local_id(0),block=get_group_id(0);
    float x=F(gate)[i];
    __local float mx[32],sum[32];
    if(mode==2){
        F(gate)[i]=x*sig(F(up)[get_group_id(1)]);
        return;
    }
    if(mode!=3)x=(x/(1.0f+exp(-x)))*F(up)[i];
    if(mode==1){F(dst)[i]=x;return;}
    pack_block(x,dst,block,t,mx,sum);
}
