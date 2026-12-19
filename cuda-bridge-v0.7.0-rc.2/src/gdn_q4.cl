// Q4-lite verify, 128 elements per head. History stores three samples per channel.
__kernel void arc_conv(ulong hist,ulong qkv,ulong weights,ulong out,uint channels,uint heads,float eps,uint begin,uint commit){
    uint lane=get_local_id(0), head=get_group_id(0), col=head*128+lane, token=begin+get_group_id(1);
    float seq[4];
    for(uint j=0;j<4;j++){
        uint i=token+j;
        seq[j]=i<3?F(hist)[3*col+i]:F(qkv)[(i-3)*channels+col];
    }
    if(commit)for(uint j=0;j<3;j++)F(hist)[3*col+j]=seq[j+1];
    float sum=0;
    for(uint j=0;j<4;j++)sum=fma(seq[j],F(weights)[4*col+j],sum);
    float y=sum*sig(sum);
    __local float tmp[128];
    if(head<heads){
        tmp[lane]=y*y;
        tree(tmp,lane,128);
        y*=rsqrt(tmp[0]+eps);
    }
    F(out)[token*channels+col]=y;
}
__kernel void arc_ab(ulong x,ulong wa,ulong wb,ulong dt,ulong rate,ulong gate,ulong beta,uint width,uint hv){
    uint row=get_group_id(0), head=row%hv,t=get_group_id(1),lane=get_local_id(0);
    float acc=0;
    __local float sums[128];
    if(lane<32)for(uint i=lane*8;i<width;i+=256){
        for(uint j=0;j<8;j++){
            float w=matrix(row<hv?wa:wb,0,head*width+i+j);
            acc=fma(w,F(x)[t*width+i+j],acc);
        }
    }
    sums[lane]=acc;
    tree(sums,lane,32);
    if(lane==0){
        float z=sums[0];
        if(row>=hv)F(beta)[t*hv+head]=sig(z);
        else{
            z+=F(dt)[head];
            F(gate)[t*hv+head]=F(rate)[head]*(z>20.0f?z:log1p(exp(z)));
        }
    }
}
// Keep one column of the 128 x 128 recurrent state per lane. The stock binary
// selects the key head by remainder. Verification uses a private state copy.
__kernel void arc_step(ulong state,ulong h,uint channels,ulong gate,ulong beta,ulong z,ulong gamma,
                       float eps,ulong y,uint hk,uint hv,uint count,ulong keep,uint begin,ulong xq){
    uint head=get_group_id(0),lane=get_local_id(0),q=(head%hk)*128;
    uint stride=hv*128, pos=head*128+lane;
    int limit=keep?*((__global const int*)keep):(int)count;
    if(limit<1||limit>(int)count)return;
    float s[128];
    __local float buf[128],scale[128];
    for(uint i=0;i<128;i++)s[i]=F(state)[i*stride+pos];
    for(uint t=0;t<(uint)limit;t++){
        __global const float *in=F(h)+t*channels;
        float decay=exp(F(gate)[t*hv+head]);
        float dot[4]={0,0,0,0};
        for(uint i=0;i<128;i++)dot[i/32]=fma(s[i],in[hk*128+q+i],dot[i/32]);
        float guess=dot[0]+dot[1]+dot[2]+dot[3];
        float delta=(in[hk*256+pos]-decay*guess)*F(beta)[t*hv+head];
        float val[4]={0,0,0,0};
        for(uint i=0;i<128;i++){
            s[i]=fma(s[i],decay,in[hk*128+q+i]*delta);
            val[i/32]=fma(s[i],in[q+i],val[i/32]);
        }
        if(t<begin)continue;
        float v=(val[0]+val[1]+val[2]+val[3])*rsqrt(128.0f);
        if(!z){ F(y)[t*stride+pos]=v; continue; }
        buf[lane]=v*v;
        tree(buf,lane,128);
        float output=v*rsqrt(buf[0]/128.0f+eps)*F(gamma)[lane]*sig(F(z)[t*stride+pos]);
        F(y)[t*stride+pos]=output;
        barrier(CLK_LOCAL_MEM_FENCE);
        if(xq){
            buf[lane]=output;scale[lane]=fabs(output);
            uint sub=lane%32;
            barrier(CLK_LOCAL_MEM_FENCE);
            for(uint k=16;k;k>>=1){
                if(sub<k){
                    scale[lane]=fmax(scale[lane],scale[lane+k]);
                    buf[lane]+=buf[lane+k];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            __global char *b=(__global char*)xq+36*(((t-begin)*stride+pos)/32);
            float d=fmin(scale[lane-sub]/127.0f,65504.0f);
            b[2*2+sub]=d>0?convert_char(clamp(round(output/d),-127.0f,127.0f)):0;
            if(!sub){
                vstore_half_rte(d,0,(__global half*)b);
                vstore_half_rte(clamp(buf[lane],-65504.0f,65504.0f),1,(__global half*)b);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if(keep||!z)for(uint i=0;i<128;i++)F(state)[i*stride+pos]=s[i];
}

// Each of four 128-lane slices retains 32 state values per lane, one
// original partial sum. All work items participate in every local barrier.
__kernel void arc_step_sliced(ulong state,ulong h,uint channels,ulong gate,ulong beta,ulong z,ulong gamma,
                              float eps,ulong y,uint hk,uint hv,uint count,ulong keep,uint begin,ulong xq){
    uint head=get_group_id(0),id=get_local_id(0),lane=id%128,base=(id/128)*32;
    uint q=(head%hk)*128,stride=hv*128,pos=head*128+lane;
    int limit=keep?*((__global const int*)keep):(int)count;
    if(limit<1||limit>(int)count)return;
    float s[32];
    __local float dots[512],buf[128],scale[128];
    #pragma unroll
    for(uint i=0;i<32;i++)s[i]=F(state)[(base+i)*stride+pos];
    for(uint t=0;t<(uint)limit;t++){
        __global const float *in=F(h)+t*channels;
        float decay=exp(F(gate)[t*hv+head]);
        float part=0;
        #pragma unroll
        for(uint i=0;i<32;i++)part=fma(s[i],in[hk*128+q+base+i],part);
        dots[id]=part;
        barrier(CLK_LOCAL_MEM_FENCE);
        float guess=dots[lane]+dots[lane+128]+dots[lane+256]+dots[lane+384];
        float delta=(in[hk*256+pos]-decay*guess)*F(beta)[t*hv+head];
        barrier(CLK_LOCAL_MEM_FENCE);
        float val=0;
        #pragma unroll
        for(uint i=0;i<32;i++){
            s[i]=fma(s[i],decay,in[hk*128+q+base+i]*delta);
            val=fma(s[i],in[q+base+i],val);
        }
        if(t<begin)continue;
        dots[id]=val;
        barrier(CLK_LOCAL_MEM_FENCE);
        float v=(dots[lane]+dots[lane+128]+dots[lane+256]+dots[lane+384])*rsqrt(128.0f);
        if(!z){
            if(id<128)F(y)[t*stride+pos]=v;
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }
        if(id<128)buf[lane]=v*v;
        tree(buf,id,128);
        float result=v*rsqrt(buf[0]/128.0f+eps)*F(gamma)[lane]*sig(F(z)[t*stride+pos]);
        if(id<128)F(y)[t*stride+pos]=result;
        barrier(CLK_LOCAL_MEM_FENCE);
        if(xq){
            if(id<128){buf[lane]=result;scale[lane]=fabs(result);}
            uint sub=lane%32;
            barrier(CLK_LOCAL_MEM_FENCE);
            for(uint k=16;k;k>>=1){
                if(id<128 && sub<k){
                    scale[lane]=fmax(scale[lane],scale[lane+k]);
                    buf[lane]+=buf[lane+k];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if(id<128){
                __global char *b=(__global char*)xq+36*(((t-begin)*stride+pos)/32);
                float d=fmin(scale[lane-sub]/127.0f,65504.0f);
                b[4+sub]=d>0?convert_char(clamp(round(result/d),-127.0f,127.0f)):0;
                if(!sub){
                    vstore_half_rte(d,0,(__global half*)b);
                    vstore_half_rte(clamp(buf[lane],-65504.0f,65504.0f),1,(__global half*)b);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if(keep||!z){
        #pragma unroll
        for(uint i=0;i<32;i++)F(state)[(base+i)*stride+pos]=s[i];
    }
}
