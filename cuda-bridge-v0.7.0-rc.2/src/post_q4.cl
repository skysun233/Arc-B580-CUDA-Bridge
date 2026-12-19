// Four-stream residual update, PLE and QSA activation.
__kernel void arc_post(uint op,ulong a,ulong b,ulong c,ulong d,ulong e,ulong f,ulong g,uint width,float scale){
    uint i=get_global_id(0),row=get_group_id(1);
    if(op==19){
        uint j=row*8192+i;
        float w=2.0f*sig(scale*F(c)[row*4+i/2048]);
        F(d)[j]=fma(F(b)[row*2048+i%2048],w,F(a)[j]);
    }else if(op==22){
        F(c)[i]=F(a)[i%2048]*F(b)[i/2048];
    }else if(op==23){
        float v=0;
        for(int k=0;k<4;k++){
            float z=k==3?F(b)[i]:F(a)[i*9+k*3];
            v+=z*vload_half(i*4+k,(__global const half*)c);
        }
        v=v/(1.0f+exp(-v));
        F(f)[i]=v;
        F(g)[i]=F(d)[i]+(F(e)[i]+v);
    }else if(op==24){
        for(int k=0;k<8;k++)F(a)[9*i+k]=F(a)[9*i+k+1];
        F(a)[9*i+8]=F(b)[i];
    }else if(op==25){
        F(c)[i]=F(a)[i]*sig(F(b)[(i/width*2+1)*width+i%width]);
    }
}
// Reconstruct CUDA's two reductions in order, including virtual warp lanes.
__kernel void arc_rowstats(ulong a,ulong b,ulong outp,uint width,float factor,uint gate){
    uint t=get_local_id(0),r=get_group_id(0),row=r+get_group_id(1)*get_num_groups(0),n=gate?512:1024;
    __local float buf[1024];
    for(uint j=t;j<n;j+=128){
        float z=0;
        for(uint i=j;i<width;i+=n){
            float x=F(a)[row*width+i];
            z+=x*(gate?F(b)[row*width+i]:x);
        }
        buf[j]=z;
    }
    for(uint s=16;s;s/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        for(uint j=t;j<n;j+=128)if((j%32)<s)buf[j]+=buf[j+s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float lane=t<n/32?buf[t*32]:0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(t<32)buf[t]=lane;
    tree(buf,t,32);
    if(gate){
        if(!t){
            float v=factor*buf[0];
            F(outp)[r]=sig(sign(v)*sqrt(fmax(fabs(v),1.e-6f)));
        }
    }else{
        float k=rsqrt(buf[0]/(float)width+factor);
        for(uint i=t;i<width;i+=128)F(outp)[row*width+i]=(k*F(a)[row*width+i])*F(b)[r*width+i];
    }
}
__kernel void arc_logits(ulong logits,uint n,uint offset,ulong val,ulong ids,uint per){
    uint row=get_group_id(1),t=get_local_id(0),b=get_group_id(0);
    __global const float *x=F(logits)+(ulong)row*n;
    __local float v[128];__local uint index[128];
    if(per){
        int bad=0;
        for(uint j=b*per+t;j<min(n,(b+1)*per);j+=128)bad|=!isfinite(x[j]);
        v[t]=(float)bad;
        tree(v,t,128);
        if(!t)ARCI(ids)[row*16+b]=v[0]>0;
    }else{
        uint id=n;float best=-INFINITY;
        for(uint j=t;j<n;j+=128)if(x[j]>best){best=x[j];id=j;}
        v[t]=best;index[t]=id;
        for(uint s=64;s;s/=2){
            barrier(CLK_LOCAL_MEM_FENCE);
            if(t<s&&(v[t+s]>v[t]||(v[t+s]==v[t]&&index[t+s]<index[t]))){
                v[t]=v[t+s];index[t]=index[t+s];
            }
        }
        if(!t){
            if(val)F(val)[row]=v[0];
            ARCI(ids)[row]=offset+(index[0]==n?0:index[0]);
        }
    }
}
