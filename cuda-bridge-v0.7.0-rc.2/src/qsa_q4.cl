// Native Q4-lite text path. Positions may be remapped by the model's mRoPE table.
inline float2 arc_rot(float a,float b,uint j,int pos,ulong tab,float theta,float freq,float amp){
    int position=tab?ARCI(tab)[pos*3+j%3]:pos;
    float angle=(float)position*pown(theta,(int)j)*freq;
    float c=amp*cos(angle),s=amp*sin(angle);
    return (float2)(fma(a,c,-b*s),fma(a,s,b*c));
}
__kernel void arc_rope(ulong x,uint stride,ulong gamma,ulong dst,uint n,uint rot,float eps,float theta,float freq,
                       float amp,ulong positions,ulong tab){
    uint r=get_group_id(0),t=get_local_id(0);
    __local float sq[128];
    float a=F(x)[r*stride+t],b=n==256?F(x)[r*stride+128+t]:0;
    sq[t]=a*a+b*b;
    tree(sq,t,128);
    float k=rsqrt(sq[0]/n+eps);
    if(t<rot/2){
        float hi=F(x)[r*stride+t+rot/2];
        float2 cs=arc_rot(k*a*F(gamma)[t],k*hi*F(gamma)[t+rot/2],t,ARCI(positions)[r],tab,theta,freq,amp);
        F(dst)[r*n+t]=cs.x;F(dst)[r*n+t+rot/2]=cs.y;
    }else if(t>=rot)F(dst)[r*n+t]=k*a*F(gamma)[t];
    if(n==256)F(dst)[r*n+128+t]=k*b*F(gamma)[128+t];
}
// One group covers two adjacent 64-element blocks. Round scales before quantization.
__kernel void arc_kv(ulong kq,ulong vq,ulong ks,ulong vs,ulong table,ulong step,ulong kin,ulong vin,
                     uint page,uint step_stride,uint stride){
    uint id=get_group_id(0),t=get_local_id(0),tk=get_group_id(1);
    uint isv=id/4,h=(id/2)%2,g=(id%2)*2+t/64;
    int pos=step?ARCI(step)[tk*step_stride]:step_stride+tk;
    if(pos<0)return;
    int pg=ARCI(table)[pos/page];
    if(pg<0)return;
    uint row=(pg*2+h)*page+(pos%page);
    float x=F(isv?vin:kin)[tk*stride+h*256+g*64+t%64];
    __local float z[128];__local half scale[2];
    z[t]=fabs(x);
    for(uint j=32;j;j/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(t%64<j)z[t]=fmax(z[t],z[t+j]);
    }
    if(!(t%64))vstore_half_rte(z[t]/127.0f,t/64,scale);
    barrier(CLK_LOCAL_MEM_FENCE);
    float d=vload_half(t/64,scale);
    if(!(t%64))vstore_half_rte(d,row*4+g,(__global half*)(isv?vs:ks));
    ((__global char*)(isv?vq:kq))[row*256+g*64+t%64]=d>0?(char)clamp(convert_int_rte(x/d),-127,127):0;
}
__kernel void arc_index(ulong raw,ulong steps,uint stride,uint nsteps,int base,ulong gamma,float eps,
                        ulong tail,ulong dead,ulong pooled,ulong last,uint cells,float theta,float freq,float amp,ulong tab){
    uint t=get_local_id(0);
    __local half halfbuf[128];
    __local float sq[128];
    for(uint j=0;j<nsteps;j++){
        int pos=ARCI(steps)[j*stride];
        if(pos<0||pos>=(int)cells)continue;
        int slot=pos%4,b=pos/4;
        vstore_half_rte(F(raw)[j*128+t],t,halfbuf);
        float x=vload_half(t,halfbuf);
        if(slot<3)F(tail)[slot*128+t]=x;
        if(!pos||slot==3){
            float mean=!pos?x:(((F(tail)[t]+F(tail)[128+t])+F(tail)[256+t])+x)*0.25f;
            sq[t]=mean*mean;tree(sq,t,128);
            float y=rsqrt(sq[0]/128+eps)*mean*F(gamma)[t];
            barrier(CLK_LOCAL_MEM_FENCE);
            sq[t]=y;
            barrier(CLK_LOCAL_MEM_FENCE);
            int rpos=pos?base+4*b:0;
            if(t<64){
                int pair=t%32;
                float2 cs=arc_rot(sq[pair],sq[pair+32],pair,rpos,pos?tab:0,theta,freq,amp);
                y=t<32?cs.x:cs.y;
            }
            F(pooled)[b*128+t]=y;
            if(!pos)F(dead)[t]=y;
            else{
                F(pooled)[(b+1)*128+t]=F(dead)[t];
                if(!t)*ARCI(last)=rpos;
            }
        }
        barrier(CLK_GLOBAL_MEM_FENCE|CLK_LOCAL_MEM_FENCE);
    }
}
__kernel void arc_score(ulong pool,ulong dead,ulong query,ulong steps,uint qi,uint maxb,ulong result){
    uint t=get_local_id(0);
    qi+=get_group_id(1);
    int nb=ARCI(steps)[qi*4+2],nk=ARCI(steps)[qi*4+1];
    __local float sums[128];
    for(int b=get_group_id(0);b<=nb&&b<(int)maxb;b+=get_num_groups(0)){
        uint lane=t%32,h=t/32;
        __global float *key=b==nb?F(dead):F(pool)+128*b;
        float4 x=vload4(lane,key),q=vload4(lane,F(query)+512*qi+128*h);
        float dotp=x.x*q.x;
        dotp=fma(x.y,q.y,dotp);dotp=fma(x.z,q.z,dotp);dotp=fma(x.w,q.w,dotp);
        sums[t]=dotp;
        for(int s=16;s;s>>=1){
            barrier(CLK_LOCAL_MEM_FENCE);
            if(lane<s)sums[t]+=sums[t+s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if(!t){
            float sum=0;
            for(int j=0;j<4;j++)sum+=fmax(0.0f,sums[32*j]);
            F(result)[qi*maxb+b]=sum+((b==nb&&nk%4)?1.e9f:0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
// Scores are non-negative. Select the threshold by weighted radix, then emit in time order.
__kernel void arc_top(ulong scores,ulong steps,uint maxb,uint cap,ulong outp){
    uint t=get_local_id(0),r=get_group_id(0);
    int n=ARCI(steps)[4*r+1],nb=ARCI(steps)[4*r+2],width=ARCI(steps)[4*r+3];
    __global int *dst=ARCI(outp)+r*cap;
    if(n<=width){
        for(int i=t;i<n;i+=128)dst[i]=i;
        return;
    }
    __local uint hist[256],prefix,above;
    if(!t)prefix=above=0;
    __global float *x=F(scores)+r*maxb;
    for(int shift=24;shift>=0;shift-=8){
        hist[t]=hist[t+128]=0;
        barrier(CLK_LOCAL_MEM_FENCE);
        uint mask=shift==24?0:0xffffffffU<<(shift+8);
        for(int b=t;b<=nb;b+=128){
            uint code=as_uint(fmax(x[b],0.0f));
            if((code&mask)==prefix)atomic_add(&hist[(code>>shift)&255],(uint)min(4,n-b*4));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if(!t){
            for(int j=255;j>=0;j--){
                if(above+hist[j]>=(uint)width){prefix|=(uint)j<<shift;break;}
                above+=hist[j];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!t){
        int emit=0,remain=width-above;
        for(int b=0;b<=nb;b++){
            uint code=as_uint(fmax(x[b],0.0f));
            if(code<prefix)continue;
            int len=min(4,n-b*4);
            if(code==prefix){len=min(len,remain);remain-=len;}
            for(int j=0;j<len;j++)dst[emit++]=b*4+j;
        }
    }
}
inline float arc_q8_at(ulong vals,ulong scales,int row,uint t){
    return ((__global const char*)vals)[256*row+t]*vload_half(4*row+t/64,(__global const half*)scales);
}
__kernel void arc_chunk(ulong q,ulong kq,ulong vq,ulong ks,ulong vs,ulong table,ulong ids,ulong steps,
                        uint page,float scale,ulong acc,ulong pm,ulong pl,uint chunks,uint cap,uint stride){
    uint r=get_group_id(1),t=get_local_id(0),slot=get_group_id(0),h=(slot%8)+(slot/chunks/8)*8;
    int first=((slot/8)%chunks)*64,n=min(64,ARCI(steps)[4*r+3]-first);
    uint place=r*stride+slot;
    if(n<=0){
        if(!t){F(pm)[place]=-FLT_MAX;F(pl)[place]=0;}
        return;
    }
    __local int rows[64];
    __local float logits[64],tmp[128];
    if(t<(uint)n){
        int cell=ARCI(ids)[r*cap+first+t];
        int pg=ARCI(table)[cell/page];
        rows[t]=pg<0?-1:(int)((pg*2+h/8)*page+(cell%page));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const float *query=F(q)+r*4096+h*256;
    for(int start=0;start<n;start+=4){
        int i=start+t/32;
        uint lane=t%32;
        float z=0.0f;
        if(i<n&&rows[i]>=0)for(uint j=lane*8;j<lane*8+8;j++)
            z=fma(arc_q8_at(kq,ks,rows[i],j),query[j],z);
        tmp[t]=z;
        for(int step=16;step;step/=2){
            barrier(CLK_LOCAL_MEM_FENCE);
            if(lane<(uint)step)tmp[t]+=tmp[t+step];
        }
        if(!lane&&i<n)logits[i]=rows[i]<0?-FLT_MAX:tmp[t]*scale;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!t){
        float m=-FLT_MAX,l=0;
        for(int j=0;j<n;j++)m=fmax(m,logits[j]);
        for(int j=0;j<n;j++){
            float v=rows[j]<0?0:exp(logits[j]-m);
            logits[j]=v;l+=v;
        }
        F(pm)[place]=m;F(pl)[place]=l;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float lo=0,hi=0;
    for(int i=0;i<n;i++)if(rows[i]>=0){
        lo=fma(logits[i],arc_q8_at(vq,vs,rows[i],t),lo);
        hi=fma(logits[i],arc_q8_at(vq,vs,rows[i],128+t),hi);
    }
    uint offset=r*stride+slot*256;
    F(acc)[offset+t]=lo;F(acc)[offset+128+t]=hi;
}
__kernel void arc_merge(ulong acc,ulong pm,ulong pl,uint chunks,ulong dst,uint stride){
    uint h=get_group_id(0),r=get_group_id(1),t=get_local_id(0),first=h/8*chunks*8+h%8;
    float m=-FLT_MAX,l=0,lo=0,hi=0;
    for(uint i=0;i<chunks;i++)m=fmax(m,F(pm)[r*stride+first+8*i]);
    for(uint i=0;i<chunks;i++){
        uint id=first+i*8;
        float s=F(pm)[r*stride+id];
        if(s==-FLT_MAX)continue;
        float w=exp(s-m);
        l=fma(w,F(pl)[r*stride+id],l);
        lo=fma(w,F(acc)[r*stride+id*256+t],lo);
        hi=fma(w,F(acc)[r*stride+id*256+128+t],hi);
    }
    F(dst)[r*4096+h*256+t]=l>0?lo/l:0;
    F(dst)[r*4096+h*256+t+128]=l>0?hi/l:0;
}
