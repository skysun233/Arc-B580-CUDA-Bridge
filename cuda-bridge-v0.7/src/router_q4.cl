// 256 lanes arranged into eight logical warps, independent of Intel subgroup width.
__kernel void arc_router_proj(ulong input,ulong weights,ulong output,uint width,uint ldx,uint ldy){
    uint lane=get_local_id(0),r=get_group_id(0),t=get_group_id(1);
    float sum=0;
    for(uint j=lane*2;j<width;j+=512){
        sum=fma(F(input)[t*ldx+j],matrix(weights,0,r*width+j),sum);
        sum=fma(F(input)[t*ldx+j+1],matrix(weights,0,r*width+j+1),sum);
    }
    __local float pieces[256],totals[32];
    pieces[lane]=sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint k=16;k;k/=2){
        if((lane%32)<k)pieces[lane]+=pieces[lane+k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane<32)totals[lane]=lane<8?pieces[32*lane]:0;
    tree(totals,lane,32);
    if(!lane)F(output)[t*ldy+r]=totals[0];
}
// Stable descending rank for 256 experts, ascending expert number on equal logits.
__kernel void arc_router_top(ulong logits,ulong ids,ulong probs,uint mode){
    uint t=get_group_id(0),i=get_local_id(0);
    __local float score[256],mx[256],val[8],tot[256];
    __local uint index[256];
    float x=F(logits)[t*256+i];
    mx[i]=x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint k=128;k;k/=2){
        if(i<k)mx[i]=fmax(mx[i],mx[i+k]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float e=exp(x-mx[0]);
    tot[i]=e;
    tree(tot,i,256);
    float rank=mode?x:e/tot[0];
    for(uint slot=0;slot<8;slot++){
        score[i]=rank;index[i]=i;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(uint k=128;k;k/=2){
            if(i<k&&(score[i+k]>score[i]||(score[i+k]==score[i]&&index[i+k]<index[i]))){
                index[i]=index[i+k];score[i]=score[i+k];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if(i==index[0]){
            ((__global int*)ids)[t*8+slot]=i;
            val[slot]=e;
            rank=-INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(i<8){
        float den=0;
        for(uint j=0;j<8;j++)den+=val[j];
        F(probs)[t*8+i]=val[i]/den;
    }
}
