__kernel void arc_conv_saved(ulong history,ulong hs,ulong qkv,ulong qs,uint width,ulong keep){
    int n=*ARCI(keep);
    uint c=get_global_id(0),layer=get_group_id(1);
    if(n<=0||c>=width)return;
    __global float *p=F(history)+hs*layer+3*c;
    for(int j=0;j<3;j++){
        int a=n+j;
        p[j]=a<3?p[a]:F(qkv)[qs*layer+(a-3)*width+c];
    }
}
__kernel void arc_copy_sel(ulong dst,ulong src,ulong stride,ulong which,ulong n){
    int row=*ARCI(which);
    if(row<0)return;
    for(ulong j=get_global_id(0);j<n;j+=get_global_size(0))F(dst)[j]=F(src)[row*stride+j];
}
