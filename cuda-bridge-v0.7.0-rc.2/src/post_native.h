static int post_launch(int op,unsigned gx,unsigned gy,void **args,void *stream){
    uint64_t a[12]={0};
    if(op==20||op==21){
        if(op==21){
            if(unpack_gdn(a,args,"pppf")||!gx||gx%4||gx>524288||gy!=1)return 1;
            a[4]=a[3];a[3]=2048;a[5]=1;
            if(!gr_valid(a[0],8192ull*gx)||!gr_valid(a[1],8192ull*gx)||!gr_valid(a[2],4ull*gx))return 1;
            return submit_gdn(22,a,"pppifi",gx,1,stream);
        }else if(unpack_gdn(a,args,"pppif")||a[3]!=2048||gx!=4)return 801;
        if(!gr_valid(a[0],32768ull*gy)||!gr_valid(a[1],32768)||!gr_valid(a[2],op==21?16:32768ull*gy))return 1;
        return submit_gdn(22,a,"pppifi",gx,gy,stream);
    }
    if(op==26||op==27){
        if(unpack_gdn(a,args,op==26?"piiippp":"piip")||!a[1]||a[1]>1048576||!a[2])return 1;
        if(!gr_valid(a[0],4*a[1]*gy))return 1;
        if(op==26){
            a[2]=a[3];a[3]=a[5];a[4]=a[6];a[5]=0;
            if((a[3]&&!gr_valid(a[3],4ull*gy))||!gr_valid(a[4],4ull*gy))return 1;
            gx=1;
        }else{
            if(gx!=16||!gr_valid(a[3],64ull*gy)||a[2]!=(a[1]+15)/16)return 1;
            a[4]=a[3];a[5]=a[2];a[2]=a[3]=0;
        }
        return submit_gdn(23,a,"piippi",gx,gy,stream);
    }
    a[0]=op;
    if(op==19){
        if(unpack_gdn(a+1,args,"ppppiif")||a[5]!=2048||a[6]!=4)return 801;
        if(!gr_valid(a[1],32768ull*gy)||!gr_valid(a[2],8192ull*gy)||!gr_valid(a[3],16ull*gy)||!gr_valid(a[4],32768ull*gy))return 1;
        a[9]=a[7];a[5]=a[6]=a[7]=0;
    }else if(op==22){
        if(unpack_gdn(a+1,args,"ppp")||!gr_valid(a[1],8192)||!gr_valid(a[2],16)||!gr_valid(a[3],32768))return 1;
    }else if(op==23){
        if(unpack_gdn(a+1,args,"ppppppp")||!gr_valid(a[1],9*32768))return 1;
        for(int k=2;k<=7;k++)if(!gr_valid(a[k],k==3?65536:32768))return 1;
    }else if(op==24){
        if(unpack_gdn(a+1,args,"pp")||!gr_valid(a[1],9*32768)||!gr_valid(a[2],32768))return 1;
    }else if(op==25){
        if(unpack_gdn(a+1,args,"pppii")||!a[4]||a[4]%16||a[4]>128||a[5]!=256||gx!=a[4])return 801;
        if(!gr_valid(a[1],gx*1024)||!gr_valid(a[2],gx*2048)||!gr_valid(a[3],gx*1024))return 1;
        a[8]=a[5];a[4]=a[5]=0;
    }else return 801;
    if(op!=19&&gy!=1)return 801;
    return submit_gdn(21,a,"ipppppppif",op==25?gx*2:64,gy,stream);
}
