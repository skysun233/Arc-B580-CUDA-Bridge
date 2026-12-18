/* Bounded single-entry PTX -> OpenCL C -> native Level Zero module.
   Never include arbitrary text from a PTX source in the compiler input. */
#include <ctype.h>
#include <stdarg.h>
#include "ocl_to_zebin.c"
#define PTX_CAP 262144
typedef struct {
    const char *p;
    char tok[160], name[160], params[MAX_KERNEL_ARGS][160];
    unsigned argc; uint8_t sizes[MAX_KERNEL_ARGS];
    char regs[384][64]; unsigned nr;
    char out[PTX_CAP]; size_t pos;
} Ptx;

static int emit7(Ptx *t,const char *fmt,...) {
    va_list a; va_start(a,fmt);
    int n=vsnprintf(t->out+t->pos,PTX_CAP-t->pos,fmt,a); va_end(a);
    if(n<0 || (size_t)n>=PTX_CAP-t->pos) return 0;
    t->pos+=(size_t)n; return 1;
}
static int word7(int c){return isalnum((unsigned char)c)||c=='.'||c=='%'||c=='_'||c=='$';}
static int next7(Ptx *t){
    const char *p=t->p;
    for(;;){
        while(isspace((unsigned char)*p)) p++;
        if(!strncmp(p,"//",2)){while(*p && *p!='\n')p++; continue;}
        if(!strncmp(p,"/*",2)){p=strstr(p+2,"*/");if(!p)return 0;p+=2;continue;}
        break;
    }
    const char *q=p;
    if(word7(*q))while(word7(*q))q++;
    else if(*q)q++;
    if((size_t)(q-p)>=sizeof(t->tok))return 0;
    memcpy(t->tok,p,q-p);t->tok[q-p]=0;t->p=q;return 1;
}
#define IS7(s) (strcmp(t->tok,(s))==0)
#define NEED7(x) do{if(!(x))return 0;}while(0)
#define TAKE7(s) NEED7(IS7(s)&&next7(t))
static int digits7(const char *p){
    if(!*p)return 0;
    while(*p)if(!isdigit((unsigned char)*p++))return 0;
    return 1;
}
static int operand7(Ptx *t,char *dst,int source){
    for(unsigned i=0;i<t->nr;i++)if(IS7(t->regs[i])){
        snprintf(dst,64,"r%u",i);return next7(t);
    }
    if(!source)return 0;
    const char *special[]={"%tid.","%ntid.","%ctaid.","%nctaid."};
    const char *fun[]={"get_local_id","get_local_size","get_group_id","get_num_groups"};
    for(int i=0;i<4;i++){
        size_t n=strlen(special[i]);
        if(!strncmp(t->tok,special[i],n)&&strlen(t->tok)==n+1&&strchr("xyz",t->tok[n])){
            snprintf(dst,64,"((uint)%s(%d))",fun[i],t->tok[n]-'x');return next7(t);
        }
    }
    if(digits7(t->tok) && strlen(t->tok)<=10 && strtoull(t->tok,NULL,10)<=UINT32_MAX){
        snprintf(dst,64,"%luU",strtoul(t->tok,NULL,10));return next7(t);
    }
    return 0;
}
static int translate7(Ptx *t) {
    NEED7(next7(t));
    if(IS7(".version")){NEED7(next7(t)&&word7(*t->tok)&&next7(t));}
    if(IS7(".target")){NEED7(next7(t)&&!strncmp(t->tok,"sm_",3)&&next7(t));}
    if(IS7(".address_size")){NEED7(next7(t));TAKE7("64");}
    if(IS7(".visible"))NEED7(next7(t));
    TAKE7(".entry");NEED7(word7(*t->tok));
    strcpy(t->name,t->tok);NEED7(next7(t));TAKE7("(");
    NEED7(emit7(t,"#pragma OPENCL FP_CONTRACT OFF\n__kernel void arc_ptx("));
    while(!IS7(")")){
        TAKE7(".param");NEED7(t->argc<MAX_KERNEL_ARGS);
        unsigned i=t->argc++;
        const char *type=IS7(".u64")||IS7(".b64")?"ulong":IS7(".u32")||IS7(".b32")?"uint":IS7(".f32")?"float":NULL;
        NEED7(type); t->sizes[i]=strcmp(type,"ulong")==0?8:4;
        NEED7(emit7(t,"%s%s a%u",i?",":"",type,i));
        NEED7(next7(t)&&word7(*t->tok));strcpy(t->params[i],t->tok);NEED7(next7(t));
        if(!IS7(")")){TAKE7(",");}
    }
    TAKE7(")");TAKE7("{");NEED7(emit7(t,"){\n"));
    char end[160]={0};int ended=0;
    while(!IS7("}")){
        NEED7(*t->tok);
        if(end[0]&&IS7(end)){NEED7(next7(t));TAKE7(":");TAKE7("ret");TAKE7(";");NEED7(IS7("}"));ended=1;break;}
        if(IS7(".reg")){
            NEED7(next7(t));
            const char *ty=IS7(".b64")||IS7(".u64")?"ulong":IS7(".b32")||IS7(".u32")?"uint":IS7(".f32")?"float":IS7(".pred")?"int":NULL;
            NEED7(ty&&next7(t)&&t->tok[0]=='%'&&strlen(t->tok)<50);
            char base[64];strcpy(base,t->tok); NEED7(next7(t));
            int many=IS7("<");unsigned n=1;
            if(many){NEED7(next7(t)&&digits7(t->tok)&&strlen(t->tok)<=3);
                n=(unsigned)atoi(t->tok);NEED7(next7(t));TAKE7(">");}
            NEED7(n&&n<=384-t->nr);TAKE7(";");
            for(unsigned i=0;i<n;i++){
                unsigned j=t->nr++;
                if(many)snprintf(t->regs[j],64,"%s%u",base,i);else strcpy(t->regs[j],base);
                NEED7(emit7(t,"%s r%u;\n",ty,j));
            }continue;
        }
        if(IS7("ret")){NEED7(next7(t));TAKE7(";");NEED7(emit7(t,"return;\n"));continue;}
        char d[64],a[64],b[64],c[64],op[160];strcpy(op,t->tok);NEED7(next7(t));
#define OP7(x) (strcmp(op,x)==0)
        if(OP7("@")){
            int inv=IS7("!");if(inv)NEED7(next7(t));
            NEED7(operand7(t,a,0));
            if(IS7("bra")){NEED7(!end[0]&&next7(t)&&word7(*t->tok));strcpy(end,t->tok);}
            else NEED7(IS7("ret"));
            NEED7(next7(t));TAKE7(";");
            NEED7(emit7(t,"if(%s%s)return;\n",inv?"!":"",a));continue;
        }
        if(OP7("st.global.f32")||OP7("st.global.u32")){
            TAKE7("[");NEED7(operand7(t,d,0));TAKE7("]");TAKE7(",");NEED7(operand7(t,a,0));
            NEED7(emit7(t,"*(__global %s*)(%s)=%s;\n",OP7("st.global.f32")?"float":"uint",d,a));
        }else{
            NEED7(operand7(t,d,0));TAKE7(",");
            if(OP7("ld.param.u64")||OP7("ld.param.u32")||OP7("ld.param.f32")){
                TAKE7("[");unsigned i=0;while(i<t->argc&&!IS7(t->params[i]))i++;
                NEED7(i<t->argc&&t->sizes[i]==(OP7("ld.param.u64")?8:4)&&next7(t));TAKE7("]");
                NEED7(emit7(t,"%s=%sa%u;\n",d,t->sizes[i]==8?"(ulong)":"",i));
            }else if(OP7("ld.global.f32")||OP7("ld.global.u32")){
                TAKE7("[");NEED7(operand7(t,a,0));TAKE7("]");
                NEED7(emit7(t,"%s=*(__global %s*)(%s);\n",d,OP7("ld.global.f32")?"float":"uint",a));
            }else{
                NEED7(operand7(t,a,1));
                if(OP7("mov.u32")||OP7("mov.u64")||OP7("cvta.to.global.u64")||OP7("cvt.u64.u32"))
                    NEED7(emit7(t,"%s=%s;\n",d,a));
                else{
                    TAKE7(",");NEED7(operand7(t,b,1));
                    if(OP7("mad.lo.u32")||OP7("mad.lo.s32")||OP7("fma.rn.f32")){
                        TAKE7(",");NEED7(operand7(t,c,1));
                        NEED7(emit7(t,OP7("fma.rn.f32")?"%s=fma(%s,%s,%s);\n":"%s=%s*%s+%s;\n",d,a,b,c));
                    }else if(OP7("mul.wide.u32"))NEED7(emit7(t,"%s=(ulong)%s*%s;\n",d,a,b));
                    else if(OP7("shl.b64"))NEED7(emit7(t,"%s=((uint)%s>=64U)?0UL:((ulong)%s<<(uint)%s);\n",d,b,a,b));
                    else if(OP7("setp.ge.u64"))NEED7(emit7(t,"%s=(ulong)%s>=(ulong)%s;\n",d,a,b));
                    else{
                        const char *sym=OP7("add.u64")||OP7("add.s64")||OP7("add.f32")||OP7("add.rn.f32")||OP7("add.u32")?"+":OP7("mul.f32")||OP7("mul.rn.f32")||OP7("mul.lo.u32")?"*":OP7("setp.ge.u32")?">=":OP7("setp.lt.u32")?"<":NULL;
                        NEED7(sym&&emit7(t,"%s=%s%s%s;\n",d,a,sym,b));
                    }
                }
            }
        }
        TAKE7(";");
    }
    TAKE7("}");NEED7(!*t->tok&&(!end[0]||ended));
    return emit7(t,"}\n");
}
static int load_ptx7(void **out,const char *src){
    Ptx *t=calloc(1,sizeof(*t));if(!t)return CUDA_ERROR_OUT_OF_MEMORY;
    t->p=src;int rc=CUDA_ERROR_NOT_SUPPORTED;
    uint8_t *bin=NULL;size_t size=0;
    if(!translate7(t))goto finish;
    unsigned i=0;while(i<MODULE_LIMIT&&g_modules[i].used)i++;
    if(i==MODULE_LIMIT){rc=CUDA_ERROR_OUT_OF_MEMORY;goto finish;}
    if(arc_compile_ocl(t->out,&bin,&size)){rc=CUDA_ERROR_INVALID_IMAGE;goto finish;}
    ze_module_desc_t desc={.stype=ZE_STRUCTURE_TYPE_MODULE_DESC,.format=ZE_MODULE_FORMAT_NATIVE,.inputSize=size,.pInputModule=bin};
    ze_module_handle_t mod=NULL;
    rc=map_ze_result(g_ze.zeModuleCreate(g_context,g_device,&desc,&mod,NULL));
    if(!rc){
        ModuleSlot *m=&g_modules[i];memset(m,0,sizeof(*m));
        m->used=1;m->handle=mod;strcpy(m->entry,t->name);m->argc=t->argc;memcpy(m->sizes,t->sizes,sizeof(m->sizes));*out=m;
    }
finish:
    free(bin);free(t);return rc;
}
