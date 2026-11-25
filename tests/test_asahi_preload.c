/* Private startup planning/Metal-format hotlist checks; no model or GPU needed. */
#include "../ds4.c"
#include <assert.h>

static bool parse(const char *text,uint16_t (*list)[2],unsigned *n) {
    char path[]="asahi/preload-test-XXXXXX";
    int fd=mkstemp(path);assert(fd>=0);
    size_t len=strlen(text);assert(write(fd,text,len)==(ssize_t)len);close(fd);
    bool ok=ag_load_hotlist(path,list,n);unlink(path);return ok;
}
int main(void) {
    g_ds4_shape=DS4_SHAPE_FLASH;
    uint16_t (*list)[2]=calloc(DS4_N_LAYER*256,sizeof(*list));assert(list);
    unsigned n=0;assert(ag_load_hotlist(NULL,list,&n));
    assert(n==ds4_default_streaming_hotlist_flash_count);
    bool seen[DS4_MAX_LAYER][256]={0};
    for(unsigned i=0;i<n;i++) {
        assert(list[i][0]<DS4_N_LAYER&&list[i][1]<256&&!seen[list[i][0]][list[i][1]]);
        seen[list[i][0]][list[i][1]]=true;
    }
    assert(parse("# ds4 expert hotlist v1\n 3 4 900 0.25\n0 5 123\n3 4 7\n2 8 0\n",list,&n));
    assert(n==2&&list[0][0]==3&&list[0][1]==4&&list[1][0]==0&&list[1][1]==5);
    const char *bad[]={"43 4 1\n","0 256 1\n","1 2 nope\n","1\n","-1 2 3\n","1 2 -3\n","18446744073709551616 2 3\n"};
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);i++)assert(!parse(bad[i],list,&n));
    ds4_tensor t={.abs_offset=4096,.type=16,.dim={4096,2048,256}};
    ds4_asahi_seed r=ag_seed_matrix(&t,17,1);
    assert(r.cols==4096&&r.rows==2048&&r.bytes==2162688&&r.offset==4096+17*r.bytes);
    t.type=8;t.dim[1]=8192;
    r=ag_seed_matrix(&t,7,8);
    assert(r.rows==1024&&r.bytes==4456448&&r.offset==4096+7*r.bytes);
    t.type=0;t.dim[0]=16384;t.dim[1]=24;
    r=ag_seed_matrix(&t,0,1);assert(!r.cols&&r.bytes==16384*24*4);
    free(list);puts("PASS Asahi startup planning: built-in ranking, Metal hotlist format, validation, expert and grouped-matrix offsets");
    return 0;
}
