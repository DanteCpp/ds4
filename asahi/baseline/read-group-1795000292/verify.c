#include "ds4.h"
#include <stdio.h>
#include <stdlib.h>
int __real_ds4_session_eval(ds4_session *,int,char *,size_t);
int __wrap_ds4_session_eval(ds4_session *s,int t,char *err,size_t len){
    int rc=__real_ds4_session_eval(s,t,err,len);
    if(rc)return rc;
    static float row[129280];
    static FILE *fp;
    if(!fp)fp=fopen(getenv("ROW_FILE"),"wb");
    if(!fp || ds4_session_copy_logits(s,row,129280)!=129280 || fwrite(row,sizeof(row),1,fp)!=1)abort();
    return 0;
}
