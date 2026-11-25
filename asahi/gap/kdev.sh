#!/bin/sh
# print median device us/call per kernel from kbench stderr
"$@" 2>&1 | awk '/^KB /{name=$2; next} /asahi profile pos=/{ if(name!=""){ for(i=1;i<=NF;i++) if($i ~ /^device_ms=/){split($i,kv,"="); v[name]=v[name] " " kv[2]} ; name=""} } END{for(k in v){n=split(v[k],a," "); asort(a); printf "%-8s device %.1f us/call (median of %d)\n",k,a[int((n+1)/2)]*1000/(ENVIRON["REPS"]?ENVIRON["REPS"]:4),n}}'
