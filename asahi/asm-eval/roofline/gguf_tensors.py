#!/usr/bin/env python3
"""Parse only the GGUF header (metadata + tensor infos) and dump tensors with byte sizes."""
import struct, sys, json
# ggml type -> (block elems, block bytes)
T = {0:("F32",1,4),1:("F16",1,2),2:("Q4_0",32,18),3:("Q4_1",32,20),6:("Q5_0",32,22),7:("Q5_1",32,24),
     8:("Q8_0",32,34),9:("Q8_1",32,36),10:("Q2_K",256,84),11:("Q3_K",256,110),12:("Q4_K",256,144),
     13:("Q5_K",256,176),14:("Q6_K",256,210),15:("Q8_K",256,292),16:("IQ2_XXS",256,66),17:("IQ2_XS",256,74),
     18:("IQ3_XXS",256,98),19:("IQ1_S",256,50),20:("IQ4_NL",32,18),21:("IQ3_S",256,110),22:("IQ2_S",256,82),
     23:("IQ4_XS",256,136),24:("I8",1,1),25:("I16",1,2),26:("I32",1,4),27:("I64",1,8),28:("F64",1,8),29:("IQ1_M",256,56),30:("BF16",1,2)}
f = open(sys.argv[1], "rb")
def rd(fmt): s = struct.calcsize(fmt); return struct.unpack("<"+fmt, f.read(s))
def rstr(): (n,) = rd("Q"); return f.read(n).decode("utf8", "replace")
def rval(t):
    if t in (0,1): return rd("B" if t==0 else "b")[0]
    if t in (2,3): return rd("H" if t==2 else "h")[0]
    if t in (4,5): return rd("I" if t==4 else "i")[0]
    if t == 6: return rd("f")[0]
    if t == 7: return rd("?")[0]
    if t == 8: return rstr()
    if t == 9:
        (et,) = rd("I"); (n,) = rd("Q")
        return [rval(et) for _ in range(n)] if n < 64 else ("<array %d of type %d>" % (n, et), [rval(et) for _ in range(n)])[0]
    if t in (10,11): return rd("Q" if t==10 else "q")[0]
    if t == 12: return rd("d")[0]
    raise ValueError(t)
magic, ver = rd("I")[0], rd("I")[0]
(nt,) = rd("Q"); (nkv,) = rd("Q")
meta = {}
for _ in range(nkv):
    k = rstr(); (t,) = rd("I"); meta[k] = rval(t)
tensors = []
for _ in range(nt):
    name = rstr(); (nd,) = rd("I"); dims = rd("Q"*nd); (tt,) = rd("I"); (off,) = rd("Q")
    tn, be, bb = T[tt]; ne = 1
    for d in dims: ne *= d
    tensors.append(dict(name=name, dims=list(dims), type=tn, bytes=ne // be * bb))
json.dump(dict(meta={k: v for k, v in meta.items() if not isinstance(v, list) or len(v) < 64}, tensors=tensors), sys.stdout, indent=0)
