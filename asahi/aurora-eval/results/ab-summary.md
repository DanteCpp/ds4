| bench | shape/op | pinned 26.2.5 median us (min-max) | aurora median us (min-max) | aurora/pinned |
|---|---|---:|---:|---:|
| bench-compressor | pair512 | 44.69 (44.66-44.91) n=6 | 44.72 (44.62-44.77) n=6 | 1.001 |
| bench-compressor | quad(1024+256) | 108.27 (108.13-108.37) n=6 | 108.27 (108.19-108.45) n=6 | 1.000 |
| hot-kernel-bench | fp-iq2 | 76.77 (76.38-76.97) n=6 | 67.58 (67.37-67.91) n=6 | 0.880 |
| hot-kernel-bench | fp-moe-down | 322.31 (321.83-322.46) n=6 | 309.38 (308.98-309.56) n=6 | 0.960 |
| hot-kernel-bench | fp-moe-gate | 612.25 (610.39-612.59) n=6 | 557.35 (556.65-557.85) n=6 | 0.910 |
| hot-kernel-bench | fp-q8 | 82.37 (81.80-83.41) n=6 | 81.86 (81.47-82.80) n=6 | 0.994 |
| hot-kernel-bench | fp-small | 90.11 (90.04-90.32) n=6 | 88.37 (88.20-88.43) n=6 | 0.981 |

checksum hot-kernel-bench aurora: ['checksum out=48.6994292 mid=-96.4647285']
checksum hot-kernel-bench pinned: ['checksum out=48.6994292 mid=-96.4647285']
