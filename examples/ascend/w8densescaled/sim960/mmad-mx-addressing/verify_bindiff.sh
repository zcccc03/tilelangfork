#!/bin/bash
# 亲自核验：Z10 vs Z12_0 vs Z12_4096 的 .text 是否相同
docker exec zccA6 bash -c '
R=/home/z00957486/workspace/a6-demo/mx-native-round3-20261229-1610/asm
echo "=== SHA256 of the three binaries ==="
sha256sum $R/Z10.aibin $R/Z12_0.aibin $R/Z12_4096.aibin 2>/dev/null
echo
python3 - <<"PY"
import struct
R="/home/z00957486/workspace/a6-demo/mx-native-round3-20261229-1610/asm/"
def text(n):
    d=open(R+n+".aibin","rb").read()
    shoff=struct.unpack_from("<Q",d,0x28)[0]; shent,shnum,shstr=struct.unpack_from("<HHH",d,0x3A)
    hdrs=[struct.unpack_from("<IIQQQQIIQQ",d,shoff+i*shent) for i in range(shnum)]
    st=hdrs[shstr]; names=d[st[4]:st[4]+st[5]]
    for h in hdrs:
        nm=names[h[0]:names.index(b"\0",h[0])].decode()
        if nm==".text": return d[h[4]:h[4]+h[5]]
z10,z12_0,z12_4 = text("Z10"), text("Z12_0"), text("Z12_4096")
print("text bytes: Z10=%d Z12_0=%d Z12_4096=%d" % (len(z10),len(z12_0),len(z12_4)))
print("Z10 == Z12_0    :", z10 == z12_0, "  <- MMAD with implicit scale start 0")
print("Z10 == Z12_4096 :", z10 == z12_4, "  <- MMAD with explicit scale start 4096")
PY
'