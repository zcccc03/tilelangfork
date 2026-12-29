python3 - <<'PY'
import struct, difflib
R = "/home/z00957486/workspace/a6-demo/mx-native-round3-20261229-1610/asm/"
def sections(n):
    d = open(R + n + ".aibin", "rb").read()
    shoff = struct.unpack_from("<Q", d, 0x28)[0]; shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i*shentsize) for i in range(shnum)]
    strtab = hdrs[shstrndx]; names = d[strtab[4]:strtab[4]+strtab[5]]
    out = {}
    for h in hdrs:
        nm = names[h[0]:names.index(b"\0", h[0])].decode()
        out[nm] = (h[4], d[h[4]:h[4]+h[5]], h[5])
    return out
s10, s40, s0 = sections("Z10"), sections("Z12_4096"), sections("Z12_0")
print("sections:", {k: v[2] for k, v in s10.items()})
def words(b): b = b + b"\0" * (-len(b) % 4); return list(struct.unpack("<%dI" % (len(b)//4), b))
a = words(s10[".text"][1]); b = words(s40[".text"][1]); c = words(s0[".text"][1])
print("text words: Z10", len(a), " Z12_4096", len(b), " Z12_0", len(c), " Z10==Z12_0:", a == c)
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal": continue
    print(f"{tag:8s} Z10[{i1}:{i2}] -> Z12_4096[{j1}:{j2}]")
    for k in range(max(i2-i1, j2-j1)):
        x = f"{a[i1+k]:08x}" if i1+k < i2 else "        "
        y = f"{b[j1+k]:08x}" if j1+k < j2 else "        "
        print(f"    word {i1+k:3d}/@0x{(i1+k)*4:03x}: {x} -> {y}")
    print("    before:", " ".join(f"{w:08x}" for w in a[max(0, i1-6):i1]))
PY
