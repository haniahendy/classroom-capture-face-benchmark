"""Extract the two extra enrolment images (indices 1 and 2) for the 3-gallery condition."""
import os, struct

BIN = "/downloads/paper/digi_prefix.bin"
OUT = "/downloads/paper/digiface_1k"
N_IDS = 1000
want = {(i, j) for i in range(N_IDS) for j in (1, 2)}
f = open(BIN, "rb")
off = 0
w = 0
while True:
    f.seek(off)
    h = f.read(30)
    if len(h) < 30 or h[:4] != b"PK\x03\x04":
        break
    _, _, _, method, _, _, _, csz, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", h)
    name = f.read(nlen).decode()
    f.read(elen)
    ds = off + 30 + nlen + elen
    sub, base = name.split("/")[0], name.split("/")[1]
    key = (int(sub), int(base.split(".")[0]))
    if key in want:
        f.seek(ds)
        open(os.path.join(OUT, sub, base), "wb").write(f.read(csz))
        w += 1
    off = ds + csz
    if int(sub) > N_IDS:
        break
print("extra written", w)
