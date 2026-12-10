"""Extract only the images the split needs, straight from the partially downloaded zip
(stored, uncompressed entries), so we never unpack 72k files."""
import os, json, struct, numpy as np

BIN = "/downloads/paper/digi_prefix.bin"
OUT = "/downloads/paper/digiface_1k"
N_IDS, N_PROBES, SEED = 1000, 6, 0


def split():
    rng = np.random.default_rng(SEED)
    probes = {i: sorted(rng.choice(np.arange(1, 72), size=N_PROBES, replace=False).tolist())
              for i in range(N_IDS)}
    return probes


def main():
    probes = split()
    want = set()
    for s, ps in probes.items():
        want.add((s, 0))
        for p in ps:
            want.add((s, p))
    f = open(BIN, "rb")
    off, written, missing = 0, 0, 0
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
        idx = int(base.split(".")[0])
        if (int(sub), idx) in want:
            f.seek(ds)
            data = f.read(csz)
            d = os.path.join(OUT, sub)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, base), "wb").write(data)
            written += 1
        off = ds + csz
        if int(sub) > N_IDS:
            break
    print("written", written, "of", len(want))
    json.dump({"n_ids": N_IDS, "probes": {str(k): v for k, v in probes.items()}, "seed": SEED},
              open("/downloads/paper/results/split_1k.json", "w"))


if __name__ == "__main__":
    main()
