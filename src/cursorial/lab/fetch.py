"""Download the three public datasets the models were trained on, about 300 MB in total. All are CC BY 4.0, see NOTICE.

    python -m cursorial.lab.fetch            everything into data/raw
    python -m cursorial.lab.fetch keys wheel only these

mouse  Bogazici mouse dynamics (doi 10.17632/w6cxr8yc7p.2): clicks, drags, double clicks. The archive has 4.9 GB, so we read
       its index and fetch only some sessions of each person.
wheel  AdSERP (doi 10.5281/zenodo.15236546): mouse wheel while reading search results.
keys   KeyRecs (doi 10.5281/zenodo.7886743): free typing.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import random
import struct
import time
import urllib.request
import zlib
from pathlib import Path

MENDELEY = "https://data.mendeley.com/public-api/datasets/w6cxr8yc7p/files?folder_id=root&version=2"
FILES = {
    "wheel": ("adserp/mouse-movement-data.zip", "https://zenodo.org/records/15236546/files/mouse-movement-data.zip?download=1",
              "7863fea010f4c43162ee2af6d0a89456"),
    "keys": ("keyrecs/free-text.csv", "https://zenodo.org/records/7886743/files/free-text.csv?download=1",
             "a5ca6fcb0970cfdcd8eb958b3fe9f22a"),
}


def get(url, a=None, b=None):
    """The whole file, or bytes a to b of it."""
    head = {"User-Agent": "dataset-fetch/1.0"} | ({"Range": f"bytes={a}-{b}"} if a is not None else {})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as f:
                if a is not None and f.status != 206:
                    raise RuntimeError("the server ignored the range request")
                return f.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def plain(raw, name):
    path, url, md5 = raw / FILES[name][0], *FILES[name][1:]
    if not (path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == md5):
        data = get(url)
        if hashlib.md5(data).hexdigest() != md5:
            raise RuntimeError(f"{path.name}: wrong checksum, the download is damaged or the dataset has changed")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"{name}: {path} ({path.stat().st_size / 1e6:.0f} MB, checksum ok)", flush=True)


class SplitZip:
    """A zip archive in several parts on a web server, read piece by piece."""

    def __init__(self, files):
        files = sorted((f for f in files if ".z" in f["filename"]), key=lambda f: (f["filename"].endswith(".zip"), f["filename"]))
        self.parts, self.start, self.size = [(f["content_details"]["download_url"], f["size"]) for f in files], [], 0
        for _, s in self.parts:
            self.start.append(self.size); self.size += s

    def read(self, a, b):
        """Bytes a to b - 1, counted over all parts."""
        out = b""
        for (url, s), st in zip(self.parts, self.start):
            lo, hi = max(a, st), min(b, st + s)
            if lo < hi:
                out += get(url, lo - st, hi - st - 1)
        return out

    def index(self):
        """[(name, method, compressed size, size, position)] from the zip64 directory at the end."""
        tail = self.read(self.size - 70000, self.size)
        i = tail.rfind(b"PK\x05\x06")
        disk, _, n, size, off = struct.unpack("<HHHII", tail[i + 6:i + 20])
        if 0xffffffff in (size, off) or n == 0xffff:
            z = struct.unpack("<4sQHHIIQQQQ", tail[(j := tail.rfind(b"PK\x06\x06")):j + 56])
            disk, size, off = z[5], z[8], z[9]
        a = self.start[disk] + off
        buf, p, out = self.read(a, a + size), 0, []
        while buf[p:p + 4] == b"PK\x01\x02":
            h = struct.unpack("<4sHHHHHHIIIHHHHHII", buf[p:p + 46])
            name, x = buf[p + 46:p + 46 + h[10]].decode("utf8", "replace"), buf[p + 46 + h[10]:p + 46 + h[10] + h[11]]
            cs, us, dk, lo = h[8], h[9], h[13], h[16]
            while len(x) >= 4:                       # sizes above 4 GB stand in an extra field
                t, l = struct.unpack("<HH", x[:4]); v, x = x[4:4 + l], x[4 + l:]
                if t == 1:
                    big = iter(struct.unpack(f"<{l // 8}Q", v[:l // 8 * 8]))
                    us, cs, lo = (next(big) if q == 0xffffffff else q for q in (us, cs, lo))
            out.append((name, h[4], cs, us, self.start[dk] + lo)); p += 46 + h[10] + h[11] + h[12]
        return out

    def run(self, entries):
        """Unpack files that lie next to each other: [(entry, bytes)]."""
        a, b = entries[0][4], min(entries[-1][4] + entries[-1][2] + 2000, self.size)
        buf, out = self.read(a, b), []
        for e in entries:
            o = e[4] - a
            if buf[o:o + 4] != b"PK\x03\x04":
                continue
            n, x = struct.unpack("<HH", buf[o + 26:o + 30])
            data = buf[o + 30 + n + x:o + 30 + n + x + e[2]]
            data = zlib.decompress(data, -15) if e[1] == 8 else data
            if len(data) == e[3]:
                out.append((e, data))
        return out


def pick(entries, places, size, rnd):
    """Neighbouring files from several places of the archive, `size` compressed bytes per place."""
    out = []
    for r in range(places):
        seg = entries[len(entries) * r // places:len(entries) * (r + 1) // places]
        if seg:
            i, run, n = rnd.randrange(max(1, len(seg) // 2)), [], 0
            while i < len(seg) and n < size:
                run.append(seg[i]); n += seg[i][2]; i += 1
            out.append(run)
    return out


def mouse(raw):
    d = raw / "boun"
    d.mkdir(parents=True, exist_ok=True)
    z = SplitZip(json.loads(get(MENDELEY)))
    entries = z.index()
    labels = next(e for e in entries if e[0].endswith("labels.csv"))
    new = {l.split(",")[1] for l in z.run([labels])[0][1].decode().splitlines() if l.rstrip().endswith(",1")}    # sessions of the external people
    own, ext = collections.defaultdict(list), collections.defaultdict(list)
    for e in entries:
        p = e[0].split("/")
        if e[3] and len(p) >= 5:
            (own if "train" in p[3] else ext if p[3] == "external_tests" else {}).setdefault(p[2], []).append(e)
    by_name, by_place = (lambda e: (e[4], e[2], e[3], e[1], "_".join(e[0].split("/")[4:]))), (lambda e: e[4])
    r0, r5, jobs = random.Random(0), random.Random(5), []
    for u, es in own.items():
        jobs += [(u, run) for run in pick(sorted(es, key=by_name), 5, 2e6, r0)]
    for u, es in sorted(ext.items()):
        jobs += [(None, run) for run in pick(sorted(es, key=by_place), 2, 4e6, r5)]

    def work(job):
        u, run = job
        out = d / "external" if u is None else d / "sessions" / u
        out.mkdir(parents=True, exist_ok=True)
        for e, data in z.run(run):
            name = "_".join(e[0].split("/")[4:])
            if u is None:
                if name not in new:
                    continue
                name = hashlib.sha256(data).hexdigest()[:20]       # the same session can lie in several folders: keep one
            if not set(name) & set('/\\:') and ".." not in name:
                (out / (name + ".z")).write_bytes(zlib.compress(data, 6))

    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(work, jobs))
    print(f"mouse: {len(list(d.glob('sessions/*/*.z')))} sessions of {len(own)} people, "
          f"{len(list(d.glob('external/*.z')))} of the held-back external people", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", help="mouse, wheel, keys (default: all)")
    ap.add_argument("--dir", default="data/raw")
    a = ap.parse_args()
    if set(a.what) - {"mouse", "wheel", "keys"}:
        ap.error("choose from mouse, wheel, keys")
    for w in a.what or ("mouse", "wheel", "keys"):
        mouse(Path(a.dir)) if w == "mouse" else plain(Path(a.dir), w)


if __name__ == "__main__":
    main()
