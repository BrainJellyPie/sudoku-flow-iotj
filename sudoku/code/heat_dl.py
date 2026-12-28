"""Downloads only the processed hourly files of the Danish heat meters (Zenodo record 6563114, version 1.1.0) from the archive of 3.3 GB, with range requests.
Run in this folder. Writes ../data/heat/*.csv. The offsets belong to version 1.1.0 of the archive."""
import collections, os, struct, sys, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
URL = 'https://zenodo.org/api/records/6563114/files/3_years_3021_smart_heat_meters_residential_denmark.zip/content'
START, LENGTH, END = 3271069015, 378100, 3235939813                          # central directory of the archive, and end of the processed files
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'heat')


def rg(a, b):
    for k in range(6):
        try:
            d = urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={a}-{b}'}), timeout=120).read()
            if len(d) == b - a + 1: return d
        except Exception as e: print('retry', e, flush=True)
        time.sleep(5 * (k + 1))
    raise RuntimeError('download failed')


def index():
    """name, compressed size, size, method, offset of every member"""
    cd = rg(START, START + LENGTH - 1); k = 0; L = []
    while cd[k:k + 4] == b'PK\x01\x02': f = struct.unpack('<IHHHHHHIIIHHHHHII', cd[k:k + 46]); L.append((cd[k + 46:k + 46 + f[10]].decode('cp437'), f[8], f[9], f[4], f[16])); k += 46 + f[10] + f[11] + f[12]
    return L


def job(c):
    a, b = c[0][0][4], c[-1][1]; fs = [f'{OUT}/{os.path.basename(p[0])}' for p, _ in c]
    if all(os.path.exists(f) for f in fs): return 0
    d = rg(a, b - 1)
    for (p, e), f in zip(c, fs):
        o = p[4] - a; h = struct.unpack('<IHHHHHIIIHH', d[o:o + 30]); s = o + 30 + h[9] + h[10]
        with open(f, 'wb') as q: q.write(zlib.decompress(d[s:s + p[1]], -15))
    return len(d)


if __name__ == '__main__':
    P = sorted((x for x in index() if x[0].startswith('01_Data/02_processed') and x[1] > 0), key=lambda x: x[4]); os.makedirs(OUT, exist_ok=True); print(len(P), 'files'); ch, cur = [], []
    for p, e in zip(P, [p[4] for p in P[1:]] + [END]):
        cur.append((p, e))
        if e - cur[0][0][4] > 32e6: ch.append(cur); cur = []
    if cur: ch.append(cur)
    n = 0
    with ThreadPoolExecutor(3) as ex:
        for i, r in enumerate(ex.map(job, ch)): n += r; print(i + 1, 'of', len(ch), round(n / 1e6), 'MB', flush=True)
