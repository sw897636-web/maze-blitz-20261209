import os

# 64-Maze Blitz: fastest Python maze solver.
# Reads the case from MAKEFUN_INPUT_DIR (or /input) and writes the answers
# to MAKEFUN_OUTPUT_DIR (or /output). Stdlib only.
# Hybrid: single-int row-bitset bidirectional BFS, with a flat-array
# BFS fallback for long 1-wide corridors (serpentine / braided mazes).

TR = bytes.maketrans(b'#SE.', b'\x00\x01\x01\x01')
TRF = bytes.maketrans(b'#SE.', b'\x01\x00\x00\x00')
PROBE = 64


def flat(r, c, rows, s, e, w):
    """Unidirectional flat-array BFS. s, e are indices into the
    guard-joined layout (stride w = c + 1). Used only for corridors."""
    pw = c + 2
    pad = b'\x01' * pw
    grid = bytearray(pad + b''.join(b'\x01' + row.translate(TRF) + b'\x01' for row in rows) + pad)
    sr, sc = divmod(s, w)
    er, ec = divmod(e, w)
    sp = (sr + 1) * pw + 1 + sc
    ep = (er + 1) * pw + 1 + ec
    seen = bytearray(len(grid))
    seen[sp] = 1
    frontier = [sp]
    d = 0
    g = grid
    while frontier:
        d += 1
        nxt = []
        ap = nxt.append
        for p in frontier:
            q = p - 1
            if not g[q] and not seen[q]:
                if q == ep:
                    return d
                seen[q] = 1
                ap(q)
            q = p + 1
            if not g[q] and not seen[q]:
                if q == ep:
                    return d
                seen[q] = 1
                ap(q)
            q = p - pw
            if not g[q] and not seen[q]:
                if q == ep:
                    return d
                seen[q] = 1
                ap(q)
            q = p + pw
            if not g[q] and not seen[q]:
                if q == ep:
                    return d
                seen[q] = 1
                ap(q)
        frontier = nxt
    return -1


def solve_maze(r, c, rows):
    w = c + 1
    joined = b'\x00'.join(rows)
    n = len(joined)
    # Pack one open bit per cell: translate to 0/1 bytes, then SWAR-compact
    # 8 bytes into 1 byte (bytes[::8] of the compacted int).
    v = int.from_bytes(joined.translate(TR), 'little')
    x = v | (v >> 7)
    x = x | (x >> 14)
    x = x | (x >> 28)
    op = int.from_bytes(x.to_bytes(n, 'little')[::8], 'little')
    s = joined.find(b'S')
    e = joined.find(b'E')
    # Bidirectional bitset BFS, strictly alternating sides.
    fs = 1 << s
    fe = 1 << e
    ts = op ^ fs
    te = op ^ fe
    ss = fs
    se = fe
    ds = 0
    de = 0
    exp = 0
    while fs and fe:
        ds += 1
        exp += 1
        f = fs
        nxt = ((f << 1) | (f >> 1) | (f << w) | (f >> w)) & ts
        if nxt & se:
            return ds + de
        ts ^= nxt
        ss |= nxt
        fs = nxt
        if not fs:
            break
        de += 1
        exp += 1
        f = fe
        nxt = ((f << 1) | (f >> 1) | (f << w) | (f >> w)) & te
        if nxt & ss:
            return ds + de
        te ^= nxt
        se |= nxt
        fe = nxt
        if exp == PROBE and fe:
            # Corridor probe: frontiers stayed tiny and the search has
            # covered only a sliver of the open cells -> long 1-wide
            # corridor ahead, where flat BFS beats bitset layers.
            if fs.bit_count() + fe.bit_count() <= 8:
                if ss.bit_count() + se.bit_count() < op.bit_count() // 16:
                    return flat(r, c, rows, s, e, w)
    return -1


def main():
    # Mount points: the process driver hands them over as env vars, the
    # docker sandbox mounts them at /input and /output (same pattern as
    # the kit's own null entry).
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outdir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = [nm for nm in os.listdir(inp) if nm.endswith('.in')]
    name = names[0]
    data = open(inp + '/' + name, 'rb').read()
    lines = data.split(b'\n')
    t = int(lines[0])
    out = []
    i = 1
    for _ in range(t):
        r, c = map(int, lines[i].split())
        i += 1
        rows = lines[i:i + r]
        i += r
        out.append(str(solve_maze(r, c, rows)))
    stem = name[:-3]
    with open(outdir + '/' + stem + '.out', 'wb') as fh:
        fh.write(('\n'.join(out) + '\n').encode())


if __name__ == '__main__':
    main()
