import os


# 64-Maze Blitz. Reads /input/<id>.in (or $MAKEFUN_INPUT_DIR), writes
# /output/<id>.out (or $MAKEFUN_OUTPUT_DIR). Python 3.13, stdlib only.
# Per maze: bidirectional BFS on a flat byte grid (0 free, 1 wall or row
# separator, 2/3 reached from S/E), always growing the smaller frontier;
# straight 1-wide runs are crossed with C-level slices. Once both frontiers
# exceed K cells it hands over to a two-layer bitset BFS on Python ints.

TRF = bytes.maketrans(b'#SE.\x00', b'\x01\x00\x00\x00\x01')
TRB = bytes.maketrans(b'#SE.\x00', b'\x00\x01\x01\x01\x00')
WALL = b'\x01' * 121
B2 = b'\x02' * 121
B3 = b'\x03' * 121
TS = bytes([0, 1, 1, 0]) + bytes(252)
TE = bytes([0, 1, 0, 1]) + bytes(252)

def bits(lst, nb):
    m = bytearray(nb)
    for i in lst:
        m[i >> 3] |= 1 << (i & 7)
    return int.from_bytes(m, 'little')

def solve(c, rows):
    w = c + 1
    j = b'\x00'.join(rows)
    g = bytearray(WALL[:w] + j.translate(TRF) + WALL[:w])
    s = j.find(b'S') + w
    e = j.find(b'E') + w
    g[s] = 2
    g[e] = 3
    K = 2 + (len(j) >> 11)
    F = [s]
    G = [e]
    P = Q = ()
    L, O, TB, TO, LB, LO = 2, 3, TS, TE, B2, B3
    dx = dy = 0
    while True:
        if len(F) > len(G):
            F, G, P, Q, dx, dy = G, F, Q, P, dy, dx
            L, O, TB, TO, LB, LO = O, L, TO, TB, LO, LB
        if len(F) > K:
            break
        if len(F) == 1 and len(P) == 1:
            p = F[0]
            d = p - P[0]
            if g[p + d] == 0 and g[p + d + d] == 0 and g[p + 3 * d] == 0:
                # Straight run: each cell is a one-cell layer until a side
                # cell is free or belongs to the other search.
                if d == 1 or d == -1:
                    o = w
                    run = g[p + d:p + d + d * w:d]
                else:
                    o = 1
                    run = g[p + d::d]
                m = len(run) - len(run.lstrip(b'\x00'))
                x = g[p + o:p + o + d * m:d].translate(TB).find(0)
                if 0 <= x < m:
                    m = x
                x = g[p - o:p - o + d * m:d].translate(TB).find(0)
                if 0 <= x < m:
                    m = x
                if m:
                    g[p + d:p + d * (m + 1):d] = LB[:m]
                    dx += m
                    p += d * m
                    P = [p - d]
                    F = [p]
        dx += 1
        nx = []
        ap = nx.append
        for p in F:
            q = p - 1
            v = g[q]
            if not v:
                g[q] = L
                ap(q)
            elif v == O:
                return dx + dy
            q = p + 1
            v = g[q]
            if not v:
                g[q] = L
                ap(q)
            elif v == O:
                return dx + dy
            q = p - w
            v = g[q]
            if not v:
                g[q] = L
                ap(q)
            elif v == O:
                return dx + dy
            q = p + w
            v = g[q]
            if not v:
                g[q] = L
                ap(q)
            elif v == O:
                return dx + dy
        if not nx:
            return -1
        P = F
        F = nx
    # Bitset phase. On a bipartite grid layer k+1 = N(layer k) - layer k-1,
    # so each side keeps only two layers. Frame 0: bit i = cell i; frame 1:
    # bit i = cell i - w (= flat index). Every step flips the frame, so the
    # four neighbour shifts collapse to two. Frames of the two sides agree
    # exactly when dx + dy has the parity of the S-E distance.
    t = j.translate(TRB)
    op0 = 0
    for k in range(8):
        op0 |= int.from_bytes(t[k::8], 'little') << k
    op1 = op0 << w
    nb = (len(g) >> 3) + 1
    a, b = divmod(s - w, w)
    x, y = divmod(e - w, w)
    bf = (a + b + x + y + dx + dy) & 1
    af = 0
    A = bits(F, nb) >> w
    Ap = bits(P, nb)
    B = bits(G, nb)
    Bp = bits(Q, nb)
    if bf:
        Bp >>= w
    else:
        B >>= w
    tot = dx + dy
    w1 = w + 1
    wm = w - 1
    while True:
        tot += 1
        if af:
            a = A | A >> w1
            x = (a | a >> wm) & op0
        else:
            a = A | A << w1
            x = (a | a << wm) & op1
        x ^= x & Ap
        if not x:
            return -1
        af ^= 1
        if af == bf and x & B:
            return tot
        Ap = A
        A = x
        tot += 1
        if bf:
            a = B | B >> w1
            x = (a | a >> wm) & op0
        else:
            a = B | B << w1
            x = (a | a << wm) & op1
        x ^= x & Bp
        if not x:
            return -1
        bf ^= 1
        if af == bf and x & A:
            return tot
        Bp = B
        B = x

def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outd = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = [nm for nm in os.listdir(inp) if nm.endswith('.in')][0]
    with open(inp + '/' + name, 'rb') as fh:
        lines = fh.read().split(b'\n')
    out = []
    i = 1
    for _ in range(int(lines[0])):
        r, c = lines[i].split()
        r = int(r) + i + 1
        out.append(str(solve(int(c), lines[i + 1:r])))
        i = r
    with open(outd + '/' + name[:-3] + '.out', 'w') as fh:
        fh.write('\n'.join(out) + '\n')

if __name__ == '__main__':
    main()
