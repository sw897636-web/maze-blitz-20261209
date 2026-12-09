"""Maze Blitz -- fastest Python solver.

Contract: read one batch of mazes from /input/<id>.in (or
MAKEFUN_INPUT_DIR) and write one answer per line to /output/<id>.out (or
MAKEFUN_OUTPUT_DIR).  Standard input and output are never used.
Standard library only; the program is deterministic.

How it works
------------
One shared parser turns every maze into a single Python int, OPEN, whose
bit r*W + (C-1-c) is set exactly when cell (r, c) is open, where W is the
row width plus padding.  Two search kernels run on that representation:

1. Bitset BFS.  A whole layer of the search is a few big-int shifts and
   ands: the neighbours of a frontier F are
   (F<<1)|(F>>1)|(F<<W)|(F>>W), masked by the cells still unvisited.
   The search runs from both ends at once, one layer per side in turn;
   the moment a fresh layer of one side touches the live frontier of the
   other, the sum of the two depths is the shortest distance.  (Any such
   meeting cell gives a walk of that length, and no shorter walk can
   exist, because every layer holds exactly the cells at that distance
   from its end.)  This is nearly free when the answer is short: the cost
   is about one big-int step per layer, however wide the maze is.

2. Flat BFS.  A padded bytearray grid with a list frontier, also
   bidirectional, with one marker byte per cell for "seen from S / live
   frontier of S / seen from E / live frontier of E".  It is used only
   when the bitset search is crawling down a long corridor: if the number
   of newly visited cells stays near two per layer for a while (both ends
   creeping down one-cell-wide passages) while the grid is big, the
   remaining bitset layers would each cost a full-grid big-int step,
   while the flat search only walks the corridor itself.  The hand-over
   is decided from the visited-cell growth rate over the first 48 layers.

The flat kernel is a fallback only; most mazes never leave the bitset.
"""

import os

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"

# Translation tables, built once.
_ASC = bytearray(256)
_ASC[ord("#")] = ord("0")
for _ch in b".SE":
    _ASC[_ch] = ord("1")
_ASC = bytes(_ASC)
_TO01 = bytes.maketrans(b"01", b"\x00\x01")

# Hand-over tuning.  A corridor adds about two cells per layer (one per
# side); an open area adds many more.  The growth is judged exactly once,
# after 48 bitset layers: by then a corridor maze has shown its shape,
# while a maze that merely wanders into a corridor later is usually still
# cheaper on the bitset.  Only consider handing over when a bitset layer
# is expensive (big grid), and only when growth over that first 48-layer
# window stays at or below 2.2 cells per layer.
_CHECK_EVERY = 48
_MAX_GROWTH = 105  # 48 layers * 2.2 cells per layer
_MIN_BITS = 2200


def _bitset(open_mask, width, rows_n, start, goal):
    """Bidirectional bitset BFS.  Returns the distance, -1 if unreachable,
    or None to hand the maze over to the flat kernel.  Each side keeps
    the cells it has not visited yet (free = OPEN ^ seen), updated by
    xoring out each fresh layer, so a layer costs no separate seen-union
    or mask rebuild."""
    front_a = 1 << start
    front_b = 1 << goal
    free_a = open_mask ^ front_a
    free_b = open_mask ^ front_b
    dist_a = dist_b = 0
    total = 0
    big = width * rows_n >= _MIN_BITS
    check_in = _CHECK_EVERY
    while True:
        new = ((front_a << 1) | (front_a >> 1) |
               (front_a << width) | (front_a >> width)) & free_a
        total += 1
        if not new:
            return -1
        if new & front_b:
            return dist_a + 1 + dist_b
        free_a ^= new
        front_a = new
        dist_a += 1
        if big:
            check_in -= 1
            if check_in == 0:
                big = False
                visited = ((open_mask ^ free_a).bit_count() +
                           (open_mask ^ free_b).bit_count())
                if visited - 2 <= _MAX_GROWTH:
                    return None
        new = ((front_b << 1) | (front_b >> 1) |
               (front_b << width) | (front_b >> width)) & free_b
        total += 1
        if not new:
            return -1
        if new & front_a:
            return dist_a + dist_b + 1
        free_b ^= new
        front_b = new
        dist_b += 1
        if big:
            check_in -= 1
            if check_in == 0:
                big = False
                visited = ((open_mask ^ free_a).bit_count() +
                           (open_mask ^ free_b).bit_count())
                if visited - 2 <= _MAX_GROWTH:
                    return None


def _flat(trows, rows_n, cols, width, start, goal):
    """Bidirectional flat BFS over a padded bytearray grid.  Marker bytes:
    1 = seen from S, 2 = seen from E, 3 = live S frontier, 4 = live E
    frontier.  A fresh layer meeting the other side's live frontier gives
    the exact distance, for the same layering reason as the bitset."""
    wf = cols + 2
    grid = bytearray(wf * (rows_n + 2))
    for r, t in enumerate(trows):
        grid[(r + 1) * wf + 1:(r + 1) * wf + 1 + cols] = t.translate(_TO01)
    rs, off = divmod(start, width)
    si = (rs + 1) * wf + cols - off
    re_, off = divmod(goal, width)
    ei = (re_ + 1) * wf + cols - off
    seen = bytearray(wf * (rows_n + 2))
    seen[si] = 3
    seen[ei] = 4
    fs = [si]
    fe = [ei]
    ds = de = 0
    g = grid
    sn = seen
    while fs and fe:
        if len(fs) <= len(fe):
            nxt = []
            ap = nxt.append
            for u in fs:
                sn[u] = 1
                v = u - 1
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 3
                        ap(v)
                elif sn[v] == 4:
                    return ds + 1 + de
                v = u + 1
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 3
                        ap(v)
                elif sn[v] == 4:
                    return ds + 1 + de
                v = u - wf
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 3
                        ap(v)
                elif sn[v] == 4:
                    return ds + 1 + de
                v = u + wf
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 3
                        ap(v)
                elif sn[v] == 4:
                    return ds + 1 + de
            fs = nxt
            ds += 1
        else:
            nxt = []
            ap = nxt.append
            for u in fe:
                sn[u] = 2
                v = u - 1
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 4
                        ap(v)
                elif sn[v] == 3:
                    return ds + de + 1
                v = u + 1
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 4
                        ap(v)
                elif sn[v] == 3:
                    return ds + de + 1
                v = u - wf
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 4
                        ap(v)
                elif sn[v] == 3:
                    return ds + de + 1
                v = u + wf
                if sn[v] == 0:
                    if g[v]:
                        sn[v] = 4
                        ap(v)
                elif sn[v] == 3:
                    return ds + de + 1
            fe = nxt
            de += 1
    return -1


def _solve(open_mask, width, rows_n, cols, start, goal, trows):
    ans = _bitset(open_mask, width, rows_n, start, goal)
    if ans is None:
        ans = _flat(trows, rows_n, cols, width, start, goal)
    return ans


def main():
    names = [n for n in os.listdir(IN_DIR) if n.endswith(".in")]
    if not names:
        names = sorted(os.listdir(IN_DIR))
    names.sort()
    name = names[0]
    with open(os.path.join(IN_DIR, name), "rb") as f:
        data = f.read()
    lines = data.split(b"\n")
    idx = 1
    total = int(lines[0])
    out = []
    for _ in range(total):
        r, c = lines[idx].split()
        rows_n = int(r)
        cols = int(c)
        idx += 1
        rows = lines[idx:idx + rows_n]
        idx += rows_n
        width = cols + 2
        start = goal = -1
        trows = []
        for rr, row in enumerate(rows):
            t = row.translate(_ASC)
            trows.append(t)
            if start < 0:
                j = row.find(b"S")
                if j >= 0:
                    start = rr * width + (cols - 1 - j)
            if goal < 0:
                j = row.find(b"E")
                if j >= 0:
                    goal = rr * width + (cols - 1 - j)
        # One int() over the whole maze, rows in reverse with two wall
        # bits ahead of each row, lays the bits out exactly as the
        # per-row build would: cell (r, c) at bit r*W + (C-1-c).
        open_mask = int(b"00" + b"00".join(reversed(trows)), 2)
        out.append(str(_solve(open_mask, width, rows_n, cols,
                              start, goal, trows)))
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(OUT_DIR, stem + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
