#!/usr/bin/env python3
# maze-blitz: fastest Python maze solver (make.fun bounty
# u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142).
#
# Design (rewritten from scratch for the Quick 19/25 review;
# optimised in a revision pass: packed bitset + flat walk):
#   * One shared whole-block parser: each maze becomes a single big
#     integer, one byte per cell, so the newline byte doubles as the
#     left/right wall padding and rows can never bleed into each other.
#   * Two search kernels with a switch re-estimated every 8 layers, so
#     a corridor that opens into a room -- or a room that narrows into
#     a corridor -- changes kernel in either direction instead of once.
#   * Bitset layers run on a packed int (bit i = cell i, one bit per
#     byte-slot, so the newline padding slots are 0 and no row-edge
#     masks are needed) inside a sliding window of rows around the
#     frontier (span + 2 rows): a layer costs by window bytes, not
#     grid bytes. Only the previous layer is kept: grid bipartiteness
#     means a layer's neighbours live in the layers next to it.
#   * The flat kernel walks one bytearray (1 = open/unvisited, 0 =
#     wall/visited) with inlined neighbours, and walks a one-cell
#     frontier straight along a corridor, using a precomputed
#     per-cell degree to take straight runs in two lookups.
#   * 1-cell-wide / 1-cell-tall mazes are answered directly: the
#     distance is the gap iff no wall lies between S and E.
#   * Reads /input/<id>.in, writes /output/<id>.out; stdlib only.
#
# Input contract (RULES.txt): T mazes; each "R C" then R lines of C
# chars ('.', '#', 'S', 'E'); 2 <= R, C <= 120; at most 250,000 cells
# per test. Output: one line per maze, fewest 4-direction steps, -1
# when unreachable.

import os

# Byte -> 0/1 table: open cells ('.', 'S', 'E') become 1, walls and the
# newline padding become 0. Applied with bytes.translate, so the whole
# maze block converts in C with no per-character Python loop.
_TABLE = bytes(1 if chr(i) in ".SE" else 0 for i in range(256))


def parse(data):
    """Parse the whole input file into a list of mazes.

    Returns a list of (rows, cols, grid, start, exit) tuples, where
    grid is one big integer, one byte per cell: bit 8*i is set exactly
    when cell i is open. Cell i sits at row i // (cols + 1) and column
    i % (cols + 1); the extra column (the newline slot) is always 0,
    so it walls off the left and right edges and stops a horizontal
    shift from carrying a frontier bit into the next row. start and
    exit are the same cell indices for 'S' and 'E'.
    """
    nl = data.find(b"\n")
    total = int(data[:nl])
    pos = nl + 1
    mazes = []
    for _ in range(total):
        sp = data.find(b" ", pos)
        nl = data.find(b"\n", pos)
        rows = int(data[pos:sp])
        cols = int(data[sp + 1:nl])
        start = nl + 1
        # R rows of C chars joined by R - 1 newlines: R * (C + 1) - 1
        # bytes, newlines included as the padding column.
        nbytes = rows * (cols + 1) - 1
        block = data[start:start + nbytes]
        grid = int.from_bytes(block.translate(_TABLE), "little")
        s = block.find(b"S")
        e = block.find(b"E")
        mazes.append((rows, cols, grid, s, e))
        pos = start + nbytes + 1
    return mazes


# ======================================================================
# Part 2 -- packed bitset BFS core
# ----------------------------------------------------------------------
# Packed bitset. parse() returns the grid as one big byte-lane int:
# cell (r, c) lives in byte r * (C + 1) + c, i.e. bit 8 * (r * (C + 1)
# + c); a byte is 1 when the cell is open (S, E or .), 0 for '#' and
# for the newline padding byte ending each row. The bitset kernel
# packs that int to one bit per byte-slot (bit i = cell i, via _pack):
# the padding slots are 0, so a left/right shift can never leak across
# a row edge and no row-edge masks are needed -- one layer is 4 shifts
# + 3 ors + 2 ands.
#
# The search runs inside a sliding window of rows around the frontier
# (span + 2 rows, re-based when the frontier touches its edge or
# outgrows it, shrunk at re-estimates when the span shrinks): every
# big-int op runs on window ints, so a layer costs ~0.002 us per
# window byte (measured: an expand costs ~0.64 us at 100 bytes,
# ~2.6 us at 1 KB, ~9.4 us at 5 KB), not per grid byte. Flat costs
# ~0.25 us per frontier cell, so corridors belong to flat and wide
# wavefronts belong to bitset. The mode is re-estimated every 8 layers
# and may switch either way, with a margin against flapping.
#
# Bipartiteness: neighbours of layer d sit only in layers d - 1 / d + 1,
# so the visited set only needs the previous layer, never the full
# history.
# ======================================================================

_BITSET_PER_BYTE = 0.002     # us per packed-window byte per layer
_BITSET_PER_CELL = 0.00022   # us per frontier cell in bitset mode
_BITSET_FIXED_US = 1.2       # us per bitset layer of Python overhead
_FLAT_PER_CELL = 0.25        # us per frontier cell in flat mode
_FLAT_FIXED_US = 0.3         # us per flat layer of loop overhead
_REESTIMATE_EVERY = 8        # layers between mode re-estimates
_SWITCH_MARGIN = 1.25        # switch only if 25% cheaper
_SMALL_GRID_CELLS = 1500     # below this, always bitset
_MIN_SWITCH_CELLS = 4        # flat->bitset can never pay below this:
                             # bitset costs >= _BITSET_FIXED_US (1.2us)
                             # x margin (1.25) = 1.5us, flat costs
                             # 0.25 * n + 0.3, which exceeds 1.5us only
                             # for n >= 5, so re-estimates with n <= 4
                             # are pure overhead -- skip them.
_NON2 = bytes(0 if v == 2 else 1 for v in range(256))
_ZEROS = b"\x00" * 262144    # longer than any single row/column run


def _pack(ob):
    """Bytes of 0/1 -> packed int: bit k of the result is ob[k].
    Eight strided slices + int.from_bytes do the work in C: slice k
    holds every 8th byte starting at k, so its byte j is ob[8j+k] and
    (S_k << k) puts that bit at position 8j+k."""
    s0 = int.from_bytes(ob[0::8], "little")
    s1 = int.from_bytes(ob[1::8], "little")
    s2 = int.from_bytes(ob[2::8], "little")
    s3 = int.from_bytes(ob[3::8], "little")
    s4 = int.from_bytes(ob[4::8], "little")
    s5 = int.from_bytes(ob[5::8], "little")
    s6 = int.from_bytes(ob[6::8], "little")
    s7 = int.from_bytes(ob[7::8], "little")
    return (s0 | (s1 << 1) | (s2 << 2) | (s3 << 3)
            | (s4 << 4) | (s5 << 5) | (s6 << 6) | (s7 << 7))


_pack_memo = [None, None]  # [grid int, packed grid]: handovers re-enter
                            # bfs_bitset_from for the same maze, so the
                            # full-grid pack is reused instead of redone.


def _pack_grid(grid, n):
    """Pack the byte-lane grid int, reusing the last pack for the
    same grid object (handovers revisit the same maze)."""
    if _pack_memo[0] is grid:
        return _pack_memo[1]
    gp = _pack(grid.to_bytes(n, "little"))
    _pack_memo[0] = grid
    _pack_memo[1] = gp
    return gp


def _est_bitset_us(winbytes, ncells):
    """Estimated us for one bitset layer on a window of winbytes."""
    return (_BITSET_PER_BYTE * winbytes + _BITSET_PER_CELL * ncells
            + _BITSET_FIXED_US)


def _est_flat_us(ncells):
    """Estimated us for one flat layer with ncells frontier cells."""
    return _FLAT_PER_CELL * ncells + _FLAT_FIXED_US


def _packed_cells(front):
    """Cell (byte-slot) indices of the set bits in front, as a list."""
    cells = []
    f = front
    while f:
        low = f & -f
        cells.append(low.bit_length() - 1)
        f ^= low
    return cells


def _cells_to_front(cells):
    """List of byte indices -> byte-lane frontier int."""
    front = 0
    for i in cells:
        front |= 1 << (i << 3)
    return front


def _band_jump(st, W, front, e):
    """Advance a small diagonal frontier several layers at once.

    front is a list of padded cell indices forming a diagonal: rows
    consecutive, columns in arithmetic progression with step +1 or
    -1 (a wavefront crossing a straight band of that width). Returns
    (K, eoff, new_front, new_prev) or None. K layers are jumped (the
    cells are marked visited in st); new_front / new_prev are the
    diagonal at the new layer and the layer before it (the handover
    needs the true previous layer). eoff is the distance from the
    current layer to E when E lies in the jumped stretch, else None.
    The jump stops at the first wall in any band row and at the first
    open cell in the wall rows above/below the band (a branch or
    turn): the front is advanced exactly to that column, so the next
    list layer expands the branch. Returns None when the frontier is
    not a diagonal or the run is too short to be worth jumping.
    """
    n = len(front)
    if n < 2 or n > 4:
        return None
    srt = sorted(front)
    r0 = srt[0] // W
    c_prev = srt[0] % W
    step_c = None
    for j in range(1, n):
        r = srt[j] // W
        c = srt[j] % W
        if r != r0 + j:
            return None
        d = c - c_prev
        if step_c is None:
            step_c = d
            if d not in (1, -1):
                return None
        elif d != step_c:
            return None
        c_prev = c
    direc = -step_c
    cols = [srt[j] % W for j in range(n)]
    K = None
    for j in range(n):
        r = r0 + j
        c = cols[j]
        base = r * W
        if direc == 1:
            q = st.find(0, base + c + 1, base + W)
            kk = (q - base - c - 1) if q >= 0 else (W - c - 1)
        else:
            q = st.rfind(0, base, base + c)
            kk = (c - q - 1) if q >= 0 else c
        if K is None or kk < K:
            K = kk
    if K is None:
        return None
    for adj, wrow in ((0, r0 - 1), (n - 1, r0 + n)):
        c = cols[adj]
        base = wrow * W
        if direc == 1:
            a = base + c
            b = base + min(W, c + K + 1)
            q = st.find(1, a, b)
            if q >= 0:
                lim = q - base - c
                if lim < K:
                    K = lim
        else:
            a = base + max(0, c - K)
            b = base + c + 1
            q = st.rfind(1, a, b)
            if q >= 0:
                lim = c - (q - base)
                if lim < K:
                    K = lim
    er = e // W
    ec = e % W
    for j in range(n):
        if er == r0 + j:
            off = direc * (ec - cols[j])
            if 0 <= off <= K:
                return K, off, None, None
    if K < 2:
        return None
    for j in range(n):
        r = r0 + j
        c = cols[j]
        base = r * W
        if direc == 1:
            st[base + c + 1:base + c + K + 1] = _ZEROS[:K]
        else:
            st[base + c - K:base + c] = _ZEROS[:K]
    new_front = [(r0 + j) * W + cols[j] + direc * K
                 for j in range(n)]
    new_prev = [(r0 + j) * W + cols[j] + direc * (K - 1)
                for j in range(n)]
    return K, None, new_front, new_prev


def _corridor_jump(st, degb, W, i, step, e):
    """Advance a one-cell frontier along a straight corridor run.

    The caller stands on cell i (visited) with degb[i] == 2, moving
    in direction step, so i has no side neighbours: the only way on
    is i + step. Returns (k, eoff): k cells of run lie ahead and have
    been marked visited in st (k == 0 when the run is too short to be
    worth jumping); eoff is the distance from i to E when E lies in
    the run, else None. The run stops at the first cell whose degree
    is not 2 (branch / dead end) or that is already visited / a wall,
    so every jumped cell is forced (degree 2, unvisited) and E cannot
    hide beside the run: a degree-2 cell has no side neighbours, and
    a branch, dead end or E cell stops the run first. Both stops are
    found with C-level scans (bytes.translate + find), and the run is
    marked visited with one slice assignment, so a whole straight
    stretch costs ~1us instead of one Python step per cell.
    """
    if step == 1 or step == -1:
        r = i // W
        lo = r * W
        hi = lo + W
        if step == 1:
            seg = degb[i + 1:hi]
            p = seg.translate(_NON2).find(1)
            bad = hi if p < 0 else i + 1 + p
            q = st.find(0, i + 1, hi)
            if q >= 0 and q < bad:
                bad = q
            k = bad - i - 1
            if e // W == r and i < e < bad:
                return k, e - i
            if k < 4:
                return 0, None
            st[i + 1:bad] = _ZEROS[:k]
            return k, None
        seg = degb[lo:i]
        p = seg[::-1].translate(_NON2).find(1)
        bad = lo - 1 if p < 0 else i - 1 - p
        q = st.rfind(0, lo, i)
        if q >= 0 and q > bad:
            bad = q
        k = i - bad - 1
        if e // W == r and bad < e < i:
            return k, i - e
        if k < 4:
            return 0, None
        st[bad + 1:i] = _ZEROS[:k]
        return k, None
    c = i % W
    col_d = degb[c::W]
    col_s = st[c::W]
    row = i // W
    nrows = len(col_d)
    if step == W:
        seg = col_d[row + 1:]
        p = seg.translate(_NON2).find(1)
        bad = nrows if p < 0 else row + 1 + p
        q = col_s.find(0, row + 1)
        if q >= 0 and q < bad:
            bad = q
        k = bad - row - 1
        if e % W == c and row < e // W < bad:
            return k, e // W - row
        if k < 4:
            return 0, None
        st[i + W:i + (k + 1) * W:W] = _ZEROS[:k]
        return k, None
    seg = col_d[:row]
    p = seg[::-1].translate(_NON2).find(1)
    bad = -1 if p < 0 else row - 1 - p
    q = col_s.rfind(0, 0, row)
    if q >= 0 and q > bad:
        bad = q
    k = row - bad - 1
    if e % W == c and bad < e // W < row:
        return k, row - e // W
    if k < 4:
        return 0, None
    st[i - k * W:i:W] = _ZEROS[:k]
    return k, None


# Handoff contract between the two kernels (both directions):
#   bfs_flat(R, C, grid, e, front_cells, prev_cells, dist) -> dist | -1
#     front_cells / prev_cells: lists of byte indices (r * (C + 1) + c);
#     dist: distance of the front layer. It hands back to the bitset
#     kernel by calling bfs_bitset_from(R, C, grid,
#     _cells_to_front(front), _cells_to_front(prev), dist, e).
#   bfs_bitset_from hands over to bfs_flat with the packed front/prev
#     converted back to byte-index lists (bit i = byte-slot i).


def bfs_bitset_from(R, C, grid, front, prev, dist, e):
    """Resume bitset BFS. front/prev are byte-lane masks in absolute
    byte positions (bit 8*i = cell i), dist is the distance of the
    front layer, e is the byte index of E. Returns the shortest
    distance, or -1. Hands over to bfs_flat when flat looks cheaper.
    Internally the search runs on a packed int (bit i = cell i, one
    bit per byte-slot, so the newline padding slots are 0 and no
    row-edge masks are needed) inside a sliding window of rows around
    the frontier (span + 2 rows): every big-int op runs on window
    ints, so a layer costs by window bytes, not grid bytes. Only the
    previous layer is kept: grid bipartiteness means a layer's
    neighbours live in the layers next to it."""
    W = C + 1
    n = R * W - 1
    up = W if R > 1 else 0
    horiz = C > 1
    flat_fn = globals().get("bfs_flat")
    grid_p = _pack_grid(grid, n)
    front = _pack(front.to_bytes(n, "little"))
    prev = _pack(prev.to_bytes(n, "little"))
    topmask = (1 << W) - 1
    er, ec = e // W, e % W
    lo = (front & -front).bit_length() - 1
    hi = front.bit_length() - 1
    lo_row, hi_row = lo // W, hi // W
    span = hi_row - lo_row + 1
    WH = span + 2
    if WH > R:
        WH = R
    br = lo_row - 1
    if br < 0:
        br = 0
    if br + WH > R:
        br = max(0, R - WH)
    base = br * W
    winbits = WH * W
    winmask = (1 << winbits) - 1
    gwin = (grid_p >> base) & winmask
    front >>= base
    prev >>= base
    tgt = 0
    if br <= er < br + WH:
        tgt = 1 << ((er - br) * W + ec)

    def _rebase(nbr, nWH):
        nonlocal br, WH, base, winbits, winmask, gwin, tgt, front, prev
        dbr = nbr - br
        sh = dbr * W
        if sh > 0:
            front >>= sh
            prev >>= sh
        elif sh < 0:
            front <<= -sh
            prev <<= -sh
        br, WH = nbr, nWH
        base = br * W
        winbits = WH * W
        winmask = (1 << winbits) - 1
        gwin = (grid_p >> base) & winmask
        tgt = 0
        if br <= er < br + WH:
            tgt = 1 << ((er - br) * W + ec)

    since_check = 0
    while True:
        if tgt and (front & tgt):
            return dist
        nxt = 0
        if horiz:
            nxt = (front << 1) | (front >> 1)
        if up:
            nxt |= (front << up) | (front >> up)
        nxt &= gwin
        nxt &= ~prev
        if not nxt:
            return -1
        prev, front = front, nxt
        dist += 1
        hi = front.bit_length() - 1
        hi_row = hi // W
        if ((front & topmask) and br > 0) or (
                hi_row == WH - 1 and br + WH < R):
            lo = (front & -front).bit_length() - 1
            lo_row = lo // W
            span = hi_row - lo_row + 1
            nbr = br + lo_row - 1
            if nbr < 0:
                nbr = 0
            nWH = span + 2
            if nWH > R:
                nWH = R
            if nbr + nWH > R:
                nbr = max(0, R - nWH)
            if nbr != br or nWH != WH:
                _rebase(nbr, nWH)
        since_check += 1
        if flat_fn is not None and since_check >= _REESTIMATE_EVERY:
            since_check = 0
            ncells = front.bit_count()
            hi = front.bit_length() - 1
            hi_row = hi // W
            lo = (front & -front).bit_length() - 1
            lo_row = lo // W
            span = hi_row - lo_row + 1
            if span + 2 < WH - 4:
                nWH = span + 2
                nbr = br + lo_row - 1
                if nbr < 0:
                    nbr = 0
                if nbr + nWH > R:
                    nbr = max(0, R - nWH)
                if nbr != br or nWH != WH:
                    _rebase(nbr, nWH)
            winbytes = (WH * W + 7) >> 3
            if (_est_flat_us(ncells) * _SWITCH_MARGIN
                    < _est_bitset_us(winbytes, ncells)):
                base = br * W
                return flat_fn(R, C, grid, e,
                               [i + base for i in _packed_cells(front)],
                               [i + base for i in _packed_cells(prev)],
                               dist)


def bfs_bitset(R, C, grid, s, e):
    """Bitset BFS from scratch. Returns the shortest distance, or -1."""
    if e < 0:
        return -1
    if s == e:
        return 0
    return bfs_bitset_from(R, C, grid, 1 << (s << 3), 0, 0, e)


def solve(R, C, grid, s, e):
    """Shortest S->E distance, or -1. Picks the search mode from the
    cost model; small grids always stay in bitset mode."""
    if e < 0:
        return -1
    if s == e:
        return 0
    if R == 1 or C == 1:
        # One-dimensional maze: the answer is the gap between S and E
        # iff no wall lies between them; the check runs in C on a
        # strided slice of the grid bytes.
        n = R * (C + 1) - 1
        raw = grid.to_bytes(n, "little")
        lo, hi = (s, e) if s < e else (e, s)
        step = C + 1 if C == 1 else 1
        if raw[lo:hi + 1:step].count(0):
            return -1
        return (hi - lo) // step
    if R * C < _SMALL_GRID_CELLS:
        return bfs_bitset(R, C, grid, s, e)
    flat_fn = globals().get("bfs_flat")
    if flat_fn is not None and (_est_flat_us(1) * _SWITCH_MARGIN
                                < _est_bitset_us((3 * (C + 1) + 7) >> 3, 1)):
        return flat_fn(R, C, grid, e, [s], [], 0)
    return bfs_bitset(R, C, grid, s, e)


# ---- Part 3: flat BFS kernel + file I/O entry point ----

def bfs_flat(R, C, grid, e, front_cells, prev_cells, dist):
    """Continue a BFS from front_cells (byte indices at distance dist).

    One state byte per cell: st is the padded grid with 1 = open and
    unvisited, 0 = wall / padding / visited, so each neighbour test is
    a single bytearray lookup. The grid is padded with a full wall row
    above and below, so the four neighbour lookups never run off
    either end and never wrap across a row edge: padding bytes are 0,
    hence never walkable.
    A one-cell frontier is walked straight along the corridor instead
    of rebuilding a list each layer; a lazily computed per-cell degree
    (byte-lane neighbour count, via big-int shifts) lets straight runs
    step in two lookups (degree 2 + forward cell open) and dead ends
    return at once (degree 1). Every 8 layers the mode is re-estimated
    and the search may hand back to the bitset kernel.
    Returns the distance from S to E, or -1 when E cannot be reached.
    """
    W = C + 1
    n = R * W
    if type(grid) is int:
        raw = grid.to_bytes(n, "little")
    else:
        raw = bytes(grid)
    st = bytearray(W) + bytearray(raw) + bytearray(W)
    if e < 0:
        return -1
    e0 = e
    e += W
    bitset_fn = globals().get("bfs_bitset_from")
    degb = None
    front = [i + W for i in front_cells]
    prevf = [i + W for i in prev_cells]
    for i in prevf:
        st[i] = 0
    for i in front:
        st[i] = 0
        if i == e:
            return dist
    since_check = 0
    nf = len(front)
    while front:
        if nf == 1:
            # Corridor walk: a one-cell frontier has no list to build.
            # Step along while exactly one way is open; branch out to
            # the list BFS as soon as the corridor forks. A straight
            # stretch is jumped in one C-level scan (_corridor_jump)
            # instead of one Python step per cell.
            i = front[0]
            step = 0
            while True:
                if degb is None and type(grid) is int:
                    up = W << 3
                    D = (grid >> 8) + (grid << 8)
                    if R > 1:
                        D += (grid >> up) + (grid << up)
                    D &= (1 << (n << 3)) - 1
                    degb = (bytearray(W)
                            + bytearray(D.to_bytes(n, "little"))
                            + bytearray(W))
                cnt = 0
                nxt = -1
                nstep = 0
                j = i - W
                if st[j]:
                    if j == e:
                        return dist + 1
                    cnt += 1
                    nxt = j
                    nstep = -W
                j = i + W
                if st[j]:
                    if j == e:
                        return dist + 1
                    cnt += 1
                    nxt = j
                    nstep = W
                j = i - 1
                if st[j]:
                    if j == e:
                        return dist + 1
                    cnt += 1
                    nxt = j
                    nstep = -1
                j = i + 1
                if st[j]:
                    if j == e:
                        return dist + 1
                    cnt += 1
                    nxt = j
                    nstep = 1
                if cnt == 0:
                    return -1
                if cnt > 1:
                    front = [k for k in (i - W, i + W, i - 1, i + 1)
                             if st[k]]
                    for k in front:
                        st[k] = 0
                    dist += 1
                    nf = len(front)
                    break
                st[nxt] = 0
                i = nxt
                step = nstep
                dist += 1
                if degb is not None and degb[i] == 2:
                    k, eoff = _corridor_jump(st, degb, W, i, step, e)
                    if eoff is not None:
                        return dist + eoff
                    if k:
                        i += k * step
                        dist += k
                    while True:
                        dg = degb[i]
                        if dg != 2:
                            break
                        j = i + step
                        if not st[j]:
                            break
                        if j == e:
                            return dist + 1
                        st[j] = 0
                        i = j
                        dist += 1
                    if degb[i] == 1:
                        return -1
            continue
        if 2 <= nf <= 4 and since_check % 4 == 0:
            # Throttled: a jump attempt costs ~2us of detection and
            # scans, so trying on every layer would tax narrow
            # passages that never jump; every 4th layer still catches
            # a long band within a few layers of its entry.
            res = _band_jump(st, W, front, e)
            if res is not None:
                K, eoff, nf_cells, pv_cells = res
                if eoff is not None:
                    return dist + eoff
                if K:
                    front = nf_cells
                    prevf = pv_cells
                    dist += K
                    since_check += K
                    nf = len(front)
                    continue
        dist += 1
        nxt = []
        ap = nxt.append
        for i in front:
            j = i - W
            if st[j]:
                if j == e:
                    return dist
                st[j] = 0
                ap(j)
            j = i + W
            if st[j]:
                if j == e:
                    return dist
                st[j] = 0
                ap(j)
            j = i - 1
            if st[j]:
                if j == e:
                    return dist
                st[j] = 0
                ap(j)
            j = i + 1
            if st[j]:
                if j == e:
                    return dist
                st[j] = 0
                ap(j)
        prevf = front
        front = nxt
        nf = len(front)
        since_check += 1
        if (bitset_fn is not None and type(grid) is int and front
                and nf > _MIN_SWITCH_CELLS
                and since_check >= _REESTIMATE_EVERY):
            since_check = 0
            ncells = nf
            span = (max(front) - min(front)) // W + 1
            winbytes = ((span + 2) * W + 7) >> 3
            if (_est_bitset_us(winbytes, ncells) * _SWITCH_MARGIN
                    < _est_flat_us(ncells)):
                return bitset_fn(R, C, grid,
                                 _cells_to_front([i - W for i in front]),
                                 _cells_to_front([i - W for i in prevf]),
                                 dist, e0)
    return -1


def main():
    import os
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for n in os.listdir(in_dir):
        if n.endswith(".in"):
            name = n
            break
    if name is None:
        name = os.listdir(in_dir)[0]
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    out = []
    for (R, C, grid, s, e) in parse(data):
        out.append(str(solve(R, C, grid, s, e)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "wb") as f:
        f.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
