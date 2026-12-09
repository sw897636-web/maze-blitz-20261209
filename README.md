# Maze Blitz — Fastest Python Solver

[![make.fun](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)
[![rank](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/sw897636-web/maze-blitz-20261209/rank.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)
[![reward](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/sw897636-web/maze-blitz-20261209/reward.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)

Entry for the [64-Maze Blitz: Fastest Python Solver Wins](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142) bounty on [make.fun](https://make.fun).

For each maze in a batch, find the fewest 4-directional steps from `S` to `E`, or `-1` if unreachable. This is a speed race: entries are ranked by CPU time, so the solver is built for raw speed, not just correctness.

## How it runs

`main.py` (Python 3.13, standard library only) reads the batch from `/input/<id>.in` (or `$MAKEFUN_INPUT_DIR`) and writes one answer per line to `/output/<id>.out` (or `$MAKEFUN_OUTPUT_DIR`). Standard input and output are not used.

## Algorithm

One shared C-speed parser feeds two kernels, picked per maze by a cheap probe:

- **Parser.** The whole file is read as bytes once. Each maze's rows are joined with a guard byte, translated with a 256-byte table (`#` → 0, everything else → 1), and packed into a single Python int with a SWAR compaction (8 open-bytes → 1 byte). One bit per cell, one guard bit per row, so shifts never bleed across rows. `S`/`E` are found with `bytes.find`.
- **Bitset bidirectional BFS (default).** The whole grid is one big int. Each layer is a handful of big-int ops: `((f << 1) | (f >> 1) | (f << W) | (f >> W)) & todo`. The two sides expand in strict alternation, so the first meeting is exactly the shortest path. A `todo = open ^ seen` set avoids a `~seen` allocation per layer. This is ~5 big-int ops per layer regardless of grid size, which is why it crushes flat BFS on open, braided and random-wall mazes.
- **Flat-array BFS (corridor fallback).** After 64 probe expansions, if both frontiers are still tiny (≤ 8 cells) and the search has covered less than 1/16 of the open cells, the maze is a long 1-wide corridor (serpentine / spiral), where bitset layers are pure overhead. It switches to a padded-`bytearray` BFS with unrolled neighbour checks. On a 117×117 serpentine (answer 6728) this is ~4× faster than bitset; on open grids the probe never fires.

## Local verification

- `grade-local` (process driver): **100/100, 3/3 cases** (`ex1-brief`, `ex2-edges`, `p1-practice`), no wall-budget flag.
- Practice file (40 mazes, ~212k cells): ~46 ms wall end-to-end on this VM, of which ~35 ms is the Python interpreter starting; compute is ~9–11 ms.
- Differential fuzz: 604 random mazes (tiny 2×2, 2×120 / 120×2 corridors, dense walls, braided, rooms, serpentines, boxed-in-`S` pockets) against an independent slow BFS reference — **0 mismatches**.
- Determinism: two runs on the practice file produce byte-identical outputs.
- A 244,800-cell mixed batch (32 mazes incl. serpentines) runs in ~67 ms wall and matches the reference exactly — well inside the 0.75 s per-test cap.
