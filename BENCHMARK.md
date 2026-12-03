# Benchmark

Single-worker pipeline benchmark for trajectory generation.
Run with `python scripts/benchmark.py` (defaults: 18-mer, FWYL ligand, 1 trajectory x 100 steps).
Commit hashes in rows dated before December 2026 are from the development history before this repository's first commit.

## 18-mers

| Parameter | Value |
|-----------|-------|
| Chain length | 18 |
| Ligand | FWYL (anchor (0,-1), horizontal) |
| Trajectories | 1 |
| Steps per trajectory | 100 |
| Ne | 50 |
| Temperature | 1.0 |
| Seed | 42 |

### Results

| Date       | Commit  | Enumeration | Trajectory (100 steps) | Per step | Notes                    |
|------------|---------|-------------|------------------------|----------|--------------------------|
| 2026-05-18 | 388457d | 6.3s        | 283.6s                 | 2.84s    | precomputed energy table |
| 2026-07-19 | 825222d | 6.4s        | 114.4s                 | 1.14s    | int8 pairs + contiguous batch gather (2.5x) |
| 2026-07-19 | 8c49ad7 | 6.4s        | 89.1s                  | 0.89s    | skip negligible confs (exact, 1.3x here; up to ~2-3x when folded) |
| 2026-12-02 | 94145da | 9.3s        | 126.0s                 | 1.26s    | baseline re-measured for the rows below; same folder as 8c49ad7 (numba 0.68.1, numpy 2.5.5) |
| 2026-12-02 | cfc6104 | 1.8s        | 125.0s                 | 1.25s    | incremental contact counting (enumeration 5x) |
| 2026-12-02 | d903975 | 2.9s        | 20.7s                  | 0.21s    | merge identical-contact conformations (6x; enumeration includes the 1.2s merge) |
| 2026-12-02 | fdfb1f8 | 2.9s        | 7.8s                   | 0.08s    | shared prefixes + Boltzmann-factor products (2.7x) |

## 16-mers

| Parameter | Value |
|-----------|-------|
| Chain length | 16 |
| Ligand | FWYL (anchor (0,-1), horizontal) |
| Trajectories | 3 |
| Steps per trajectory | 100 |
| Ne | 1000 |
| Temperature | 1.0 |
| Seed | 42 |

### Results

| Date       | Commit  | Enumeration | 3 traj (100 steps)  | Per step | Notes                     |
|------------|---------|-------------|---------------------|----------|---------------------------|
| 2026-05-18 | e334bb9 | 0.7s        | 40.7s               | 0.14s    | precomputed energy table  |
| 2026-05-18 | 46af608 | 0.7s        | 57.7s               | 0.19s    | batch scoring             |
| 2026-05-18 | 8c6843f | 0.7s        | 64.9s               | 0.22s    | mean-field pruning        |
| 2026-05-16 | 4437759 | 0.8s        | 277.0s              | 0.92s    | numba enumeration         |
| 2026-05-16 | c46e0a6 | 35.7s       | 276.8s              | 0.92s    | enumerate once per worker |
| 2026-05-16 | a7e87db | 36.1s       | 384.9s              | 1.28s    | baseline                  |
