"""Lattice ligand shapes: the pool of self-avoiding-walk shapes and their placement below the protein.

Shapes come from ``lattice.enumerate_saws`` (all distinct shapes up to the 8-fold dihedral symmetry) and are placed
below the protein origin: oriented into the half-plane y <= -1 with the top row at y = -1 (adjacent to the protein
start at (0,0)), which reproduces the straight 4-mer's anchor (0,-1) exactly and keeps (0,0) free for every shape.
"""

from trellis.lattice import enumerate_saws

# 2x2 integer matrices for the 8 symmetries of the square lattice.
_DIHEDRAL = [
    (1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0),   # rotations
    (1, 0, 0, -1), (-1, 0, 0, 1), (0, 1, 1, 0), (0, -1, -1, 0),   # reflections
]


def is_straight(shape):
    return len({y for _, y in shape}) == 1 or len({x for x, _ in shape}) == 1


def place_below(shape):
    """Orient a shape into y <= -1 with its widest row at y = -1, min x = 0.

    Returns the placed positions (ordered). Picks the dihedral orientation that
    maximizes the exposed top row (binding interface), deterministically.
    """
    best = None
    for a, b, c, d in _DIHEDRAL:
        pts = [(a * x + b * y, c * x + d * y) for x, y in shape]
        max_y = max(y for _, y in pts)
        min_x = min(x for x, _ in pts)
        placed = [(x - min_x, y - max_y - 1) for x, y in pts]  # top row -> y=-1
        top = sum(1 for _, y in placed if y == -1)
        key = (-top, tuple(sorted(placed)))
        if best is None or key < best[0]:
            best = (key, placed)
    return tuple(best[1])


def shape_pool(length, kind):
    shapes = [tuple(s) for s in enumerate_saws(length, reduce_symmetry=True)]
    straight = tuple((i, 0) for i in range(length))
    if kind == "straight":
        return [straight]
    pool = [s for s in shapes if not is_straight(s)]
    if not pool:
        raise SystemExit(f"no non-straight shapes at length {length}")
    return pool
