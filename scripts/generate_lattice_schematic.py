"""Precompute the lattice-schematic figure: two ensembles for one 18-aa sequence.

The figure's "Ligand" toggle crossfades between the apo and holo folding
ensembles, illustrating conformational selection. Each of six panels pairs one
member of each ensemble, ranked by equilibrium probability:

- **apo ensemble** — all self-avoiding walks, weight exp(-E_intra/T) / Z_apo.
  Panel 0 is the apo native (the ground state without a ligand).
- **holo ensemble** — the *ligand-avoiding* walks a single fixed ligand allows,
  weight exp(-(E_intra + E_bind)/T) / Z_holo. Panel 0 is the holo native, the
  lowest-total-energy fold; its fraction and binding energy are the true trellis
  quantities, so fitness = f * (-BE) equals ``fitness.compute_fitness``.

Every holo panel is a real member of that one fixed-ligand ensemble — nothing is
re-docked — so its f and binding energy are faithful. The toggle moves the badge
from the apo native to the holo native and fades in the fixed ligand.
"""

import argparse
import json
import random
from math import exp
from pathlib import Path

import numpy as np

from trellis.energy import AA_INDEX, AA_ALPHABET, conformation_energy, load_mj_matrix
from trellis.fold_enum import enumerate_conformations, fold
from trellis.lattice import get_contacts
from trellis.ligand import create_ligand, create_ligand_from_positions

TARGET_NATIVE_F = 0.35   # only used when --sequence is omitted
N_FOLDS = 6              # native A + native B + 4 alternatives
MIN_SHAPE_DIST = 4       # residues that must differ for two folds to be distinct


def conformation_energies(aa_idx: np.ndarray, mj: np.ndarray, db) -> np.ndarray:
    """Intra-protein contact energy of every conformation in *db* for one sequence."""
    cp = db.contact_pairs
    pair_e = mj[aa_idx[cp[:, 0]], aa_idx[cp[:, 1]]]
    csum = np.concatenate(([0.0], np.cumsum(pair_e)))
    off = db.contact_offsets
    return csum[off[1:]] - csum[off[:-1]]


def select_sequence(mj, db, temperature, n_sample, seed):
    """Sample random sequences; return the one whose native f(T) is closest to
    ``TARGET_NATIVE_F``."""
    rng = random.Random(seed)
    length = db.chain_length
    best_seq, best_gap = None, float("inf")
    for _ in range(n_sample):
        seq = "".join(rng.choice(AA_ALPHABET) for _ in range(length))
        aa_idx = np.array([AA_INDEX[a] for a in seq], dtype=np.int64)
        E = conformation_energies(aa_idx, mj, db)
        w = np.exp(-E / temperature)
        gap = abs(float(w.max() / w.sum()) - TARGET_NATIVE_F)
        if gap < best_gap:
            best_seq, best_gap = seq, gap
    return best_seq


def shape_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Number of residues at differing lattice sites between two conformations."""
    return int(np.count_nonzero(np.any(a != b, axis=1)))


def topology(coords) -> frozenset:
    """Orientation-invariant fold identity: its set of non-bonded contacts."""
    return frozenset(get_contacts([(int(x), int(y)) for x, y in coords]))


def fold_record(coords, seq, mj, temperature, Z_apo) -> dict:
    """Build a fold's JSON record (coordinates, intra contacts, apo fraction)."""
    coords = [(int(x), int(y)) for x, y in coords]
    contacts = get_contacts(coords)
    aa = [AA_INDEX[a] for a in seq]
    energies = [float(mj[aa[i], aa[j]]) for i, j in contacts]
    e_intra = float(sum(energies))
    return {
        "conformation": [[x, y] for x, y in coords],
        "intra_contacts": [[int(i), int(j)] for i, j in contacts],
        "intra_contact_energies": energies,
        "energy": e_intra,
        "apo_fraction": float(exp(-e_intra / temperature) / Z_apo),
        "is_apo_native": False,
        "is_holo_native": False,
    }


def select_apo_folds(db, seq, mj, temperature, Z_apo, order, n):
    """The apo native plus the next most-probable, shape-distinct apo folds."""
    folds, chosen = [], []
    for idx in order:
        if len(folds) >= n:
            break
        coords = db.coordinates[int(idx)]
        if any(shape_distance(coords, c) < MIN_SHAPE_DIST for c in chosen):
            continue
        rec = fold_record(coords, seq, mj, temperature, Z_apo)
        rec["is_apo_native"] = int(idx) == int(order[0])
        folds.append(rec)
        chosen.append(coords)
    return folds


def holo_conformation_energies(aa_idx, lig_aa_idx, mj, db):
    """Per-conformation (intra, binding) energy over a ligand-avoiding *db*.

    Both are vectorized prefix sums over the database's stored contact and
    binding pairs, so the whole holo ensemble is scored in one pass.
    """
    cp = db.contact_pairs
    pe = mj[aa_idx[cp[:, 0]], aa_idx[cp[:, 1]]]
    cs = np.concatenate(([0.0], np.cumsum(pe)))
    off = db.contact_offsets
    E_intra = cs[off[1:]] - cs[off[:-1]]
    bp = db.binding_pairs
    be = mj[aa_idx[bp[:, 0]], lig_aa_idx[bp[:, 1]]]
    bcs = np.concatenate(([0.0], np.cumsum(be)))
    boff = db.binding_offsets
    E_bind = bcs[boff[1:]] - bcs[boff[:-1]]
    return E_intra, E_bind


def holo_fold_record(idx, aa, lig_aa, mj, db, lig, E_intra, E_bind, frac, apo_frac):
    """JSON record for one ligand-avoiding fold, carrying its true unbound
    stability and its true bound fitness against the single fixed ligand.

    Coordinates, intra-contacts and protein-ligand binding contacts are read
    straight from the enumeration, so ``apo_fraction`` (weight in the full apo
    ensemble), ``holo_fraction`` and ``binding_energy`` are all real trellis
    quantities for this fold.
    """
    idx = int(idx)
    coords = [(int(x), int(y)) for x, y in db.coordinates[idx]]
    c0, c1 = int(db.contact_offsets[idx]), int(db.contact_offsets[idx + 1])
    intra = [(int(i), int(j)) for i, j in db.contact_pairs[c0:c1]]
    b0, b1 = int(db.binding_offsets[idx]), int(db.binding_offsets[idx + 1])
    binding = [(int(i), int(k)) for i, k in db.binding_pairs[b0:b1]]
    be = float(E_bind[idx])
    return {
        "conformation": [[x, y] for x, y in coords],
        "intra_contacts": [[i, j] for i, j in intra],
        "intra_contact_energies": [float(mj[aa[i], aa[j]]) for i, j in intra],
        "energy": float(E_intra[idx]),
        "apo_fraction": float(apo_frac[idx]),
        "binding_contacts": [[i, k] for i, k in binding],
        "binding_contact_energies": [float(mj[aa[i], lig_aa[k]]) for i, k in binding],
        "binding_energy": be,
        "holo_fraction": float(frac[idx]),
        "fitness": float(frac[idx] * (-be)),
        "ligand_positions": [[int(x), int(y)] for x, y in lig.positions],
        "is_apo_native": False,
        "is_holo_native": False,
    }


def parse_anchor(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"ligand-anchor must be 'x,y', got {value!r}")
    return (int(parts[0]), int(parts[1]))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequence", type=str, default=None,
                   help="amino acid sequence (default: auto-select)")
    p.add_argument("--chain-length", type=int, default=18)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--ligand-sequence", type=str, default=None,
                   help="ligand AA sequence; enables the holo (fitness) regime")
    p.add_argument("--ligand-anchor", type=parse_anchor, default=(0, -1))
    p.add_argument("--ligand-direction", type=str, default="horizontal",
                   choices=["horizontal", "vertical"])
    p.add_argument("--ligand-positions", type=str, default=None,
                   help="explicit ligand positions as JSON [[x,y],...] for a "
                        "complex (bent) shape; overrides anchor/direction")
    p.add_argument("--expected-fitness", type=float, default=None,
                   help="assert the computed fitness matches this value")
    p.add_argument("--dataset", type=str, default="trajectory_final")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-sample", type=int, default=200)
    p.add_argument("--out", type=Path, default=Path("viz/lattice-schematic/data"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mj = load_mj_matrix()
    T = args.temperature

    print(f"Enumerating {args.chain_length}-mer conformations (apo)...")
    db = enumerate_conformations(
        args.chain_length, ligand=None, min_contacts=0, store_coordinates=True
    )
    print(f"  {db.n_conformations} symmetry-reduced conformations")

    if args.sequence:
        seq = args.sequence.upper()
        if len(seq) != args.chain_length:
            raise SystemExit(
                f"--sequence length {len(seq)} != --chain-length {args.chain_length}"
            )
    else:
        print(f"Auto-selecting from {args.n_sample} random sequences...")
        seq = select_sequence(mj, db, T, args.n_sample, args.seed)

    aa_idx = np.array([AA_INDEX[a] for a in seq], dtype=np.int64)
    E = conformation_energies(aa_idx, mj, db)
    Z_apo = float(np.exp(-E / T).sum())
    order = np.argsort(E, kind="stable")

    payload = {
        "dataset": args.dataset,
        "sequence": seq,
        "temperature": T,
        "n_conformations_total": int(db.n_conformations),
        "apo_partition_function": Z_apo,
    }

    if not args.ligand_sequence:
        # Apo-only: the native plus the next most-probable distinct folds, no ligand.
        apo_folds = select_apo_folds(db, seq, mj, T, Z_apo, order, N_FOLDS)
        payload["panels"] = [{"apo": f, "holo": None} for f in apo_folds]
        _write(payload, args)
        return

    # Holo: fix the one ligand. The figure crossfades between two independent,
    # faithful ensembles. With the ligand OFF we show the folds the protein most
    # occupies unbound (highest fraction folded; no ligand drawn). With it ON we
    # show the folds of highest fitness f*(-BE) (the best binders, so the fixed
    # ligand is always well-contacted -- no strange placements). Panels pair the
    # two ensembles by rank for the crossfade. Nothing is re-docked.
    if args.ligand_positions:
        positions = json.loads(args.ligand_positions)
        lig = create_ligand_from_positions(args.ligand_sequence.upper(), positions)
    else:
        lig = create_ligand(
            args.ligand_sequence.upper(), anchor=args.ligand_anchor,
            direction=args.ligand_direction,
        )
    print(f"Folding with ligand {lig.sequence} at {list(lig.positions)}...")
    db_h = enumerate_conformations(args.chain_length, lig, store_coordinates=True)
    res = fold(seq, mj, lig, T, db=db_h, recover_conformation=True)
    BE = res.native_binding_energy
    fitness = res.fraction_folded * (-BE)
    if args.expected_fitness is not None:
        assert abs(fitness - args.expected_fitness) < 1e-2, (
            f"fitness {fitness} != expected {args.expected_fitness}"
        )

    aa = [AA_INDEX[a] for a in seq]
    lig_aa = [AA_INDEX[a] for a in lig.sequence]
    lig_aa_idx = np.array(lig_aa, dtype=np.int64)
    E_intra_h, E_bind_h = holo_conformation_energies(aa_idx, lig_aa_idx, mj, db_h)
    total_h = E_intra_h + E_bind_h
    Z_holo = float(np.exp(-total_h / T).sum())
    frac_h = np.exp(-total_h / T) / Z_holo          # bound fraction
    apo_frac_h = np.exp(-E_intra_h / T) / Z_apo     # per-fold unbound stability
    fitness_h = frac_h * (-E_bind_h)                # per-fold fitness f*(-BE)

    # apo grid: the folds most occupied WITHOUT the ligand (no ligand drawn)
    apo_folds = select_apo_folds(db, seq, mj, T, Z_apo, order, N_FOLDS)

    # holo grid: the highest-fitness ligand-avoiding folds, shape-distinct
    fit_order = np.argsort(fitness_h, kind="stable")[::-1]
    chosen_coords = []

    def take(rank, n):
        picked = []
        for idx in rank:
            if len(picked) >= n:
                break
            coords = db_h.coordinates[int(idx)]
            if any(shape_distance(coords, c) < MIN_SHAPE_DIST for c in chosen_coords):
                continue
            chosen_coords.append(coords)
            picked.append(int(idx))
        return picked

    holo_folds = [
        holo_fold_record(idx, aa, lig_aa, mj, db_h, lig,
                         E_intra_h, E_bind_h, frac_h, apo_frac_h)
        for idx in take(fit_order, N_FOLDS)
    ]
    holo_folds[0]["is_holo_native"] = True   # highest fitness == trellis native

    # the top-fitness holo fold must be the trellis native (fraction + binding),
    # so the badge reads the sequence's true fitness
    assert abs(holo_folds[0]["holo_fraction"] - res.fraction_folded) < 1e-6, (
        f"top-fitness holo fold is not the trellis native "
        f"({holo_folds[0]['holo_fraction']} != {res.fraction_folded})"
    )
    assert abs(holo_folds[0]["binding_energy"] - BE) < 1e-6

    panels = [
        {"apo": apo_folds[i] if i < len(apo_folds) else None,
         "holo": holo_folds[i] if i < len(holo_folds) else None}
        for i in range(N_FOLDS)
    ]

    payload["holo_partition_function"] = Z_holo
    payload["native_binding_energy"] = float(BE)
    payload["fitness"] = float(fitness)
    payload["ligand"] = {
        "sequence": lig.sequence,
        "positions": [[int(x), int(y)] for x, y in lig.positions],
    }
    payload["panels"] = panels

    print(f"sequence:   {seq}")
    print("  apo grid (fraction folded, ligand off) | holo grid (fitness, ligand on)")
    for i in range(N_FOLDS):
        a, h = apo_folds[i], holo_folds[i]
        ncov = len({k for _, k in h["binding_contacts"]})
        print(f"    {i}  apo_f={a['apo_fraction']:.3f}  |  "
              f"fitness={h['fitness']:7.3g}  BE={h['binding_energy']:6.1f}  "
              f"contacts={ncov}/{len(lig.positions)}")
    print(f"native fitness = {res.fraction_folded:.3f} * {-BE:.2f} = {fitness:.3f}")
    _write(payload, args)


def _write(payload, args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.dataset}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
