# Visualizations

Self-contained visualization components. Each component directory exports a
`render(container, data, opts)` module, ships its data under `data/`, and has a
standalone `index.html` for local preview.

- **`lattice-schematic/`** — the folding ensemble of one 18-aa sequence, with a
  "Ligand" toggle that turns it into a fitness view (fitness = f(T) · (−BE)).
- **`lattice-trajectory/`** — an SSWM evolutionary trajectory: fitness and its
  components (f(T), −BE) as three stacked timeseries, with the hovered step's
  native fold shown in an inset.

## Preview

Serve the repo root over HTTP (module imports and `fetch` are blocked on
`file://`), then open a component's `index.html`:

```bash
python -m http.server 8000
# http://localhost:8000/viz/lattice-schematic/index.html
# http://localhost:8000/viz/lattice-trajectory/index.html
```

## Regenerating data

```bash
# folding-ensemble figure (lattice-schematic): a straight ligand ...
python scripts/generate_lattice_schematic.py \
    --sequence MIEKAELSDFFRRFDLFF --ligand-sequence KEVT \
    --ligand-anchor 0,-1 --ligand-direction horizontal --dataset simple

# ... and a bent one, placed by explicit positions
python scripts/generate_lattice_schematic.py \
    --sequence IFKAKADIIPFKVKCFFN --ligand-sequence LLVYAY \
    --ligand-positions '[[2,-1],[1,-1],[1,-2],[0,-2],[0,-3],[1,-3]]' --dataset complex6_scurve

# SSWM trajectory (lattice-trajectory)
python scripts/generate_viz_trajectory.py --chain-length 18 --ligand-sequence KEVT
```

Each writes JSON into the corresponding `viz/<component>/data/` directory, and each committed file
regenerates byte for byte. The other four `lattice-schematic` datasets listed in its `meta.json` are:

| dataset | `--sequence` | `--ligand-sequence` | `--ligand-positions` |
|---|---|---|---|
| `complex6_compact` | `LRPKFLKLHIRIFIKFLP` | `IMWLLY` | `[[2,-2],[2,-1],[1,-1],[0,-1],[0,-2],[1,-2]]` |
| `complex6_L` | `AIFILKADAFDEFMRKFM` | `WAFFFW` | `[[0,-1],[1,-1],[2,-1],[2,-2],[2,-3],[2,-4]]` |
| `complex6_cup` | `IDYLIFMRGFKIMKMFIH` | `AYVMFL` | `[[0,-1],[0,-2],[1,-2],[2,-2],[3,-2],[3,-1]]` |
| `complex6_zigzag` | `RKDMFKFFDFKFSIFKAD` | `LWMAWV` | `[[2,-1],[1,-1],[1,-2],[1,-3],[0,-3],[0,-4]]` |

The bundled IBM Plex Mono fonts are under the SIL Open Font License (`fonts/LICENSE.txt`).
