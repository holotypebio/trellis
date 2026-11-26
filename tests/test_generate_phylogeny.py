"""Integration test for the generate_phylogeny.py CLI."""

import json
from unittest.mock import patch

from scripts.generate_phylogeny import main


def test_start_dna_and_additional_ligands(tmp_path):
    out = tmp_path / "phy.json"
    start = "GCTTGTGATGAATTTGGT"  # ACDEFG: 18 nt, sense codons, stop-free
    argv = [
        "generate_phylogeny.py",
        "--ligand-sequence", "FW",
        "--additional-ligands", "WF", "WF",  # duplicate is deduped
        "--chain-length", "6",
        "--n-steps", "5",
        "--max-nodes", "50",
        "--start-dna", start,
        "--seed", "7",
        "--output", str(out),
    ]
    with patch("sys.argv", argv):
        main()

    d = json.loads(out.read_text())

    # Provided start is used verbatim as the root.
    assert d["root_sequence"]["nuc"] == start

    # Explicit per-ligand fitness colorings are present.
    keys = {c["key"] for c in d["meta"]["colorings"]}
    assert {"fitness", "fitness_FW", "fitness_WF"}.issubset(keys)
    assert d["tree"]["node_attrs"].keys() >= {"fitness", "fitness_FW", "fitness_WF"}

    # Provenance is recorded (seed; additional ligands deduped).
    trellis = d["meta"]["extensions"]["trellis"]
    assert trellis["seed"] == 7
    assert trellis["additional_ligands"] == ["WF"]
