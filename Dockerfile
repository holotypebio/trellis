FROM python:3.12-slim
COPY . /app
WORKDIR /app
RUN pip install --no-cache-dir ".[aws]"
# Bake the numba compile cache into the image so Batch jobs load the fold_enum
# kernels (cache=True) instead of JIT-compiling in every fresh container. The
# warmup exercises the enumerate + score path; numba specializes on argument
# types (not chain length), so a small chain populates the same cache used at 18.
ENV NUMBA_CACHE_DIR=/opt/numba-cache
RUN python -c "import numpy as np; \
from trellis.energy import load_mj_matrix; \
from trellis.fold_enum import enumerate_conformations; \
from trellis.ligand import create_ligand_from_positions; \
from trellis.sswm import generate_start_sequence, generate_trajectory; \
mj=load_mj_matrix(); \
lig=create_ligand_from_positions('AAAA', ((0,-1),(1,-1),(2,-1),(3,-1))); \
db=enumerate_conformations(12, lig); \
rng=np.random.default_rng(0); \
s=generate_start_sequence(12, lig, mj, min_fitness=-1e9, rng=rng, db=db); \
generate_trajectory(s, lig, mj, n_steps=2, Ne=50.0, rng=rng, db=db); \
print('numba warmup done')"
