"""Dump trial2's option-2 v3 stowed pack (their anim3.load() meshes in their anim3.poses(0.0) pose, leg frame, mm).

Runs trial2's own code read-only: no bytecode, and nothing in their tree is written (anim3's file writes are only in
its render paths). Their code needs shapely, which anvil-motion does not:

    cd /mnt/anvil/motion-data/trial2 && PYTHONDONTWRITEBYTECODE=1 \
        uv run --project /mnt/anvil/anvil-motion --with shapely python -B /mnt/anvil/anvil-motion/scripts/trial2_stowed_dump.py

Writes o2v3_stowed.npz in the current directory.
"""
import sys, numpy as np
sys.path.insert(0, "/home/bodas/data/trial2/mech/cad")
sys.dont_write_bytecode = True  # never write into trial2's tree
import anim3
parts = anim3.load()
st = anim3.poses(0.0)
print(type(parts), len(parts), type(st), list(st)[:40])
k = next(iter(parts)); print(k, type(parts[k]))
out = {}
for name, mesh in parts.items():
    T = st.get(name)
    if T is None:
        continue
    T = np.asarray(T)
    V = np.asarray(mesh.vertices)
    Vw = (T[:3, :3] @ V.T).T + T[:3, 3] if T.shape == (4, 4) else None
    if Vw is None: print('pose shape', name, T.shape); continue
    out[name + "__V"] = Vw; out[name + "__F"] = np.asarray(mesh.faces)
np.savez_compressed("o2v3_stowed.npz", **out)
print("saved", len(out) // 2, "parts")
