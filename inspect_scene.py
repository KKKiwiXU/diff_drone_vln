#!/usr/bin/env python3
"""Quick inspection of USD scene prim names to find floor/ceiling keywords."""
import argparse, os, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True)
p.add_argument("--headless", action="store_true")
args = p.parse_args()

from isaacsim import SimulationApp
sim_app = SimulationApp({"headless": args.headless, "width": 640, "height": 480})

from pxr import Usd, UsdGeom
import numpy as np

stage = Usd.Stage.Open(os.path.abspath(args.scene))

root = None
for c in stage.GetPseudoRoot().GetChildren():
    if c.GetName() in ("Environment", "World", "Root"):
        root = c
        break
if root is None:
    children = [c.GetName() for c in stage.GetPseudoRoot().GetChildren()]
    print(f"Top prims: {children}")
    root = stage.GetPseudoRoot().GetChildren()[0] if children else stage.GetPseudoRoot()

print(f"Root: {root.GetPath()}")
print()

cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

print("=" * 80)
print("All Mesh prims (name, path, bbox z-range, xy-extent):")
print("=" * 80)

meshes = []
for prim in Usd.PrimRange(root):
    if not prim.IsA(UsdGeom.Mesh):
        continue
    vis = UsdGeom.Imageable(prim).ComputeVisibility()
    try:
        r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    except Exception:
        continue
    mn, mx = r.GetMin(), r.GetMax()
    z_thick = mx[2] - mn[2]
    xy_diag = ((mx[0]-mn[0])**2 + (mx[1]-mn[1])**2)**0.5
    meshes.append((prim.GetName(), prim.GetPath().pathString,
                   mn[2], mx[2], z_thick, xy_diag, vis))

meshes.sort(key=lambda m: -m[5])

for name, path, zmin, zmax, zthick, xydiag, vis in meshes[:80]:
    tag = ""
    if zthick < 0.3 and xydiag > 2.0:
        tag = " <<<< SLAB (floor/ceiling candidate)"
    print(f"  {name:40s}  z=[{zmin:+.2f}, {zmax:+.2f}]  "
          f"z_thick={zthick:.3f}  xy={xydiag:.1f}m  vis={vis}{tag}")

print(f"\n  ... {len(meshes)} meshes total")

print()
print("=" * 80)
print("Top-level children of root (depth=1):")
print("=" * 80)
for c in root.GetChildren():
    print(f"  {c.GetName():40s}  type={c.GetTypeName():20s}  path={c.GetPath()}")

print()
print("=" * 80)
print("Unique prim name tokens (first component):")
print("=" * 80)
name_tokens = set()
for prim in Usd.PrimRange(root):
    name_tokens.add(prim.GetName())
for tok in sorted(name_tokens):
    print(f"  {tok}")

sim_app.close()
