#!/usr/bin/env python3
"""Convert TripoSR OBJ outputs to Blender-authored GLB and validate mesh geometry."""
import argparse, json, os
from pathlib import Path
import bpy

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()

bpy.ops.wm.read_factory_settings(use_empty=True)
src = Path(a.input)
if hasattr(bpy.ops.wm, "obj_import"):
    bpy.ops.wm.obj_import(filepath=str(src))
else:
    bpy.ops.import_scene.obj(filepath=str(src))
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("NO_MESH_IMPORTED")
for obj in meshes:
    obj.name = "MatrixFlow_" + src.stem
    obj.data.name = obj.name + "_Geometry"
    obj.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
obj.name = "MatrixFlow_" + src.stem
bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
bpy.ops.export_scene.gltf(filepath=a.output, export_format="GLB", use_selection=True)
verts = len(obj.data.vertices)
faces = len(obj.data.polygons)
if verts < 8 or faces < 6 or not Path(a.output).is_file() or Path(a.output).stat().st_size < 1024:
    raise SystemExit(f"INVALID_MESH verts={verts} faces={faces}")
report = {"source": str(src), "glb": a.output, "vertices": verts, "faces": faces,
          "glb_bytes": Path(a.output).stat().st_size, "blender": bpy.app.version_string}
Path(a.output + ".json").write_text(json.dumps(report, indent=2) + "\n")
print("BLENDER_GLB_VALID=" + json.dumps(report, sort_keys=True))
