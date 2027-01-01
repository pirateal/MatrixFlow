#!/usr/bin/env python3
"""Import a TripoSR GLB in Blender, validate geometry and render a studio preview."""
import argparse, json
from pathlib import Path
import bpy
from mathutils import Vector

argv = __import__("sys").argv
argv = argv[argv.index("--")+1:] if "--" in argv else []
p=argparse.ArgumentParser()
p.add_argument("--input",required=True)
p.add_argument("--name",required=True)
p.add_argument("--output",required=True)
a=p.parse_args(argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.input)
meshes=[o for o in bpy.context.scene.objects if o.type=="MESH"]
if not meshes:
    raise SystemExit("NO_MESH_IMPORTED")
bpy.context.view_layer.update()
coords=[o.matrix_world @ Vector(corner) for o in meshes for corner in o.bound_box]
mins=Vector(tuple(min(v[i] for v in coords) for i in range(3)))
maxs=Vector(tuple(max(v[i] for v in coords) for i in range(3)))
center=(mins+maxs)/2
extent=max(maxs-mins)
if extent <= 1e-6:
    raise SystemExit("DEGENERATE_MESH")
for o in meshes:
    o.location -= center
    o.select_set(True)
bpy.context.view_layer.update()
verts=sum(len(o.data.vertices) for o in meshes)
faces=sum(len(o.data.polygons) for o in meshes)
if verts < 4 or faces < 4:
    raise SystemExit(f"INSUFFICIENT_GEOMETRY vertices={verts} faces={faces}")

# Neutral studio ground and lighting; preserve imported vertex colors/materials.
bpy.ops.mesh.primitive_plane_add(size=200, location=(0,0,-extent*0.58))
ground=bpy.context.object
mat=bpy.data.materials.new("Studio Ground")
mat.diffuse_color=(0.075,0.09,0.12,1)
ground.data.materials.append(mat)

def aim(obj, point):
    obj.rotation_euler=(Vector(point)-obj.location).to_track_quat("-Z","Y").to_euler()

bpy.ops.object.camera_add(location=(extent*2.4,-extent*3.1,extent*2.2))
cam=bpy.context.object
aim(cam,(0,0,0))
cam.data.type="ORTHO"
cam.data.ortho_scale=extent*2.9
bpy.context.scene.camera=cam

for loc,power,size in [((extent*2,-extent*2,extent*3),1500,extent*2),((-extent*2,-extent,extent),900,extent*2)]:
    bpy.ops.object.light_add(type="AREA", location=loc)
    light=bpy.context.object
    light.data.energy=power
    light.data.shape="DISK"
    light.data.size=size
    aim(light,(0,0,0))

scene=bpy.context.scene
scene.render.engine="BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys() else "BLENDER_EEVEE"
scene.render.resolution_x=720
scene.render.resolution_y=720
scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG"
scene.render.filepath=a.output
scene.world.color=(0.12,0.12,0.12)
bpy.ops.render.render(write_still=True)
report={"name":a.name,"input":a.input,"preview":a.output,"mesh_objects":len(meshes),"vertices":verts,"faces":faces,"bounds_extent":float(extent),"blender":bpy.app.version_string}
Path(a.output+".json").write_text(json.dumps(report,indent=2)+"\n")
print("BLENDER_PLATONIC_VALID="+json.dumps(report,sort_keys=True))
