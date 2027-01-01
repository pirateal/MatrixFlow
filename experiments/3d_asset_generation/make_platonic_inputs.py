#!/usr/bin/env python3
"""Render canonical Platonic solids as studio reference images for TripoSR."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

OUT = Path("platonic-inputs")
OUT.mkdir(exist_ok=True)
PHI = (1 + math.sqrt(5)) / 2

def unique_rows(rows):
    out=[]
    for row in rows:
        if not any(np.allclose(row, x) for x in out):
            out.append(row)
    return np.asarray(out, dtype=float)

def vertices(kind):
    if kind == "tetrahedron":
        return np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)
    if kind == "cube":
        return np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],float)
    if kind == "octahedron":
        return np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
    if kind == "icosahedron":
        return unique_rows([(0,y,z) for y in (-1,1) for z in (-PHI,PHI)] +
                           [(x,0,z) for x in (-1,1) for z in (-PHI,PHI)] +
                           [(x,y,0) for x in (-PHI,PHI) for y in (-1,1)])
    if kind == "dodecahedron":
        a,b=1/PHI,PHI
        return unique_rows([(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)] +
                           [(0,y,z) for y in (-a,a) for z in (-b,b)] +
                           [(x,y,0) for x in (-a,a) for y in (-b,b)] +
                           [(x,0,z) for x in (-b,b) for z in (-a,a)])
    raise ValueError(kind)

def render(kind, index):
    v=vertices(kind)
    # A fixed, oblique studio view with a small per-solid rotation to expose faces.
    ax,ay,az=(0.48,0.62,0.18)
    Rx=np.array([[1,0,0],[0,math.cos(ax),-math.sin(ax)],[0,math.sin(ax),math.cos(ax)]])
    Ry=np.array([[math.cos(ay),0,math.sin(ay)],[0,1,0],[-math.sin(ay),0,math.cos(ay)]])
    Rz=np.array([[math.cos(az),-math.sin(az),0],[math.sin(az),math.cos(az),0],[0,0,1]])
    v=v @ (Rz @ Ry @ Rx).T
    hull=ConvexHull(v)
    scale=145/max(np.max(np.abs(v[:,:2])),1e-6)
    pts=np.column_stack((256+v[:,0]*scale, 260-v[:,1]*scale))
    im=Image.new("RGB",(512,512),(226,231,238))
    d=ImageDraw.Draw(im)
    d.ellipse((95,405,420,455),fill=(195,201,210))
    # Draw facets back-to-front with subtly varied neutral metallic shading.
    tris=[]
    for face in hull.simplices:
        center=v[face].mean(axis=0)
        normal=np.cross(v[face[1]]-v[face[0]],v[face[2]]-v[face[0]])
        normal=normal/(np.linalg.norm(normal)+1e-9)
        light=max(0.0,float(np.dot(normal,np.array([0.3,0.6,0.75]))))
        shade=int(65+145*light)
        color=(int(shade*0.72),int(shade*0.82),min(255,int(shade*1.02)))
        tris.append((float(center[2]),face,color))
    for _,face,color in sorted(tris,key=lambda x:x[0]):
        poly=[tuple(pts[i]) for i in face]
        d.polygon(poly,fill=color,outline=(35,48,65))
    # crisp silhouette/edge network
    edges=set()
    for face in hull.simplices:
        for i in range(3):
            edges.add(tuple(sorted((int(face[i]),int(face[(i+1)%3])))))
    for i,j in edges:
        d.line((tuple(pts[i]),tuple(pts[j])),fill=(35,48,65),width=3)
    d.text((18,18),kind.replace("_"," ").upper(),fill=(30,42,58),stroke_width=0)
    d.text((18,478),"MATRIXFLOW / PLATONIC INPUT",fill=(65,75,90))
    im.save(OUT/f"{index}_{kind}.png")
    print(f"INPUT_CREATED {kind} vertices={len(v)} faces={len(hull.simplices)}")

for i,name in enumerate(("tetrahedron","cube","octahedron","dodecahedron","icosahedron")):
    render(name,i)
print("PLATONIC_INPUTS_CREATED=5")
