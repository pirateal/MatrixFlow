#!/usr/bin/env python3
"""Create three clean, centered object images for the TripoSR CPU qualification."""
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path("3d-test-inputs")
OUT.mkdir(parents=True, exist_ok=True)
BG = (218, 222, 228)

def save(name, draw_fn):
    im = Image.new("RGB", (512, 512), BG)
    d = ImageDraw.Draw(im)
    # Ground shadow and simple studio floor cue.
    d.ellipse((110, 390, 405, 440), fill=(190, 194, 201))
    draw_fn(d)
    im.save(OUT / f"{name}.png", quality=95)

def crate(d):
    # Isometric sci-fi cargo container, with a distinct silhouette.
    d.polygon([(145,180),(275,120),(385,180),(255,245)], fill=(85,105,125), outline=(35,45,58), width=5)
    d.polygon([(145,180),(255,245),(255,390),(145,325)], fill=(48,65,82), outline=(30,40,52), width=5)
    d.polygon([(255,245),(385,180),(385,325),(255,390)], fill=(65,82,100), outline=(30,40,52), width=5)
    d.line((255,245,255,390), fill=(160,175,185), width=7)
    d.line((145,250,255,315,385,250), fill=(130,150,165), width=8)
    d.rectangle((292,260,345,300), fill=(205,150,55), outline=(35,45,58), width=4)
    d.rectangle((165,205,210,230), fill=(205,150,55), outline=(35,45,58), width=3)

def tree(d):
    # Low-poly evergreen tree.
    d.rectangle((235,300,285,405), fill=(105,72,48), outline=(55,42,32), width=4)
    d.polygon([(260,75),(125,260),(395,260)], fill=(45,115,75), outline=(28,65,48), width=5)
    d.polygon([(260,145),(145,320),(375,320)], fill=(38,98,65), outline=(28,65,48), width=5)
    d.polygon([(260,220),(165,370),(355,370)], fill=(30,82,55), outline=(25,58,42), width=5)
    d.polygon([(260,75),(260,260),(395,260)], fill=(65,140,90))
    d.polygon([(260,145),(260,320),(375,320)], fill=(55,122,78))
    d.polygon([(260,220),(260,370),(355,370)], fill=(45,105,68))

def robot(d):
    # Friendly compact service robot with head, torso, arms and legs.
    d.rounded_rectangle((175,195,337,335), radius=28, fill=(135,155,170), outline=(40,52,65), width=6)
    d.rounded_rectangle((190,85,322,205), radius=30, fill=(185,198,205), outline=(40,52,65), width=6)
    d.rounded_rectangle((215,125,242,158), radius=8, fill=(45,125,175), outline=(25,45,60), width=3)
    d.rounded_rectangle((270,125,297,158), radius=8, fill=(45,125,175), outline=(25,45,60), width=3)
    d.arc((230,145,285,190), 10, 170, fill=(40,52,65), width=4)
    d.line((256,85,256,55), fill=(40,52,65), width=6)
    d.ellipse((245,42,267,64), fill=(220,155,55), outline=(40,52,65), width=3)
    d.rounded_rectangle((112,205,185,300), radius=25, fill=(105,125,142), outline=(40,52,65), width=5)
    d.rounded_rectangle((327,205,400,300), radius=25, fill=(105,125,142), outline=(40,52,65), width=5)
    d.rounded_rectangle((195,320,245,410), radius=12, fill=(75,92,108), outline=(40,52,65), width=5)
    d.rounded_rectangle((267,320,317,410), radius=12, fill=(75,92,108), outline=(40,52,65), width=5)
    d.rectangle((225,235,287,280), fill=(55,125,150), outline=(40,52,65), width=4)

save("cargo_crate", crate)
save("evergreen_tree", tree)
save("service_robot", robot)
print("INPUT_IMAGES_CREATED=3")
