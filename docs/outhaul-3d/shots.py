import bpy
import os
import json
from bpy_extras.object_utils import world_to_camera_view as project
from mathutils import Vector

s = bpy.context.scene
out = os.environ.get("OUTHAUL_FRAMES", bpy.path.abspath("//frames"))
aboard = bpy.data.filepath.endswith("boom.blend")
cams = sorted([o for o in s.objects if o.type == "CAMERA"], key=lambda o: o.name)
for i in [6] if aboard else [0, 1, 5, 2, 3]:
    if not aboard:
        s.camera = cams[i]
    table = []
    for j in range(91):
        s.frame_set(16 + j)
        v = bpy.context.view_layer
        v.update()
        q = next(x for x in s.objects if x.name.startswith("INPUT"))["travel"]
        xyz = [
            (280 + q, -5, 40),
            (650 + q, -27, 40),
            (700 - q, 30, 40),
            (900 - q, 30, 40),
            (539, 30, -145 - q),
            (1100, 1.5, 40),
            (155, -5, 40),
            (75, -38, 40),
            (445, 6, 40),
            (550, 30, 29),
            (465 + 2 * q, -16, 40),
        ]
        if aboard:
            xyz = [
                (280 + q, -40, -5),
                (650 + q, -40, -27),
                (947 - q, -40, 30),
                (873 + q, -40, -27),
                (235, -40, -470),
                (1100, -40, 1.5),
                (155, -40, -5),
                (838, -40, -465),
                (6, -40, -245),
                (22, -40, -455),
                (0, 0, 0),
            ]
        marks = []
        for xyz1 in xyz:
            a, b, _ = project(s, s.camera, Vector(xyz1))
            marks.append([round(a * 1920), round((1 - b) * 1080)])
        table.append([q, marks])
        s.render.filepath = out + "/s%d/%03d.png" % (i, j)
        bpy.ops.render.render(write_still=True)
    json.dump(table, open(out + "/s%d.json" % i, "w"))
