"""Reuse the bench's kinematics in a sectional view. Run with Blender -b -P."""

import sys
from pathlib import Path
from math import pi, sin
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig as r
from rig import (
    box,
    cyl,
    move,
    drive,
    path,
    span,
    empty,
    wrap,
    bolt,
    steel,
    slate,
    al,
    black,
    blue,
    aqua,
    amber,
    sc,
)

# Keep the drive, purchase and turning wheel in their own local plane.
for obj in list(sc.objects):
    section = obj.users_collection[0].name[:2]
    keep = (
        section == "00"
        or (
            section == "02"
            and not obj.name.startswith(("Actuator cable", "Stroke graduation"))
        )
        or (
            section == "03"
            and (
                obj.parent in (r.A, r.B, r.D, r.stage)
                or obj in (r.D, r.A)
                or obj.parent
                and obj.parent.parent in (r.A, r.B, r.D)
                or obj.name.startswith(
                    (
                        "A foot",
                        "Axle riser",
                        "D pad",
                        "D anchor",
                        "D tie",
                        "Anchor C",
                        "Post C",
                    )
                )
            )
        )
        or (
            section == "04"
            and (
                obj.parent in (r.A, r.B, r.D, r.stage, r.tracers)
                or obj == r.tracers
                or obj.name.startswith(("471 to B", "Fixed tracer", "B lashing"))
            )
        )
        or (section == "05" and not obj.name.startswith("Service loop"))
    )
    if not keep:
        obj.hide_render = True
        obj.hide_set(True)

r.group("08   Boom | side cutaway")
r.S.location.y = -27
drive(r.S, "location", 0, "873+q")
span("B - sensor", (19, 0, 0), 152, aqua, 0, r.B)
span("Sensor - aft", (52, 0, 0), 175, aqua, -1, r.S)
clew = move("Sail clew", (947, 30, 40), -1)
span("Clew - aft", (0, 0, 0), 153, aqua, 1, clew)
for x in [719, 761, 800, 959, 999, 1039]:
    cyl("Inner tracer", (x - 650, 0, 0), 2.08, 6, r.white, "x", 0.1, r.B)
for x in [38, 78, 118]:
    cyl("Outhaul tracer", (x, 0, 0), 2.08, 6, r.white, "x", 0.1, clew)
for x in (436, 454):
    bolt(x, 6, 6.8, 2)
for x in (1012, 1038):
    bolt(x, 1.5, 10.8)
sky = r.finish("Sky", "B6DCEA")
deck = r.finish("Coachroof", "D8E6EC")
wall = r.finish("Painted spar", "CDD9E1", 0.28)
sail = r.finish("Dacron", "FFFDF4")
seam = r.finish("Reinforcement", "D6DFE4")
r.sc.world.color = (0.46, 0.68, 0.81)
box("Boom aft beam", (565, -18, -3), (1130, 99, 6), wall, 2)
box("Lower flange", (571, -69, 32), (1116, 6, 72), slate, 1.5)
box("Lower lip", (571, -65, 68), (1116, 11, 5), steel, 1)
box("Top track", (540, 18, 12), (1080, 5, 26), slate, 1.4)
box("Upper cut edge", (548, 19, 3), (1095, 5, 7), steel, 1)
box("Mast", (-78, 20, 42), (85, 1080, 95), al, 10)
box("Mast track", (-36, 270, 43), (10, 500, 20), slate, 2)
box("Mast stripe", (-95, 12, 90), (8, 1080, 1), slate, 0.35)
box("Gooseneck", (-16, -5, 32), (55, 32, 37), slate, 6)
cyl("Hinge", (-21, -5, 31), 9, 47, steel, "y")
box("Step", (-78, -483, 43), (122, 24, 136), slate, 6)
box("Cabin top", (329, -514, -4), (1360, 45, 385), deck, 16)
box("Pit end", (1034, -566, -5), (130, 76, 384), wall, 14)
box("Coachroof stripe", (333, -526, 188), (1330, 7, 1), slate, 0.4)


def turn(x, y, a, b):
    p = empty("Fairlead", (x, y, 40))
    cyl("Lead sheave", (0, 0, 0), 16, 12, black, par=p)
    cyl("Cheek", (0, 0, 7), 12, 3, steel, par=p)
    cyl("Bearing", (0, 0, 9), 6, 1, slate, par=p)
    bolt(0, 0, 10, 3, p)
    wrap(p, 16, a, b, blue)


turn(22, -54, 90, 180)
turn(22, -455, 180, 270)
box("Mast foot block", (21, -469, 24), (43, 44, 10), slate, 4)
path("Mast downlead", [(6, -54, 40), (6, -455, 40)], 2, blue)
span("On deck to pit", (22, -471, 40), 1045, blue)
path(
    "Free tail",
    [
        (1067, -471, 40),
        (1085, -475, 43),
        (1103, -488, 45),
        (1110, -510, 49),
        (1111, -562, 52),
    ],
    2,
    blue,
)
for y in range(-93, -435, -47):
    cyl("Stationary lead", (6, y, 40), 2.1, 6, r.white, "y")
for x in range(65, 1041, 47):
    cyl("Stationary control", (x, -471, 40), 2.1, 6, r.white, "x")
box("Deck organizer", (235, -484, 40), (90, 14, 42), steel, 3)
for x in [204, 265]:
    cyl("Organizer roller", (x, -474, 40), 8, 16, slate, "y")
box("Organizer cap", (235, -462, 40), (90, 6, 43), slate, 2)
box("Rope clutch", (838, -478, 40), (96, 25, 37), black, 4)
box("Handle", (834, -459, 40), (109, 14, 28), slate, 4)
box("Locked", (869, -451, 40), (27, 3, 20), amber, 1)
cyl("Handle pivot", (809, -462, 40), 6, 44, al)
for y, rad, h in [
    (-484, 42, 13),
    (-471, 35, 13),
    (-445, 26, 44),
    (-422, 36, 7),
    (-411, 31, 10),
]:
    cyl("Cabintop winch", (944, y, -49), rad, h, steel if h > 12 else black, "y", 2)


# Curved lower sail panel. Fixed tack and a driven clew with illustrative camber.
def panel(u, v):
    return (
        -28 + 975 * u - 260 * u * v,
        30 + 18 * (1 - u) + 490 * v + 9 * sin(u * pi),
        40 + 72 * sin(u * pi) * (1 - 0.35 * v),
    )


rows, cols = 16, 40
grid = [panel(i / cols, j / rows) for j in range(rows + 1) for i in range(cols + 1)]
faces = []
for j in range(rows):
    for i in range(cols):
        k = j * (cols + 1) + i
        faces.append((k, k + 1, k + cols + 2, k + cols + 1))
cloth = r.mesh("Main / illustrative foot", grid, faces, sail)
cloth.data.materials.append(seam)
for i, f in enumerate(cloth.data.polygons):
    f.use_smooth = True
    if i % cols in (0, cols - 1) or i // cols == 0:
        f.material_index = 1
cloth.shape_key_add(name="Basis")
for sign, name in [(1, "Ease"), (-1, "Trim")]:
    k = cloth.shape_key_add(name=name)
    for i, v in enumerate(k.data):
        u = (i % (cols + 1)) / cols
        v.co.x -= 20 * sign * u
        v.co.z += sign * 13 * sin(pi * u)
    d = k.driver_add("value").driver
    var = d.variables.new()
    var.name = "q"
    var.targets[0].id = r.control
    var.targets[0].data_path = '["travel"]'
    d.expression = f"max(0,{sign}*q/20)"
cyl("Clew patch", (-9, 10, 1), 16, 3, slate, par=clew)
cyl("Cringle", (0, 0, 3), 9, 7, amber, par=clew)
cyl("Clew pin", (0, 0, 7), 4, 2, steel, par=clew)
box("Clew slide", (0, -9, -10), (22, 6, 29), black, 1, clew)
root = empty("Section | x aft, z up")
for obj in list(sc.objects):
    if obj != root and obj != r.control and not obj.parent and not obj.hide_render:
        obj.parent = root
root.rotation_euler.x = pi / 2
cam = r.camera("Boom and pit", (505, -41, -193), (36, -1900, 205), 1630)
sc.camera = cam
for frame in range(1, 242):
    sc.frame_set(frame)
    q = r.control["travel"]
    assert abs(r.S.location.x - r.B.location.x - 223) < 0.001
    assert abs(r.B.location.x + clew.location.x - 1597) < 0.001
    assert abs(clew.location.x - 947 + q) < 0.001
sc.frame_set(61)
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active.region_3d
            view.view_location = (505, -41, -193)
            view.view_rotation = cam.rotation_euler.to_quaternion()
            view.view_distance = 1230
            view.view_perspective = "ORTHO"
bpy.ops.wm.save_as_mainfile(filepath=str(r.OUT / "boom.blend"), compress=True)
