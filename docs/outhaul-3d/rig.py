"""Build a self-contained outhaul bench. Run using Blender 5 in background mode."""

from pathlib import Path
from math import sin, cos, pi, radians, isclose
import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"
sc.unit_settings.scale_length = 0.001
sc.unit_settings.length_unit = "MILLIMETERS"
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
sc.render.resolution_percentage = 100
sc.render.fps = 30
sc.display.render_aa = "8"
sh = sc.display.shading
sh.light, sh.color_type = "STUDIO", "MATERIAL"
sh.studio_light = "paint.sl"
sh.show_cavity, sh.cavity_type = True, "BOTH"
sh.curvature_ridge_factor, sh.curvature_valley_factor = 1.1, 1.3
sh.cavity_ridge_factor, sh.cavity_valley_factor = 0.45, 1.3
sh.show_shadows, sh.show_specular_highlight = True, True
sc.display.shadow_focus = 0.65
sh.shadow_intensity = 0.16
sc.world = bpy.data.worlds.new("Studio")
sc.world.color = (0.72, 0.78, 0.83)
sc.view_settings.view_transform = "Standard"
sc.frame_start, sc.frame_end = 1, 240
sc.render.film_transparent = False
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
bpy.context.preferences.filepaths.save_version = 0


def group(name):
    global collection
    collection = bpy.data.collections.new(name)
    sc.collection.children.link(collection)


def finish(name, hexval, metal=0.0, rough=0.42):
    rgb = tuple((v / 255) ** 2.2 for v in bytes.fromhex(hexval))
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.metallic, m.roughness = metal, rough
    return m


ash = finish("Birch / top", "EFE0BB")
ply = finish("Birch / core", "B18C61")
lam = finish("Lamination", "D5B383")
black = finish("Acetal", "202B37", 0.07)
rubber = finish("Elastomer", "111922")
steel = finish("Satin 316", "BBC8D2", 0.58, 0.32)
al = finish("Machined aluminum", "DFE7EB", 0.42, 0.28)
slate = finish("Anodized gunmetal", "496175", 0.4)
ink = finish("Marking", "1E344A")
blue = finish("Control / 4 mm", "085EE0")
aqua = finish("Clew / 4 mm", "00956B")
red = finish("Signal red", "CB3229")
gold = finish("Brass", "D9A044", 0.45)
amber = finish("Moving parts", "FB6918", 0.1)
white = finish("Witness marks", "FCFCF9")
floor = finish("Backdrop", "DAE4E9")


def link(name, data, pos, mat=None, parent=None, bevel=0):
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    if parent:
        obj.parent = parent
    obj.location = pos
    if mat:
        data.materials.append(mat)
    if bevel:
        b = obj.modifiers.new("Edge radii", "BEVEL")
        b.width, b.segments, b.harden_normals = bevel, 3, True
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return obj


def mesh(name, pts, faces, mat, pos=(0, 0, 0), parent=None, bevel=0):
    m = bpy.data.meshes.new(name)
    m.from_pydata(pts, [], faces)
    m.update()
    return link(name, m, pos, mat, parent, bevel)


def slab(name, p, xy, height, mat, bevel=0, parent=None):
    n = len(xy)
    pts = [(x, y, z) for z in (-height / 2, height / 2) for x, y in xy]
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    return mesh(name, pts, faces, mat, p, parent, bevel)


def box(name, p, size, mat, bevel=0, parent=None):
    x, y, z = (u / 2 for u in size)
    return slab(
        name, p, [(-x, -y), (x, -y), (x, y), (-x, y)], z * 2, mat, bevel, parent
    )


def cyl(name, p, r, h, mat, axis="z", bev=0.15, par=None, n=40):
    a = slab(
        name,
        p,
        [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n)) for i in range(n)],
        h,
        mat,
        bev,
        par,
    )
    if axis == "x":
        a.rotation_euler.y = pi / 2
    if axis == "y":
        a.rotation_euler.x = -pi / 2
    for f in list(a.data.polygons)[2:]:
        f.use_smooth = True
    return a


def bolt(x, y, z, r=3, par=None):
    cyl("Socket head", (x, y, z), r, 1.6, steel, bev=0.27, par=par)
    cyl("Hex", (x, y, z + 0.81), r * 0.49, 0.05, rubber, bev=0, par=par, n=6)


def path(name, points, r, mat, parent=None):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.bevel_depth, c.bevel_resolution, c.use_fill_caps = r, 3, True
    spl = c.splines.new("POLY")
    spl.points.add(len(points) - 1)
    for v, p in zip(spl.points, points):
        v.co = (*p, 1)
    return link(name, c, (0, 0, 0), mat, parent)


def label(t, x, y, z, size, mat=ink, par=None):
    c = bpy.data.curves.new(t, "FONT")
    c.body, c.size, c.align_x, c.align_y = t, size, "CENTER", "CENTER"
    c.extrude = 0.04
    return link(t, c, (x, y, z), mat, par)


def empty(name, pos=(0, 0, 0), parent=None):
    o = link(name, None, pos, None, parent)
    o.empty_display_size = 4
    return o


group("00    Motion  |  scrub timeline")
control = empty("INPUT   •   L16 travel from neutral (mm)")
control["travel"] = 0.0
control.id_properties_ui("travel").update(
    min=-20, max=20, description="Positive = extend / ease"
)
for frame, mm in [(1, 20), (16, 20), (106, -20), (136, -20), (226, 20), (241, 20)]:
    control["travel"] = float(mm)
    control.keyframe_insert(data_path='["travel"]', frame=frame)
action = control.animation_data.action
action.name = "AN_Outhaul_Trim_Ease"
curves = action.layers[0].strips[0].channelbag(action.slots[0]).fcurves
for fc in curves:
    for k in fc.keyframe_points:
        k.interpolation = "CONSTANT"
for fc in curves:
    for k in fc.keyframe_points:
        k.interpolation = "BEZIER"
        k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
track = control.animation_data.nla_tracks.new()
track.name = "Trim and ease  |  8 s"
track.strips.new(action.name, 1, action)
control.animation_data.action = None


def drive(o, field, index, expression):
    d = o.driver_add(field, index).driver
    v = d.variables.new()
    v.name = "q"
    v.targets[0].id = control
    v.targets[0].data_path = '["travel"]'
    d.expression = expression


def move(name, pos, factor=1, axis=0):
    a = empty(name, pos)
    drive(a, "location", axis, f"{pos[axis]}+({factor})*q")
    return a


# Board top at z=0. One unit is one millimetre. Mast at x=0.
group("01    Bench  |  1300 x 350")
# Actual slot through all layers for the vertical return.
for z, h, m in [(-9, 18, lam), (-0.55, 1.1, ash)]:
    surf = box("Bench", (650, 0, z), (1300, 350, h), m)
    cut = box("Fairlead opening", (539, 30, -9), (17, 18, 40), black, 2)
    mod = surf.modifiers.new("Weight line slot", "BOOLEAN")
    mod.object = cut
    mod.operation = "DIFFERENCE"
    cut.hide_render = True
    cut.hide_set(True)
    cut.display_type = "WIRE"
for i in range(1, 8):
    box("Ply edge", (650, -175, -i * 2.18), (1298, 0.12, 0.6), ply)
for x in (35, 1265):
    for y in (-140, 140):
        box("Leg", (x, y, -126), (32, 32, 216), slate, 2)
        box("Foot", (x, y, -238), (44, 44, 8), black, 2)
        bolt(x, y, 1, 6)
box("Studio floor", (650, 0, -249), (9000, 9000, 14), floor)
label("O U T H A U L     /     0 1", 200, 124, 0.25, 27)
label("T R A V E L      /      4 0   m m", 1092, 125, 0.25, 17)
for i in range(121):
    x = 50 + i * 10
    box("Scale", (x, -140, 0.1), (0.6, 12 if i % 5 == 0 else 5, 0.17), ink)
    if i % 10 == 0:
        label(str(x), x, -155, 0.2, 9)
box("Datum", (650, -134, 0.08), (1200, 0.6, 0.16), ink)
for x, y, t in [
    (75, -85, "471"),
    (174, -85, "L16   /   50"),
    (280, -85, "A"),
    (445, -85, "C"),
    (650, -85, "B"),
    (1100, -85, "D"),
    (550, 84, "E"),
    (700, 84, "CLEW"),
    (900, 84, "3138"),
]:
    label(t, x, y, 0.18, 17 if len(t) < 2 else 13)
    box(
        "Station",
        (x, y + (-14 if y > 0 else 14), 0.14),
        (17, 2, 0.2),
        amber if x in [280, 700] else slate,
    )

group("02    L16-P  |  linear stage")
stage = move("A  •  carriage + rod", (280, -5, 0))
B = move("B  •  floating block", (650, -27, 40))
S = move("3138  •  inline load cell", (900, 30, 40), -1)
flag = move("Clew mark", (700, 30, 40), -1)
weight = move("Return weight", (539, 30, -95), -1, 2)
box("MGN12 rail", (240, -5, 4), (200, 12, 8), steel, 0.65)
for x in range(152, 340, 25):
    bolt(x, -5, 8, 2.25)
box("MGN12H", (-20, 0, 8), (45.4, 27, 10), slate, 1, stage)
for x in [-40, 0]:
    box("Recirculating end cap", (x, 0, 8), (5.4, 27.2, 10.1), aqua, 0.5, stage)
box("6061 carriage / 6T", (-18, 0, 16), (69, 34, 6), amber, 1.4, stage)
for x in (-30, -10):
    for y in (-10, 10):
        bolt(x, y, 19.65, 2.8, stage)
# Rod at z=30, line at z=40; separate layers at the moving clevis.
box("Rear pin support", (97, -5, 11), (18, 26, 22), slate, 1)
box("Rear eye", (102, -5, 30), (17, 8, 10), black, 2)
box("Gear motor", (112, 4, 30), (20, 37, 18), black, 2.3)
box("Gearbox cover", (112, 24, 30), (19, 6, 17), slate, 1.2)
box("L16 frame", (159, -5, 30), (80, 17, 18), al, 1.6)
for y in (-13.5, 3.5):
    box("Extrusion", (160, y, 30), (72, 1, 6), slate, 0.3)
box("Sleeve", (199, -5, 30), (8, 18, 19), black, 1.4)
box("Badge", (158, -5, 39.06), (54, 13, 0.2), black)
label("L16   /   12 V", 158, -5, 39.3, 6, white)
for x in (106, 118):
    for y in (-9, 17):
        bolt(x, y, 39, 1.45)
cyl("Piston / 9 mm", (-85, 0, 30), 4.5, 98, steel, "x", 0.35, stage)
box("Clevis", (-43, 0, 30), (14, 9, 10), black, 1.5, stage)
for par, x, y in [(stage, -40, 0), (None, 97, -5)]:
    box("Pin mount", (x, y, 22), (12, 15, 6), steel, 0.65, par)
    cyl("M4 pin", (x, y, 30), 2, 16, slate, par=par)
    bolt(x, y, 38, 3.5, par)
path(
    "Actuator cable",
    [
        (113, 26, 28),
        (112, 43, 16),
        (101, 55, 7),
        (71, 61, 3),
        (0, 61, 3),
        (-9, 61, -5),
        (-9, 61, -36),
    ],
    1.8,
    black,
)
for x in (97, 240, 280, 650, 700, 900):
    if x in (97, 240):
        continue
    for d in range(-20, 21, 5):
        y = 60 if x in (700, 900) else -60
        box(
            "Stroke graduation", (x + d, y, 0.2), (1, 9 if d % 20 == 0 else 4, 0.2), ink
        )


group("03    Blocks  |  224 and 2600")
A = empty("A pin", (0, 0, 40), stage)
D = empty("D turn", (1100, 1.5, 40))
E = empty("E downward lead", (550, 30, 29))
E.rotation_euler.x = -pi / 2


# E local y points down. Local +z is global +y.
def wheel(root, r, sense, ratio, large=False):
    wheel = empty("Rotating sheave", parent=root)
    drive(wheel, "rotation_euler", 2, f"{ratio}*q/{r}")
    depth = 8 if not large else 15
    cyl("Groove", (0, 0, 0), r - 2, depth, black, par=wheel)
    for sign in [-1, 1]:
        z = sign * (depth / 2 - 0.8)
        cyl("Rim", (0, 0, z), r, 1.6, slate if large else black, par=wheel)
        for i in range(6):
            t = pi * i / 3
            a = box(
                "Index",
                (r * 0.84 * cos(t), r * 0.84 * sin(t), sign * depth / 2),
                (0.27 * r, 1.65, 0.26),
                white if i else amber,
                0.05,
                wheel,
            )
            a.rotation_euler.z = t
        # Stamped cheeks leave the outer rim and witness marks visible.
        w = 18 if large else 6.6
        span = 49 if large else 22
        shape = [
            (-w * 0.83, -w * 0.54),
            (0, -w),
            (span * 0.77, -w * 0.54),
            (span, -w * 0.47),
            (span, w * 0.47),
            (span * 0.77, w * 0.54),
            (0, w),
            (-w * 0.83, w * 0.54),
        ]
        if sense < 0:
            shape = [(-x, y) for x, y in reversed(shape)]
        slab(
            "Block cheek",
            (0, 0, sign * (depth / 2 + 1.8)),
            shape,
            3.2 if large else 1.45,
            black if large else steel,
            0.65,
            root,
        )
        cyl(
            "Axle housing", (0, 0, sign * (depth / 2 + 3)), w * 0.75, 2, slate, par=root
        )
        cyl("Rivet", (0, 0, sign * (depth / 2 + 4)), w * 0.51, 1.4, steel, par=root)
        cyl(
            "Bore",
            (0, 0, sign * (depth / 2 + 4.72)),
            w * 0.24,
            0.05,
            black,
            bev=0,
            par=root,
        )
    cyl("Axle", (0, 0, 0), 3, depth + 4, steel, par=root)
    if large:
        cyl("Swivel", (-49, 0, 0), 8, 19, steel, "x", 0.6, root)
        cyl("Swivel neck", (-56, 0, 0), 9, 4, slate, "x", 0.5, root)
        path(
            "Bow shackle",
            [
                (-57, 0, -7),
                (-71, 0, -7),
                (-76, 0, -4),
                (-78, 0, 0),
                (-76, 0, 4),
                (-71, 0, 7),
                (-57, 0, 7),
            ],
            2.5,
            steel,
            root,
        )
    else:
        cyl("Link pin", (sense * 19, 0, 0), 2.3, 15, steel, par=root)
        path(
            "Strap",
            [
                (sense * 19, 0, -5),
                (sense * 24, 0, -5),
                (sense * 26, 0, 0),
                (sense * 24, 0, 5),
                (sense * 19, 0, 5),
            ],
            1.1,
            steel,
            root,
        )


wheel(A, 11, -1, 1)
wheel(B, 11, 1, -1)
wheel(D, 28.5, -1, 1, True)
wheel(E, 11, 1, -1)
# A anchored to slider via separate low-profile riser and crosspin.
box("A foot", (0, 0, 24), (15, 15, 10), al, 1, stage)
cyl("Axle riser", (0, 0, 30), 5, 6, slate, par=stage)
box("D pad", (1025, 1.5, 5), (38, 29, 10), steel, 2)
box("D anchor", (1025, 1.5, 22), (10, 13, 27), slate, 1.5)
cyl("D tie", (1025, 1.5, 39), 4, 19, steel, "y")
for x in (1012, 1038):
    bolt(x, 1.5, 10.8)
box("E pad", (569, 30, 4), (27, 25, 8), steel, 1.5)
box("E upright", (569, 30, 15), (8, 10, 18), slate, 1)
cyl("E crosspin", (569, 30, 27), 3, 18, steel, "y")
for y in (22, 38):
    bolt(577, y, 8.8, 2)
box("Cam plinth", (75, -38, 14.5), (24, 48, 29), slate, 2)
box("471 base", (75, -38, 30.5), (24, 48, 3), red, 1.4)
for i in (-1, 1):
    y = -38 + i * 13.5
    cyl("Cam jaw", (75, y, 41), 10.5, 18, black, bev=1.25)
    for j in range(-3, 4):
        t = j * 0.19
        cyl("Tooth", (75 + 10.5 * sin(t), y - i * 10.5 * cos(t), 41), 1, 12, slate)
    bolt(75, y, 50.6, 4)
box("Anchor C", (445, 6, 3), (25, 18, 6), steel, 1)
cyl("Post C", (445, 6, 25), 4.5, 39, slate)
bolt(445, 6, 45, 5)
for x in (436, 454):
    bolt(x, 6, 6.8, 2)

group("04    Line paths  |  4 mm")


def wrap(root, r, a, b, mat):
    ts = [radians(a + (b - a) * i / 64) for i in range(65)]
    path("Wrap", [(r * cos(t), r * sin(t), 0) for t in ts], 2, mat, root)


wrap(A, 11, 90, 270, blue)
wrap(B, 11, -90, 90, blue)
wrap(D, 28.5, -90, 90, aqua)
wrap(E, 11, 180, 270, aqua)


def span(name, p, length, m, slope=0, parent=None, vertical=False):
    a = path(
        name, [(0, 0, 0), (0, 0, -length) if vertical else (length, 0, 0)], 2, m, parent
    )
    a.location = p
    if slope:
        drive(a, "scale", 2 if vertical else 0, f"1+({slope})*q/{length}")


span("471 to B", (22, -38, 40), 628, blue, 1)
span("A to B", (0, -11, 40), 370, blue, 0, stage)
span("A to C", (0, 11, 40), 165, blue, -1, stage)
span("B to D", (19, 0, 0), 431, aqua, -1, B)
span("Sensor to D", (52, 0, 0), 148, aqua, 1, S)
span("E to sensor", (550, 30, 40), 298, aqua, -1)
span("Weight fall", (539, 30, 29), 124, aqua, 1, vertical=True)
for x, y, z in [(34, -38, 40), (437, 6, 40)]:
    cyl("Whipping", (x, y, z), 2.55, 11, ink, "x")
for x in (23, 29):
    cyl("B lashing", (x, 0, 0), 2.6, 6, black, "x", 0.18, B)
# Short bands are material tracers, away from tangencies throughout travel.
tracers = move("Blue middle span / twice carriage speed", (0, 0, 0), 2)
for x in range(350, 600, 36):
    cyl("Tracer", (x, -16, 40), 2.1, 5, white, "x", 0.1, tracers)
for x in range(90, 611, 36):
    cyl("Fixed tracer", (x, -38, 40), 2.08, 4, white, "x")
for x in range(716, 1060, 36):
    cyl("Bottom tracer", (x - 650, 0, 0), 2.12, 5, white, "x", 0.1, B)
for x in [596, 637, 672, 736, 777, 818, 989, 1030, 1065]:
    cyl("Top tracer", (x - 900, 0, 0), 2.12, 5, white, "x", 0.1, S)
for z in (49, 74):
    cyl("Fall tracer", (0, 0, z), 2.12, 5, white, "z", 0.1, weight)
box("Clew flag", (0, 0, 0), (9, 25, 11), amber, 2, flag)
box("Clew index", (0, 0, 5.55), (1.5, 22, 0.2), white, 0, flag)

group("05    3138  |  62 x 50 x 12.5")
shape = [
    (-31, -25),
    (-21, -25),
    (-21, 15),
    (-14, 15),
    (-14, -25),
    (31, -25),
    (31, 25),
    (21, 25),
    (21, -15),
    (14, -15),
    (14, 25),
    (-31, 25),
]
slab("S beam", (0, 0, 0), shape, 12.5, al, 1.1, S)
box("Load cell badge", (0, 0, 6.35), (22, 32, 0.35), slate, 0.45, S)
label("3138", 0, 4, 6.65, 6, white, S)
label("100 kg", 0, -5, 6.65, 4, white, S)
for sign in (-1, 1):
    cyl("M6 eye stem", (sign * 37, 0, 0), 3, 12, steel, "x", 0.25, S)
    cyl("M6 locknut", (sign * 34, 0, 0), 5.5, 5, slate, "x", 0.2, S, 6)
    path(
        "Eye",
        [
            (sign * (49 + 7 * cos(i * pi / 20)), 7 * sin(i * pi / 20), 0)
            for i in range(41)
        ],
        2.4,
        steel,
        S,
    )
    cyl("Thimble", (sign * 55, 0, 0), 2.7, 9, ink, "x", 0.35, S)
box("Sensor support", (0, 0, -18), (18, 32, 31), steel, 1.5, S)
box("Glide", (0, 0, -36.75), (30, 38, 6.5), slate, 1.5, S)
path(
    "Service loop",
    [
        (0, 17, 0),
        (0, 33, -3),
        (-9, 42, -11),
        (-42, 46, -26),
        (-70, 62, -34),
        (-73, 92, -37),
        (-53, 114, -37),
        (-19, 132, -37),
        (-11, 151, -37),
        (-11, 181, -37),
        (-11, 187, -55),
    ],
    1.6,
    black,
    S,
)

group("06    Captive return  |  gravity")
cyl("Stem", (0, 0, -14), 3.5, 29, slate, par=weight)
cyl("End stop", (0, 0, -3), 5, 7, black, par=weight)
for j in range(4):
    cyl("Test disc", (0, 0, -30 - 12 * j), 32, 11.5, gold, bev=1.25, par=weight)
cyl("Weight carrier", (0, 0, -76), 34, 7, slate, par=weight)
for x in (496, 582):
    cyl("Cage post", (x, 30, -118), 4.3, 200, steel)
    bolt(x, 30, 1, 5)
box("Catch plate", (539, 30, -221), (105, 85, 9), slate, 2)
box("Bumper", (539, 30, -212), (72, 70, 9), rubber, 3)


group("07    Cameras")


def camera(name, focus, offset, width):
    cam = bpy.data.cameras.new(name)
    cam.type = "ORTHO"
    cam.ortho_scale = width
    cam.clip_end, cam.clip_start = 12000, 1
    obj = link(name, cam, Vector(focus) + Vector(offset))
    obj.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
    return obj


sc.camera = camera("01   Assembly", (650, 0, -48), (115, -1350, 1410), 1515)
camera("02   Drive", (210, -17, 26), (58, -660, 1140), 416)
camera("03   Lines", (802, 0, 28), (0, -360, 1600), 750)
camera("04   Return", (548, 0, -77), (110, -1600, 120), 742)
camera("06   Purchase", (465, -18, 20), (0, -55, 1600), 564)
camera("05   Plan", (650, 0, 0), (0, 0, 1750), 1400)
for t, n in [
    (1, "Extended"),
    (61, "Neutral"),
    (106, "Trimmed"),
    (136, "Ease"),
    (181, "Neutral"),
    (226, "Extended"),
]:
    sc.timeline_markers.new(n, frame=t)
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.clip_end = 14000
            space.clip_start = 1
            space.overlay.show_overlays = False
            space.region_3d.view_location = (650, 0, -48)
            space.region_3d.view_distance = 1150
            space.region_3d.view_rotation = sc.camera.rotation_euler.to_quaternion()
            space.region_3d.view_perspective = "ORTHO"
            space.shading.color_type = "MATERIAL"
            space.shading.show_cavity = True


def check():
    samples = set()
    for f in range(1, 242):
        sc.frame_set(f)
        q = control["travel"]
        if 16 <= f <= 106:
            samples.add(round(q, 5))
        assert -20.001 <= q <= 20.001
        ax, bx, sx, fx = stage.location.x, B.location.x, S.location.x, flag.location.x
        wz = weight.location.z
        assert abs(ax - 280 - q) < 0.001 and abs(bx - ax - 370) < 0.001
        assert abs(sx + bx - 1550) < 0.001 and abs(fx + bx - 1350) < 0.001
        assert abs(wz + q + 95) < 0.001
        blue_len = (bx - 75) + (bx - ax) + (445 - ax) + 22 * pi
        green_len = (
            (1100 - bx - 19) + (1100 - sx - 52) + (sx - 550 - 52) + (29 - wz) + 34 * pi
        )
        if f == 1:
            baseline = (blue_len, green_len, q)
        assert (
            abs(blue_len - baseline[0]) < 0.001 and abs(green_len - baseline[1]) < 0.001
        )
        if f in (1, 61, 106, 181, 241):
            print("VALIDATED", f, q, ax, bx, sx, fx, wz, blue_len, green_len)
        if f == 106:
            assert isclose(q, -20, abs_tol=0.001)
        if f == 241:
            assert isclose(q, baseline[2])
    assert len(samples) == 91, "Travel should interpolate without steps"
    sc.frame_set(61)


check()
sc.render.filepath = "//preview/"
if __name__ == "__main__":
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "outhaul.blend"), compress=True)
