"""
run_blender_render.py  —  Einstein Vision Phase 1
Blender | EEVEE | Per-frame render loop

Updates:
  1) first-person front-camera POV
  2) keeps only ~10 report PNGs total, preferring frames with >2 objects
  3) more robust traffic-light asset import with hierarchy duplication
"""

import bpy
import json
import math
import sys
import subprocess
import shutil
import glob
from pathlib import Path
from mathutils import Vector

# ── Args ──────────────────────────────────────────────────────────────────────
def get_argv():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []

def arg(args, name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default

ARGS           = get_argv()
SCENE_DIR      = Path(arg(ARGS, "--scene_dir",   "outputs/scene1_scene/scene_frames"))
OUT_PATH       = Path(arg(ARGS, "--out",         "outputs/scene1_render.mp4"))
FPS            = int(arg(ARGS,  "--fps",         "20"))
PREVIEW_FRAMES = int(arg(ARGS,  "--preview_frames", "-1"))
START_FRAME    = int(arg(ARGS,  "--start_frame", "-1"))
FRAME_STEP     = int(arg(ARGS,  "--frame_step",  "1"))
SUV_BLEND      = Path(arg(ARGS, "--suv_blend",   "data/Assets/Vehicles/SUV.blend"))
TRUCK_BLEND    = Path(arg(ARGS, "--truck_blend", "data/Assets/Vehicles/Truck.blend"))
PED_BLEND      = Path(arg(ARGS, "--ped_blend",   "data/Assets/Pedestrain.blend"))
TL_BLEND       = Path(arg(ARGS, "--tl_blend",    "data/Assets/TrafficSignal.blend"))
STOP_PNG       = Path(arg(ARGS, "--stop_png",    "data/Assets/StopSignImage.png"))

if not SCENE_DIR.exists():
    raise SystemExit(f"Scene dir not found: {SCENE_DIR}")
if FRAME_STEP < 1:
    FRAME_STEP = 1

# ── Scene environment detection ───────────────────────────────────────────────
def detect_env(frame_data):
    env = frame_data.get("environment", {})
    return {
        "is_foggy":    env.get("is_foggy",    False),
        "is_dark":     env.get("is_dark",     False),
        "brightness":  env.get("brightness",  128.0),
        "lane_conf":   env.get("lane_conf",   1.0),
    }

# ── Scene clear ───────────────────────────────────────────────────────────────
def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for coll in [bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.images, bpy.data.lights, bpy.data.cameras]:
        for x in list(coll):
            if x.users == 0:
                try:
                    coll.remove(x)
                except:
                    pass

# ── Render setup ──────────────────────────────────────────────────────────────
def set_render(out_path, fps):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.fps = fps
    sc.render.resolution_x = 1280
    sc.render.resolution_y = 720
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"

    ev = sc.eevee
    for attr, val in [
        ("taa_render_samples",       1),
        ("use_bloom",                False),
        ("use_gtao",                 False),
        ("use_ssr",                  False),
        ("use_volumetrics",          False),
        ("use_volumetric_lights",    False),
        ("use_volumetric_shadows",   False),
        ("use_shadow",               False),
        ("use_soft_shadows",         False),
    ]:
        if hasattr(ev, attr):
            setattr(ev, attr, val)

    fd = out_path.parent / (out_path.stem + "_frames")
    fd.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return fd

def choose_report_frames(frames, rendered_pngs, keep_n=10):
    """
    Prefer frames with >2 objects. Backfill from all frames if needed.
    """
    if not rendered_pngs:
        return []

    idx_to_png = {}
    for p in rendered_pngs:
        stem = Path(p).stem
        if stem.startswith("frame_"):
            try:
                idx_to_png[int(stem.split("_")[1])] = p
            except:
                pass

    preferred = []
    fallback = []

    for idx, fr in enumerate(frames, start=1):
        p = idx_to_png.get(idx)
        if not p:
            continue
        if len(fr.get("objects", [])) > 2:
            preferred.append(p)
        else:
            fallback.append(p)

    def spread_pick(paths, n):
        if not paths or n <= 0:
            return []
        if len(paths) <= n:
            return paths
        ids = [int(i * (len(paths) - 1) / (n - 1)) for i in range(n)]
        return [paths[i] for i in ids]

    selected = []
    n_pref = min(len(preferred), keep_n)
    selected.extend(spread_pick(preferred, n_pref))

    remaining = keep_n - len(selected)
    if remaining > 0:
        extra = [p for p in fallback if p not in selected]
        selected.extend(spread_pick(extra, remaining))

    if len(selected) < keep_n:
        extra = [p for p in rendered_pngs if p not in selected]
        selected.extend(spread_pick(extra, keep_n - len(selected)))

    selected = sorted(set(selected))
    return selected[:keep_n]

def make_video(frames_dir, out_path, fps, frames_meta, keep_n=10):
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        raise RuntimeError("ffmpeg failed")
    print(f"[OK] Video: {out_path}")

    all_pngs = sorted(glob.glob(str(frames_dir / "frame_*.png")))
    if not all_pngs:
        return

    keep_paths = choose_report_frames(frames_meta, all_pngs, keep_n=keep_n)

    report_dir = out_path.parent / (out_path.stem + "_report_frames")
    report_dir.mkdir(parents=True, exist_ok=True)
    for p in keep_paths:
        shutil.copy2(p, report_dir / Path(p).name)
    print(f"[OK] {len(keep_paths)} report frames → {report_dir}")

    try:
        shutil.rmtree(frames_dir)
        print(f"[OK] Deleted {len(all_pngs)} PNG frames")
    except Exception as e:
        print(f"[WARN] {e}")

# ── Materials ─────────────────────────────────────────────────────────────────
def M(name, base=(1, 1, 1, 1), rough=0.5, em=(0, 0, 0, 1), em_str=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = base
    b.inputs["Roughness"].default_value = rough
    if "Emission Color" in b.inputs:
        b.inputs["Emission Color"].default_value = em
    if "Emission Strength" in b.inputs:
        b.inputs["Emission Strength"].default_value = em_str
    if hasattr(m, "shadow_method"):
        m.shadow_method = "NONE"
    if hasattr(m, "use_cast_shadows"):
        m.use_cast_shadows = False
    return m

def EM(name, r, g, b, strength=1.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (r, g, b, 1.0)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
    if hasattr(m, "shadow_method"):
        m.shadow_method = "NONE"
    if hasattr(m, "use_cast_shadows"):
        m.use_cast_shadows = False
    return m

def IMG_MAT(name, path):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    if not Path(path).exists():
        return EM(name + "_fb", 0.88, 0.05, 0.05, 3.0)

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 3.0
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(str(path), check_existing=True)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(uv.outputs["UV"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], o.inputs["Surface"])
    return m

def set_mat(obj, m):
    if not obj:
        return
    if obj.type == "MESH" and obj.data:
        obj.data.materials.clear()
        obj.data.materials.append(m)
    for c in (obj.children_recursive if hasattr(obj, "children_recursive") else []):
        if c.type == "MESH" and c.data:
            c.data.materials.clear()
            c.data.materials.append(m)

# ── World / camera / lighting ─────────────────────────────────────────────────
def look_at(obj, target):
    d = Vector(target) - Vector(obj.location)
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

BG_NODE = None

def setup_world():
    global BG_NODE
    sc = bpy.context.scene
    w = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    BG_NODE = w.node_tree.nodes.get("Background") or w.node_tree.nodes.new("ShaderNodeBackground")
    BG_NODE.inputs["Color"].default_value = (0.82, 0.82, 0.82, 1.0)
    BG_NODE.inputs["Strength"].default_value = 1.3

    # First-person front-view camera
    cd = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam

    # Front windshield / dash-cam style
    cam.location = (0.0, 2.2, 1.45)
    cam.rotation_euler = (math.radians(88.0), 0.0, 0.0)
    cd.lens = 20

    ld = bpy.data.lights.new("Sun", "SUN")
    ld.energy = 3.5
    if hasattr(ld, "use_shadow"):
        ld.use_shadow = False
    lo = bpy.data.objects.new("Sun", ld)
    sc.collection.objects.link(lo)
    lo.rotation_euler = (math.radians(45), 0, math.radians(35))

def update_world_for_env(env):
    global BG_NODE
    if BG_NODE is None:
        return

    if env["is_foggy"]:
        BG_NODE.inputs["Color"].default_value = (0.93, 0.93, 0.92, 1.0)
        BG_NODE.inputs["Strength"].default_value = 1.8
    elif env["is_dark"]:
        BG_NODE.inputs["Color"].default_value = (0.08, 0.08, 0.10, 1.0)
        BG_NODE.inputs["Strength"].default_value = 0.4
    else:
        BG_NODE.inputs["Color"].default_value = (0.82, 0.82, 0.82, 1.0)
        BG_NODE.inputs["Strength"].default_value = 1.3

# ── Static ground ─────────────────────────────────────────────────────────────
def setup_static_ground():
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 25, -0.05))
    g = bpy.context.active_object
    g.name = "Ground"
    g.data.materials.append(M("GroundMat", base=(0.75, 0.75, 0.73, 1), rough=1.0))

# ── Dynamic lane & path ───────────────────────────────────────────────────────
LANE_PFX = "DynLane_"
PATH_PFX = "EgoPath_"

def clear_dynamic():
    for o in list(bpy.data.objects):
        if o.name.startswith(LANE_PFX) or o.name.startswith(PATH_PFX):
            bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.curves):
        if c.name.startswith(LANE_PFX) or c.name.startswith(PATH_PFX):
            bpy.data.curves.remove(c)
    for m in list(bpy.data.meshes):
        if m.name.startswith(LANE_PFX) or m.name.startswith(PATH_PFX):
            bpy.data.meshes.remove(m)

def px_to_render(px, py, iw, ih):
    horizon = ih * 0.54
    yc = max(float(py), horizon + 1.0)
    v = (yc - horizon) / max(1.0, ih - horizon)
    fw = 55.0 * (1.0 - v) ** 1.35
    lx = (float(px) - iw / 2.0) / (iw / 2.0) * 3.7 * 2.1
    return (1.9 * lx, 5.5 + 0.45 * fw, 0.015)

def add_curve(name, pts, color, bevel=0.025):
    if len(pts) < 2:
        return
    cd = bpy.data.curves.new(name, "CURVE")
    cd.dimensions = "3D"
    cd.fill_mode = "FULL"
    cd.bevel_depth = bevel
    sp = cd.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        x, y, z = p[0], p[1], p[2] if len(p) > 2 else 0.015
        sp.points[i].co = (x, y, z, 1.0)
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)

    if color == "yellow":
        mat = EM("LM_yellow", 1.0, 0.88, 0.04, 2.5)
    elif color == "curb":
        mat = EM("CurbMat", 1.0, 0.22, 0.10, 12.0)
    elif color == "blue":
        mat = EM("LM_blue", 0.05, 0.40, 1.0, 2.0)
    else:
        mat = EM("LM_white", 1.0, 1.0, 1.0, 1.5)

    cd.materials.append(mat)

def add_ribbon(name, left_pts, right_pts, material):
    n = min(len(left_pts), len(right_pts))
    if n < 2:
        return
    verts = []
    for i in range(n):
        verts.append(left_pts[i])
        verts.append(right_pts[i])
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n - 1)]
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    me.from_pydata(verts, [], faces)
    me.update()
    me.materials.append(material)

def draw_dynamic(frame_data, iw, ih, env):
    clear_dynamic()

    raw = frame_data.get("lanes", [])
    left_pts = right_pts = None

    for lane in raw:
        side = lane.get("side", lane.get("lane_id", ""))
        if "points_xy" in lane:
            rpts = [px_to_render(p[0], p[1], iw, ih) for p in lane["points_xy"]]
        elif "points_world" in lane:
            rpts = [(1.9 * p[0], 5.5 + 0.45 * p[1], 0.015) for p in lane["points_world"]]
        else:
            continue

        if len(rpts) < 2:
            continue
        if "left" in side:
            left_pts = rpts
        if "right" in side:
            right_pts = rpts

    road_color = (0.92, 0.92, 0.90, 1) if not env["is_foggy"] else (0.88, 0.88, 0.87, 1)
    road_mat = M("RoadMat", base=road_color, rough=0.95)

    if left_pts and right_pts:
        def offset(pts, amt):
            out = []
            for i, p in enumerate(pts):
                if i == 0:
                    dx, dy = pts[1][0] - p[0], pts[1][1] - p[1]
                else:
                    dx, dy = p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]
                ln = max(0.001, (dx ** 2 + dy ** 2) ** 0.5)
                nx, ny = -dy / ln, dx / ln
                out.append((p[0] + nx * amt, p[1] + ny * amt, 0.0))
            return out

        ol = offset(left_pts, -1.5)
        or_ = offset(right_pts, 1.5)
        add_ribbon(LANE_PFX + "Road", ol, or_, road_mat)

        if not env["is_foggy"]:
            add_ribbon(
                LANE_PFX + "Route",
                [(*p[:2], 0.001) for p in left_pts],
                [(*p[:2], 0.001) for p in right_pts],
                M("RouteMat", base=(0.92, 0.92, 0.80, 1), rough=0.4,
                  em=(0.9, 0.9, 0.6, 1), em_str=0.4),
            )

        add_curve(LANE_PFX + "CurbL", ol, "curb", bevel=0.07)
        add_curve(LANE_PFX + "CurbR", or_, "curb", bevel=0.07)

    else:
        bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 22, 0))
        r = bpy.context.active_object
        r.name = LANE_PFX + "FBRoad"
        r.scale = (5.5, 38.0, 1.0)
        bpy.ops.object.transform_apply(scale=True)
        r.data.materials.append(road_mat)

        for ex in (-5.5, 5.5):
            bpy.ops.mesh.primitive_plane_add(size=2, location=(ex, 22, 0.005))
            e = bpy.context.active_object
            e.name = LANE_PFX + f"FBCurb{ex}"
            e.scale = (0.15, 38.0, 1.0)
            bpy.ops.object.transform_apply(scale=True)
            e.data.materials.append(EM("CurbMat", 1.0, 0.22, 0.10, 12.0))

    if env["is_foggy"]:
        return

    if left_pts:
        add_curve(LANE_PFX + "LineL", left_pts, "white", bevel=0.035)
    if right_pts:
        add_curve(LANE_PFX + "LineR", right_pts, "white", bevel=0.035)

    if not left_pts and not right_pts:
        return

    lp = left_pts or [(p[0] - 3.5, p[1], p[2]) for p in right_pts]
    rp = right_pts or [(p[0] + 3.5, p[1], p[2]) for p in left_pts]
    n = min(len(lp), len(rp))

    center = [((lp[i][0] + rp[i][0]) / 2, (lp[i][1] + rp[i][1]) / 2, 0.012) for i in range(n)]
    widths = [abs(rp[i][0] - lp[i][0]) * 0.55 for i in range(n)]

    verts, faces = [], []
    for i in range(n):
        cx, cy, cz = center[i]
        wloc = max(1.0, min(4.0, widths[i]))
        if i == 0:
            tx, ty = center[1][0] - center[0][0], center[1][1] - center[0][1]
        elif i == n - 1:
            tx, ty = center[-1][0] - center[-2][0], center[-1][1] - center[-2][1]
        else:
            tx, ty = center[i + 1][0] - center[i - 1][0], center[i + 1][1] - center[i - 1][1]
        ln = max(0.001, (tx ** 2 + ty ** 2) ** 0.5)
        nx, ny = -ty / ln, tx / ln
        verts.append((cx + nx * wloc, cy + ny * wloc, cz))
        verts.append((cx - nx * wloc, cy - ny * wloc, cz))

    for i in range(n - 1):
        faces.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))

    path_str = 2.5 if not env["is_dark"] else 1.5
    path_mat = M("EgoPathMat", base=(0.05, 0.35, 0.95, 1), rough=0.1,
                 em=(0.05, 0.40, 1.0, 1), em_str=path_str)

    me = bpy.data.meshes.new(PATH_PFX + "Ribbon")
    ob = bpy.data.objects.new(PATH_PFX + "Ribbon", me)
    bpy.context.scene.collection.objects.link(ob)
    me.from_pydata(verts, [], faces)
    me.update()
    me.materials.append(path_mat)

    add_curve(PATH_PFX + "CL",
              [(c[0], c[1], c[2] + 0.005) for c in center],
              "blue", bevel=0.018)

# ── Asset system ──────────────────────────────────────────────────────────────
def find_root_object(objects):
    if not objects:
        return None

    roots = [o for o in objects if o.parent not in objects]
    if not roots:
        roots = objects

    def hierarchy_score(o):
        dims = o.dimensions.x * o.dimensions.y * o.dimensions.z
        child_mesh_dims = sum(
            c.dimensions.x * c.dimensions.y * c.dimensions.z
            for c in o.children_recursive if c.type == "MESH"
        )
        return dims + child_mesh_dims + 10.0 * len(o.children_recursive)

    return max(roots, key=hierarchy_score)

def append_hierarchy_from_blend(path):
    """
    Append all objects from the blend and return the best hierarchy root.
    """
    if not Path(path).exists():
        return None

    try:
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            object_names = list(src.objects)

        if not object_names:
            return None

        before = set(bpy.data.objects.keys())
        for n in object_names:
            try:
                bpy.ops.wm.append(directory=str(path) + "/Object/", filename=n)
            except:
                pass

        added = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - before if bpy.data.objects.get(n)]
        if not added:
            return None

        root = find_root_object(added)
        print(f"[ASSET] {Path(path).stem}: imported hierarchy root {root.name if root else 'None'}")
        return root
    except Exception as e:
        print(f"[ASSET] Failed hierarchy import {path}: {e}")
        return None

def append_best_mesh(path):
    """
    Good for single-mesh assets like SUV/ped fallback cases.
    """
    if not Path(path).exists():
        return None
    try:
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            names = list(src.objects)

        before = set(bpy.data.objects.keys())
        for n in names:
            try:
                bpy.ops.wm.append(directory=str(path) + "/Object/", filename=n)
            except:
                pass

        added = [
            bpy.data.objects[n]
            for n in set(bpy.data.objects.keys()) - before
            if bpy.data.objects.get(n) and bpy.data.objects[n].type == "MESH"
        ]
        if added:
            best = max(added, key=lambda o: o.dimensions.x * o.dimensions.y * o.dimensions.z)
            print(f"[ASSET] {Path(path).stem}: {best.name}")
            return best
    except Exception as e:
        print(f"[ASSET] Failed {path}: {e}")
    return None

def duplicate_hierarchy(proto_root, name):
    """
    Duplicate an object hierarchy so traffic lights with child lights/meshes
    stay intact.
    """
    old_to_new = {}

    def copy_obj(obj):
        new_obj = obj.copy()
        if obj.data:
            new_obj.data = obj.data.copy()
        bpy.context.scene.collection.objects.link(new_obj)
        old_to_new[obj] = new_obj
        return new_obj

    objs = [proto_root] + list(proto_root.children_recursive)
    for obj in objs:
        copy_obj(obj)

    for obj in objs:
        new_obj = old_to_new[obj]
        if obj.parent in old_to_new:
            new_obj.parent = old_to_new[obj.parent]
            new_obj.matrix_parent_inverse = obj.matrix_parent_inverse.copy()

    root_new = old_to_new[proto_root]
    root_new.name = name
    return root_new

def ph_vehicle(name, ego=False):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    b = bpy.context.active_object
    b.name = name
    b.scale = (1.0, 2.1, 0.45) if ego else (0.95, 2.0, 0.50)
    b.location.z = 0.45
    b.data.materials.append(M("EgoMat" if ego else "VehMat",
        base=(0.02, 0.02, 0.02, 1) if ego else (0.10, 0.45, 0.95, 1), rough=0.35))
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0.25, 1.0))
    roof = bpy.context.active_object
    roof.parent = b
    roof.scale = (0.72, 0.95, 0.28)
    roof.data.materials.append(M("GlassMat", base=(0.08, 0.08, 0.08, 1), rough=0.05))
    return b

def ph_ped(name):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.16, depth=1.05, location=(0, 0, 0.82))
    b = bpy.context.active_object
    b.name = name
    b.data.materials.append(M("PedMat", base=(0.30, 0.30, 0.30, 1), rough=0.9))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(0, 0, 1.43))
    h = bpy.context.active_object
    h.parent = b
    h.data.materials.append(M("PedMat", base=(0.30, 0.30, 0.30, 1), rough=0.9))
    return b

def ph_tl(name):
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.12, depth=6.0, location=(0, 0, 3.0))
    p = bpy.context.active_object
    p.name = name
    p.data.materials.append(M("PoleMat", base=(0.35, 0.35, 0.35, 1), rough=0.8))
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 6.2))
    bx = bpy.context.active_object
    bx.name = name + "_box"
    bx.parent = p
    bx.scale = (0.55, 0.35, 1.4)
    bpy.ops.object.transform_apply(scale=True)
    bx.data.materials.append(M("TLBox", base=(0.08, 0.08, 0.08, 1), rough=0.5))
    for zi, sfx in [(6.85, "_red"), (6.20, "_yellow"), (5.55, "_green")]:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.18, segments=8, ring_count=4, location=(0.36, 0, zi))
        l = bpy.context.active_object
        l.name = name + sfx
        l.parent = p
    tl_set_state(p, "red")
    return p

def tl_set_state(obj, state):
    on = {
        "red":    EM("TL_R", 1.0, 0.1, 0.1, 10),
        "yellow": EM("TL_Y", 1.0, 0.85, 0.1, 10),
        "green":  EM("TL_G", 0.1, 1.0, 0.1, 10),
    }
    off = EM("TL_off", 0.12, 0.12, 0.12, 0.3)

    candidates = [obj] + (list(obj.children_recursive) if hasattr(obj, "children_recursive") else [])
    for c in candidates:
        if c.type != "MESH":
            continue
        nm = c.name.lower()
        for k in ("red", "yellow", "green"):
            if k in nm:
                set_mat(c, on[k] if state == k else off)

def ph_stop(name):
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.reset()
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.rotation_euler[0] = math.radians(90)
    obj.data.materials.append(IMG_MAT("StopMat", STOP_PNG))
    return obj

CACHE = {}

def load_asset(kind):
    if kind in CACHE:
        return CACHE[kind]

    obj = None
    hierarchy = None

    paths = {
        "ego": SUV_BLEND,
        "vehicle": SUV_BLEND,
        "truck": SUV_BLEND,
        "person": PED_BLEND,
        "traffic light": TL_BLEND,
    }
    cols = {
        "ego": (0.02, 0.02, 0.02, 1),
        "vehicle": (0.12, 0.12, 0.14, 1),
        "truck": (0.12, 0.12, 0.14, 1),
        "person": (0.30, 0.30, 0.30, 1),
    }

    if kind == "stop sign":
        obj = ph_stop("_tmpl_stop")

    elif kind == "traffic light":
        hierarchy = append_hierarchy_from_blend(paths[kind])
        obj = hierarchy if hierarchy is not None else ph_tl("_tmpl_tl")

    elif kind in paths:
        hierarchy = append_hierarchy_from_blend(paths[kind])
        if hierarchy is not None:
            obj = hierarchy
        else:
            obj = append_best_mesh(paths[kind])

        if obj and kind in cols:
            set_mat(obj, M(f"Mat_{kind}", base=cols[kind], rough=0.5))

    if obj is None:
        fb = {
            "ego":           lambda: ph_vehicle("_tmpl_ego", True),
            "vehicle":       lambda: ph_vehicle("_tmpl_veh"),
            "truck":         lambda: ph_vehicle("_tmpl_truck"),
            "person":        lambda: ph_ped("_tmpl_ped"),
            "traffic light": lambda: ph_tl("_tmpl_tl"),
            "stop sign":     lambda: ph_stop("_tmpl_stop"),
        }
        obj = fb.get(kind, lambda: ph_vehicle("_tmpl_x"))()

    obj.hide_render = True
    obj.hide_viewport = True
    CACHE[kind] = obj
    return obj

def get_inst(kind, name):
    proto = load_asset(kind)
    return duplicate_hierarchy(proto, name)

def obj_kind(o):
    rk = o.get("render_kind", "")
    cls = o.get("cls_name", "")
    if rk == "vehicle":
        return "truck" if cls == "truck" else "vehicle"
    return rk or "vehicle"

def obj_sort(o):
    tid = o.get("track_id")
    tid = 1e9 if tid is None else tid
    return (tid, o["position_world"][1], o["position_world"][0])

def update_objects(fr, pools, env):
    bkt = {k: [] for k in pools}
    for o in fr["objects"]:
        k = obj_kind(o)
        if k in bkt:
            bkt[k].append(o)
    for k in bkt:
        bkt[k].sort(key=obj_sort)

    for kind, obj_list in pools.items():
        curr = bkt.get(kind, [])

        for i, obj in enumerate(obj_list):
            all_parts = [obj] + (list(obj.children_recursive) if hasattr(obj, "children_recursive") else [])

            if i >= len(curr):
                for part in all_parts:
                    part.hide_render = True
                    part.hide_viewport = True
                continue

            d = curr[i]
            x, y, z = d["position_world"]
            ry = 5.5 + 0.45 * y
            rx = 1.9 * x

            if kind in ("vehicle", "truck"):
                if ry > 32:
                    for part in all_parts:
                        part.hide_render = True
                        part.hide_viewport = True
                    continue
                dist = max(5.0, ry)
                sc = max(2.0, min(4.5, 24.0 / dist))
                obj.scale = (sc, sc, sc)
                obj.rotation_euler = (0, 0, 0)
                rz = 0.20

                bb = d.get("bbox_xyxy", [])
                if len(bb) == 4 and y * abs(bb[2] - bb[0]) > 4500:
                    obj.rotation_euler = (0, 0, math.radians(90))

            elif kind == "person":
                dist = max(5.0, ry)
                sc = max(1.2, min(2.0, 14.0 / dist))
                obj.scale = (sc, sc, sc)
                obj.rotation_euler = (0, 0, math.radians(180))
                rz = 0.05

            elif kind == "traffic light":
                obj.scale = (2.2, 2.2, 2.2)
                rx = 3.8 if rx >= 0 else -3.8
                obj.rotation_euler = (0, math.radians(90), math.radians(90))
                rz = 0.0
                tl_set_state(obj, d.get("state", "unknown"))

            elif kind == "stop sign":
                obj.scale = (1.2, 1.2, 1.2)
                rx = 3.9 if rx >= 0 else -3.9
                rz = 2.0
                obj.rotation_euler = (math.radians(90), 0, 0)

            else:
                rz = z

            obj.location = (rx, ry, rz)

            for part in all_parts:
                part.hide_render = False
                part.hide_viewport = False

# ── Load frames ───────────────────────────────────────────────────────────────
ff = sorted(SCENE_DIR.glob("frame_*.json"))
if not ff:
    raise SystemExit(f"No frames in {SCENE_DIR}")
frames = [json.load(open(f)) for f in ff]

if START_FRAME < 0:
    START_FRAME = next((i for i, fr in enumerate(frames) if fr.get("objects") or fr.get("lanes")), 0)

frames = frames[START_FRAME::FRAME_STEP]
if PREVIEW_FRAMES > 0:
    frames = frames[:PREVIEW_FRAMES]

IW = frames[0].get("image_width", 1280)
IH = frames[0].get("image_height", 720)
print(f"[INFO] {len(frames)} frames  {IW}×{IH}")

# ── Build static scene ────────────────────────────────────────────────────────
clear_scene()
FRAMES_DIR = set_render(OUT_PATH, FPS)
setup_world()
setup_static_ground()

# Logical ego exists, but hide it for true first-person render
ego = get_inst("ego", "EgoVehicle")
ego.location = (0, 4.5, 0.1)
ego.scale = (3.6, 3.6, 3.6)
ego.rotation_euler = (0, 0, 0)
for part in [ego] + (list(ego.children_recursive) if hasattr(ego, "children_recursive") else []):
    part.hide_render = True
    part.hide_viewport = True

KINDS = ["vehicle", "truck", "person", "traffic light", "stop sign"]
max_c = {k: 0 for k in KINDS}

for fr in frames:
    bkt = {k: 0 for k in KINDS}
    for o in fr["objects"]:
        k = obj_kind(o)
        if k in bkt:
            bkt[k] += 1
    for k in KINDS:
        max_c[k] = max(max_c[k], bkt[k])

max_c["stop sign"] = min(max_c["stop sign"], 2)
max_c["traffic light"] = min(max_c["traffic light"], 2)
print(f"[INFO] Pool: {max_c}")

pools = {k: [] for k in KINDS}
for kind, count in max_c.items():
    for i in range(count):
        o = get_inst(kind, f"{kind}_{i}")
        for part in [o] + (list(o.children_recursive) if hasattr(o, "children_recursive") else []):
            part.hide_render = True
            part.hide_viewport = True
        pools[kind].append(o)

# ── Per-frame render loop ─────────────────────────────────────────────────────
print(f"[INFO] Rendering {len(frames)} frames → {FRAMES_DIR}")
last_lane_frame = None

for idx, fr in enumerate(frames, start=1):
    bpy.context.scene.frame_set(idx)

    env = detect_env(fr)
    update_world_for_env(env)

    if fr.get("lanes"):
        last_lane_frame = fr
    lane_src = last_lane_frame if last_lane_frame else fr

    draw_dynamic(lane_src, IW, IH, env)
    update_objects(fr, pools, env)

    bpy.context.scene.render.filepath = str(FRAMES_DIR / f"frame_{idx:04d}.png")
    bpy.ops.render.render(write_still=True)

    if idx <= 3 or idx % 100 == 0:
        fog_str = " [FOG]" if env["is_foggy"] else ""
        dark_str = " [NIGHT]" if env["is_dark"] else ""
        print(f"[FRAME {idx:04d}] obj={len(fr.get('objects', []))} lanes={len(lane_src.get('lanes', []))}{fog_str}{dark_str}")

print("[INFO] Rendering done")
make_video(FRAMES_DIR, OUT_PATH, FPS, frames, keep_n=10)
print("[INFO] Done.")