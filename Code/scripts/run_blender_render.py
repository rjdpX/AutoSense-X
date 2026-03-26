"""
run_blender_render.py  —  Tesla FSD Visualization  Phase 1
Blender 5.1 | EEVEE | Per-frame render loop

Lane format from classical_lane_detector:
  {side, line_type, color, points_xy}  where points_xy = [[x,y],[x,y]] image pixels

Usage (run from tesla_phase1_starter/):
  blender -b -P Code/scripts/run_blender_render.py -- \
      --scene_dir outputs/scene1_scene/scene_frames \
      --out       outputs/scene1_render.mp4 \
      --fps 30    --frame_step 2 \
      --suv_blend   data/Assets/Vehicles/SUV.blend \
      --truck_blend data/Assets/Vehicles/Truck.blend \
      --ped_blend   data/Assets/Pedestrain.blend \
      --tl_blend    data/Assets/TrafficSignal.blend \
      --stop_png    data/Assets/StopSignImage.png
"""
import bpy, json, math, sys, subprocess, shutil
from pathlib import Path
from mathutils import Vector

# ── Args ──────────────────────────────────────────────────────────────────────
def get_argv():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []

def arg(args, name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args): return args[i + 1]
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
if FRAME_STEP < 1: FRAME_STEP = 1

# ── Scene clear ───────────────────────────────────────────────────────────────
def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for coll in [bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.images, bpy.data.lights, bpy.data.cameras]:
        for x in list(coll):
            if x.users == 0:
                try: coll.remove(x)
                except: pass

# ── Render setup ──────────────────────────────────────────────────────────────
def set_render(out_path, fps):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.fps    = fps
    sc.render.resolution_x = 1280; sc.render.resolution_y = 720
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode  = "RGB"
    ev = sc.eevee
    # Disable EVERYTHING that recalculates per-frame based on object positions
    if hasattr(ev, "taa_render_samples"):         ev.taa_render_samples         = 1
    if hasattr(ev, "use_bloom"):                  ev.use_bloom                  = False
    if hasattr(ev, "use_gtao"):                   ev.use_gtao                   = False
    if hasattr(ev, "use_ssr"):                    ev.use_ssr                    = False
    if hasattr(ev, "use_volumetrics"):            ev.use_volumetrics            = False
    if hasattr(ev, "use_volumetric_lights"):      ev.use_volumetric_lights      = False
    if hasattr(ev, "use_volumetric_shadows"):     ev.use_volumetric_shadows     = False
    if hasattr(ev, "use_shadow"):                 ev.use_shadow                 = False
    if hasattr(ev, "use_soft_shadows"):           ev.use_soft_shadows           = False
    if hasattr(ev, "shadow_cube_size"):           ev.shadow_cube_size           = "64"
    if hasattr(ev, "shadow_cascade_size"):        ev.shadow_cascade_size        = "64"
    if hasattr(ev, "use_shadow_high_bitdepth"):   ev.use_shadow_high_bitdepth   = False
    fd = out_path.parent / (out_path.stem + "_frames")
    fd.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return fd

def make_video(frames_dir, out_path, fps, keep_n=5):
    """
    1. Convert all PNGs → MP4
    2. Keep keep_n evenly-spaced frames for the report
    3. Delete all other PNGs
    """
    import glob as _glob

    cmd = ["ffmpeg","-y","-framerate",str(fps),
           "-i", str(frames_dir / "frame_%04d.png"),
           "-c:v","libx264","-pix_fmt","yuv420p","-crf","18",str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr); raise RuntimeError("ffmpeg failed")
    print(f"[OK] Video: {out_path}")

    # Find all rendered PNGs
    all_pngs = sorted(_glob.glob(str(frames_dir / "frame_*.png")))
    if not all_pngs:
        return

    # Pick keep_n evenly spaced frames to save for report
    n = len(all_pngs)
    if n <= keep_n:
        keep_paths = set(all_pngs)
    else:
        indices    = [int(i * (n-1) / (keep_n-1)) for i in range(keep_n)]
        keep_paths = set(all_pngs[i] for i in indices)

    # Copy keepers to output folder alongside the video
    report_dir = out_path.parent / (out_path.stem + "_report_frames")
    report_dir.mkdir(parents=True, exist_ok=True)
    for p in keep_paths:
        dest = report_dir / Path(p).name
        shutil.copy2(p, dest)
    print(f"[OK] {len(keep_paths)} report frames saved → {report_dir}")

    # Delete entire frames dir
    try:
        shutil.rmtree(frames_dir)
        print(f"[OK] Deleted {n} PNG frames")
    except Exception as e:
        print(f"[WARN] Could not delete frames: {e}")

# ── Materials ─────────────────────────────────────────────────────────────────
def M(name, base=(1,1,1,1), rough=0.5, em=(0,0,0,1), em_str=0.0):
    if name in bpy.data.materials: return bpy.data.materials[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = base
    b.inputs["Roughness"].default_value  = rough
    if "Emission Color"    in b.inputs: b.inputs["Emission Color"].default_value    = em
    if "Emission Strength" in b.inputs: b.inputs["Emission Strength"].default_value = em_str
    # Disable shadow casting — prevents background shift when objects enter/leave scene
    if hasattr(m, "shadow_method"):    m.shadow_method    = "NONE"
    if hasattr(m, "use_cast_shadows"): m.use_cast_shadows = False
    return m

def EM(name, r, g, b, strength=1.0):
    if name in bpy.data.materials: return bpy.data.materials[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value    = (r,g,b,1.0)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
    if hasattr(m, "shadow_method"):    m.shadow_method    = "NONE"
    if hasattr(m, "use_cast_shadows"): m.use_cast_shadows = False
    return m

def IMG_MAT(name, path):
    if name in bpy.data.materials: return bpy.data.materials[name]
    if not Path(path).exists():
        print(f"[WARN] PNG not found: {path}")
        return EM(name+"_fb", 0.88, 0.05, 0.05, 3.0)
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    o  = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 3.0
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(str(path), check_existing=True)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(uv.outputs["UV"],     tx.inputs["Vector"])
    nt.links.new(tx.outputs["Color"],  em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], o.inputs["Surface"])
    print(f"[OK] Stop sign PNG loaded: {path}")
    return m

def set_mat(obj, m):
    if not obj or obj.type != "MESH" or not obj.data: return
    obj.data.materials.clear(); obj.data.materials.append(m)
    for c in (obj.children_recursive if hasattr(obj,"children_recursive") else []):
        if c.type == "MESH" and c.data:
            c.data.materials.clear(); c.data.materials.append(m)

# ── Look-at helper ────────────────────────────────────────────────────────────
def look_at(obj, target):
    d = Vector(target) - Vector(obj.location)
    obj.rotation_euler = d.to_track_quat("-Z","Y").to_euler()

# ── World / camera / lighting ─────────────────────────────────────────────────
def setup_world():
    sc  = bpy.context.scene
    w   = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes.get("Background") or \
         w.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value    = (0.82,0.82,0.82,1.0)
    bg.inputs["Strength"].default_value = 1.3

    cd  = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cd)
    sc.collection.objects.link(cam); sc.camera = cam
    cam.location = (-9.5,-9.5,8.2)
    look_at(cam,(0.0,18.0,0.0))
    cd.lens = 28

    ld = bpy.data.lights.new("Sun","SUN"); ld.energy = 4.0
    ld.energy = 3.5
    if hasattr(ld, "use_shadow"):        ld.use_shadow        = False
    if hasattr(ld, "shadow_buffer_bias"): ld.shadow_buffer_bias = 0.0
    lo = bpy.data.objects.new("Sun", ld)
    sc.collection.objects.link(lo)
    lo.rotation_euler = (math.radians(45),0,math.radians(35))

    # No fog volume — volumetrics cause background color shifts per frame in EEVEE

# ── Static ground (always visible, never deleted) ────────────────────────────
def setup_static_ground():
    """
    Static road surface. Always present every frame.
    Lane lines from detections are drawn ON TOP per-frame.
    """
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0,25,-0.05))
    g = bpy.context.active_object; g.name = "Ground"
    g.data.materials.append(M("GroundMat", base=(0.75,0.75,0.73,1), rough=1.0))

    bpy.ops.mesh.primitive_plane_add(size=2, location=(0,22,0))
    r = bpy.context.active_object; r.name = "Road"
    r.scale = (5.5,38.0,1.0); bpy.ops.object.transform_apply(scale=True)
    r.data.materials.append(M("RoadMat", base=(0.88,0.88,0.86,1), rough=0.95))

    # Red curb edges
    for ex in (-5.5, 5.5):
        bpy.ops.mesh.primitive_plane_add(size=2, location=(ex,22,0.005))
        e = bpy.context.active_object; e.name = f"Curb{ex}"
        e.scale = (0.15,38.0,1.0); bpy.ops.object.transform_apply(scale=True)
        e.data.materials.append(EM("CurbMat",1.0,0.22,0.10,12.0))

    # Yellow double center line
    for cx in (-0.18, 0.18):
        bpy.ops.mesh.primitive_plane_add(size=2, location=(cx,22,0.008))
        y = bpy.context.active_object; y.name = f"CL{cx}"
        y.scale = (0.08,38.0,1.0); bpy.ops.object.transform_apply(scale=True)
        y.data.materials.append(EM("YellowMat",1.0,0.88,0.04,2.5))

    # White dashes
    for fy in range(5,45,5):
        for fx in (-2.2, 2.2):
            bpy.ops.mesh.primitive_plane_add(size=2, location=(fx,fy,0.008))
            d = bpy.context.active_object; d.name = f"Dash{fx}_{fy}"
            d.scale = (0.05,1.25,1.0); bpy.ops.object.transform_apply(scale=True)
            d.data.materials.append(EM("WhiteMat",1.0,1.0,1.0,1.2))

# ── Dynamic lane lines ────────────────────────────────────────────────────────
LANE_PFX = "DynLane_"

def clear_lanes():
    for o in list(bpy.data.objects):
        if o.name.startswith(LANE_PFX):
            bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.curves):
        if c.name.startswith(LANE_PFX): bpy.data.curves.remove(c)

def px_to_render(px, py, iw, ih):
    """
    Image pixel → render-space (x, y, z).
    Applies same projection as world_projection then render scaling.
    """
    horizon = ih * 0.54
    yc = max(float(py), horizon + 1.0)
    v  = (yc - horizon) / max(1.0, ih - horizon)
    fw = 55.0 * (1.0 - v) ** 1.35
    lx = (float(px) - iw/2.0) / (iw/2.0) * 3.7 * 2.1
    return (1.9*lx, 5.5 + 0.45*fw, 0.015)

def add_lane_curve(name, pts, color):
    if len(pts) < 2: return
    cd = bpy.data.curves.new(LANE_PFX+name, "CURVE")
    cd.dimensions = "3D"; cd.fill_mode = "FULL"
    cd.bevel_depth = 0.04 if color=="yellow" else 0.025
    sp = cd.splines.new("POLY"); sp.points.add(len(pts)-1)
    for i,(x,y,z) in enumerate(pts): sp.points[i].co = (x,y,z,1.0)
    ob = bpy.data.objects.new(LANE_PFX+name, cd)
    bpy.context.scene.collection.objects.link(ob)
    m = EM(f"LM_{color}", 1.0,0.88,0.04,2.5) if color=="yellow" \
        else EM(f"LM_white",1.0,1.0,1.0,1.5)
    cd.materials.append(m)

def draw_lanes(frame_data, iw, ih):
    clear_lanes()
    raw = frame_data.get("lanes", [])
    if not raw: return

    for i, lane in enumerate(raw):
        color = lane.get("color","white")
        if "points_xy" in lane:
            pts = [px_to_render(p[0],p[1],iw,ih) for p in lane["points_xy"]]
        elif "points_world" in lane:
            pts = [(1.9*p[0], 5.5+0.45*p[1], 0.015) for p in lane["points_world"]]
        else:
            continue
        if len(pts) < 2: continue
        side = lane.get("side", lane.get("lane_id", f"lane{i}"))
        add_lane_curve(f"L{i}_{side}", pts, color)

# ── Asset loader ──────────────────────────────────────────────────────────────
def append_best_mesh(path):
    if not Path(path).exists(): return None
    try:
        with bpy.data.libraries.load(str(path),link=False) as (src,dst):
            names = list(src.objects)
        before = set(bpy.data.objects.keys())
        for n in names:
            try: bpy.ops.wm.append(directory=str(path)+"/Object/", filename=n)
            except: pass
        added = [bpy.data.objects[n] for n in set(bpy.data.objects.keys())-before
                 if bpy.data.objects.get(n) and bpy.data.objects[n].type=="MESH"]
        if added:
            best = max(added,key=lambda o:o.dimensions.x*o.dimensions.y*o.dimensions.z)
            print(f"[ASSET] {Path(path).stem}: {best.name} dims={[round(v,2) for v in best.dimensions]}")
            return best
    except Exception as e:
        print(f"[ASSET] Failed {path}: {e}")
    return None

def dup(proto, name):
    d = proto.copy()
    if proto.data: d.data = proto.data.copy()
    d.name = name
    bpy.context.scene.collection.objects.link(d)
    return d

# Placeholders
def ph_vehicle(name, ego=False):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    b=bpy.context.active_object; b.name=name
    b.scale=(1.0,2.1,0.45) if ego else (0.95,2.0,0.50); b.location.z=0.45
    b.data.materials.append(M("EgoMat" if ego else "VehMat",
        base=(0.02,0.02,0.02,1) if ego else (0.10,0.45,0.95,1),rough=0.35))
    bpy.ops.mesh.primitive_cube_add(size=1.0,location=(0,0.25,1.0))
    roof=bpy.context.active_object; roof.parent=b; roof.scale=(0.72,0.95,0.28)
    roof.data.materials.append(M("GlassMat",base=(0.08,0.08,0.08,1),rough=0.05))
    return b

def ph_truck(name):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    b=bpy.context.active_object; b.name=name
    b.scale=(1.15,3.0,0.7); b.location.z=0.7
    b.data.materials.append(M("TruckMat",base=(0.15,0.15,0.18,1),rough=0.4))
    return b

def ph_ped(name):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.16,depth=1.05,location=(0,0,0.82))
    b=bpy.context.active_object; b.name=name
    b.data.materials.append(M("PedMat",base=(0.30,0.30,0.30,1),rough=0.9))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14,location=(0,0,1.43))
    h=bpy.context.active_object; h.parent=b
    h.data.materials.append(M("PedMat",base=(0.30,0.30,0.30,1),rough=0.9))
    return b

def ph_tl(name):
    # Pole
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.12, depth=6.0, location=(0,0,3.0))
    p = bpy.context.active_object; p.name = name
    p.data.materials.append(M("PoleMat", base=(0.35,0.35,0.35,1), rough=0.8))
    if hasattr(p, "visible_shadow"): p.visible_shadow = False

    # Housing box
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 6.2))
    bx = bpy.context.active_object; bx.name = name+"_box"; bx.parent = p
    bx.scale = (0.55, 0.35, 1.4)
    bpy.ops.object.transform_apply(scale=True)
    bx.data.materials.append(M("TLBox", base=(0.08,0.08,0.08,1), rough=0.5))
    if hasattr(bx, "visible_shadow"): bx.visible_shadow = False

    # 3 light discs — red top, yellow mid, green bottom
    for zi, sfx in [(6.85,"_red"), (6.20,"_yellow"), (5.55,"_green")]:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.18, segments=8, ring_count=4,
                                              location=(0.36, 0, zi))
        l = bpy.context.active_object; l.name = name+sfx; l.parent = p
        if hasattr(l, "visible_shadow"): l.visible_shadow = False

    tl_set_state(p, "red")
    return p

def tl_set_state(obj, state):
    on  = {"red":  EM("TL_R",1.0,0.1,0.1,10),
           "yellow":EM("TL_Y",1.0,0.85,0.1,10),
           "green": EM("TL_G",0.1,1.0,0.1,10)}
    off = EM("TL_off",0.12,0.12,0.12,0.3)
    for c in (obj.children_recursive if hasattr(obj,"children_recursive") else []):
        if c.type != "MESH": continue
        nm = c.name.lower()
        for k in ("red","yellow","green"):
            if k in nm: set_mat(c, on[k] if state==k else off)

def ph_stop(name):
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    obj=bpy.context.active_object; obj.name=name
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True); bpy.context.view_layer.objects.active=obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.reset()
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.rotation_euler[0] = math.radians(90)
    obj.data.materials.append(IMG_MAT("StopMat", STOP_PNG))
    return obj

CACHE = {}
def load_asset(kind):
    if kind in CACHE: return CACHE[kind]
    obj = None
    paths = {"ego":SUV_BLEND,"vehicle":SUV_BLEND,"truck":TRUCK_BLEND,
             "person":PED_BLEND,"traffic light":TL_BLEND}
    cols  = {"ego":(0.02,0.02,0.02,1),"vehicle":(0.12,0.12,0.14,1),
             "truck":(0.90,0.45,0.05,1),"person":(0.30,0.30,0.30,1)}

    if kind == "stop sign":
        obj = ph_stop("_tmpl_stop")
    elif kind in paths:
        obj = append_best_mesh(paths[kind])
        if obj and kind in cols:
            set_mat(obj, M(f"Mat_{kind}",base=cols[kind],rough=0.5))

    if obj is None:
        fb = {"ego":lambda:ph_vehicle("_tmpl_ego",True),
              "vehicle":lambda:ph_vehicle("_tmpl_veh"),
              "truck":lambda:ph_truck("_tmpl_truck"),
              "person":lambda:ph_ped("_tmpl_ped"),
              "traffic light":lambda:ph_tl("_tmpl_tl"),
              "stop sign":lambda:ph_stop("_tmpl_stop")}
        obj = fb.get(kind, lambda:ph_vehicle("_tmpl_x"))()
        print(f"[ASSET] {kind}: placeholder")

    obj.hide_render=True; obj.hide_viewport=True
    CACHE[kind]=obj; return obj

def get_inst(kind, name): return dup(load_asset(kind), name)

# ── Object kind ───────────────────────────────────────────────────────────────
def obj_kind(o):
    rk=o.get("render_kind",""); cls=o.get("cls_name","")
    if rk=="vehicle": return "truck" if cls=="truck" else "vehicle"
    return rk or "vehicle"

def obj_sort(o):
    tid=o.get("track_id"); tid=1e9 if tid is None else tid
    return (tid,o["position_world"][1],o["position_world"][0])

# ── Per-frame object update ───────────────────────────────────────────────────
def update_objects(fr, pools):
    bkt = {k:[] for k in pools}
    for o in fr["objects"]:
        k=obj_kind(o)
        if k in bkt: bkt[k].append(o)
    for k in bkt: bkt[k].sort(key=obj_sort)

    for kind, obj_list in pools.items():
        curr = bkt.get(kind,[])
        for i,obj in enumerate(obj_list):
            if i >= len(curr):
                obj.hide_render=True; obj.hide_viewport=True; continue
            d=curr[i]
            x,y,z = d["position_world"]
            ry = 5.5 + 0.45*y
            rx = 1.9 * x

            if kind in ("vehicle","truck"):
                if ry > 32:
                    obj.hide_render=True; obj.hide_viewport=True; continue
                dist  = max(5.0,ry)
                sc    = max(2.0,min(5.2 if kind=="truck" else 4.5,
                                    (28.0 if kind=="truck" else 24.0)/dist))
                obj.scale=(sc,sc,sc); obj.rotation_euler=(0,0,0); rz=0.20
                # Horizontal vehicle detection: depth * pixel_width > threshold
                bb = d.get("bbox_xyxy",[])
                if len(bb)==4:
                    px_len = abs(bb[2]-bb[0])
                    if y * px_len > 4500:
                        obj.rotation_euler=(0,0,math.radians(90))

            elif kind=="person":
                dist=max(5.0,ry); sc=max(1.2,min(2.0,14.0/dist))
                obj.scale=(sc,sc,sc)
                obj.rotation_euler=(0,0,math.radians(180)); rz=0.05

            elif kind=="traffic light":
                obj.scale=(2.2,2.2,2.2)
                rx=3.8 if rx>=0 else -3.8
                # Rotate 90deg on Y and Z to orient the asset correctly
                obj.rotation_euler=(0, math.radians(90), math.radians(90))
                rz=0.0; tl_set_state(obj,d.get("state","unknown"))

            elif kind=="stop sign":
                obj.scale=(1.2,1.2,1.2)
                rx=3.9 if rx>=0 else -3.9
                rz=2.0; obj.rotation_euler=(math.radians(90),0,0)
            else:
                rz=z

            obj.location=(rx,ry,rz)
            obj.hide_render=False; obj.hide_viewport=False

# ── Load frames ───────────────────────────────────────────────────────────────
ff = sorted(SCENE_DIR.glob("frame_*.json"))
if not ff: raise SystemExit(f"No frames in {SCENE_DIR}")
frames = [json.load(open(f)) for f in ff]

if START_FRAME < 0:
    START_FRAME = next((i for i,fr in enumerate(frames)
                        if fr.get("objects") or fr.get("lanes")),0)
frames = frames[START_FRAME::FRAME_STEP]
if PREVIEW_FRAMES > 0: frames = frames[:PREVIEW_FRAMES]

IW = frames[0].get("image_width",  1280)
IH = frames[0].get("image_height", 720)

print(f"[INFO] {len(frames)} frames  {IW}×{IH}")
if frames[0].get("lanes"):
    print(f"[INFO] Lane keys: {list(frames[0]['lanes'][0].keys())}")

# ── Build static scene ────────────────────────────────────────────────────────
clear_scene()
FRAMES_DIR = set_render(OUT_PATH, FPS)
setup_world()
setup_static_ground()

# Ego car
ego=get_inst("ego","EgoVehicle")
ego.location=(0,4.5,0.1); ego.scale=(3.6,3.6,3.6)
ego.rotation_euler=(0,0,0); ego.hide_render=False; ego.hide_viewport=False

# Object pools
KINDS = ["vehicle","truck","person","traffic light","stop sign"]
max_c = {k:0 for k in KINDS}
for fr in frames:
    bkt={k:0 for k in KINDS}
    for o in fr["objects"]:
        k=obj_kind(o)
        if k in bkt: bkt[k]+=1
    for k in KINDS: max_c[k]=max(max_c[k],bkt[k])
max_c["stop sign"]     = min(max_c["stop sign"],2)
max_c["traffic light"] = min(max_c["traffic light"],2)
print(f"[INFO] Pool: {max_c}")

pools={k:[] for k in KINDS}
for kind,count in max_c.items():
    for i in range(count):
        o=get_inst(kind,f"{kind}_{i}")
        o.hide_render=True; o.hide_viewport=True
        pools[kind].append(o)

# ── Per-frame render loop ─────────────────────────────────────────────────────
print(f"[INFO] Rendering {len(frames)} frames → {FRAMES_DIR}")
last_lane_frame = None

for idx,fr in enumerate(frames, start=1):
    bpy.context.scene.frame_set(idx)

    if fr.get("lanes"):
        last_lane_frame = fr
    lane_src = last_lane_frame if last_lane_frame else fr
    draw_lanes(lane_src, IW, IH)

    update_objects(fr, pools)

    bpy.context.scene.render.filepath = str(FRAMES_DIR / f"frame_{idx:04d}.png")
    bpy.ops.render.render(write_still=True)

    if idx <= 3 or idx%100==0:
        print(f"[FRAME {idx:04d}] obj={len(fr.get('objects',[]))} lanes={len(lane_src.get('lanes',[]))}")

print("[INFO] Rendering done")
make_video(FRAMES_DIR, OUT_PATH, FPS)
print("[INFO] Done.")