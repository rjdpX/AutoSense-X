"""
Phase 1 — Tesla FSD Visualization
Blender 5.1 | GPU rendering | SUV asset + procedural stop sign
"""
import bpy, sys, os, json, math, argparse, subprocess, glob
from pathlib import Path
from mathutils import Vector, Euler

_ASSETS_DIR = ""

def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--json",    required=True)
    p.add_argument("--assets",  required=True)
    p.add_argument("--video",   required=True)
    p.add_argument("--output",  required=True)
    p.add_argument("--width",   type=int,   default=1920)
    p.add_argument("--height",  type=int,   default=1080)
    p.add_argument("--fps",     type=float, default=30.0)
    p.add_argument("--samples", type=int,   default=8)
    return p.parse_args(argv)

RW = 7.4; CX = 7.0; LX = 3.7; RY = 80.0

def M(name, r, g, b, a=1.0, strength=1.0):
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name)
    m.node_tree.nodes.clear()
    o = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
    e = m.node_tree.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (r, g, b, a)
    e.inputs[1].default_value = strength
    m.node_tree.links.new(e.outputs[0], o.inputs[0])
    return m

def setmat(obj, mat):
    if obj.data and hasattr(obj.data, 'materials'):
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    for c in obj.children_recursive:
        if c.data and hasattr(c.data, 'materials'):
            c.data.materials.clear()
            c.data.materials.append(mat)

def box(name, x, y, z, sx, sy, sz):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x,y,z))
    o = bpy.context.active_object
    o.name = name; o.scale = (sx,sy,sz)
    bpy.ops.object.transform_apply(scale=True)
    return o

def cyl(name, x, y, z, r, h, verts=12):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=(x,y,z))
    o = bpy.context.active_object; o.name = name; return o

def sph(name, x, y, z, r, segs=10):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=segs, ring_count=segs//2, location=(x,y,z))
    o = bpy.context.active_object; o.name = name; return o

def join(parts, name):
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    r = bpy.context.active_object; r.name = name; return r

def ground_obj(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    min_z = min((obj.matrix_world @ Vector(v)).z for v in obj.bound_box)
    obj.location.z -= min_z
    bpy.ops.object.transform_apply(location=True)
    obj.location.z = 0
    return obj

def _apply_rot(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(rotation=True)

def make_car_proto():
    suv_path = Path(_ASSETS_DIR) / "Vehicles" / "SUV.blend"
    if not suv_path.exists():
        return _make_box_car()
    with bpy.data.libraries.load(str(suv_path), link=False) as (src, dst):
        dst.objects = ["Jeep_3_"]
    added = []
    for obj in dst.objects:
        if obj is None: continue
        bpy.context.collection.objects.link(obj)
        added.append(obj)
    if not added: return _make_box_car()
    car = added[0]
    bpy.ops.object.select_all(action='DESELECT')
    car.select_set(True)
    bpy.context.view_layer.objects.active = car
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    dims = car.dimensions
    max_dim = max(dims.x, dims.y, dims.z)
    if max_dim > 0.01:
        sf = 4.5 / max_dim
        car.scale = Vector((sf, sf, sf))
        bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    min_z = min((car.matrix_world @ Vector(v)).z for v in car.bound_box)
    car.location.z -= min_z
    bpy.ops.object.transform_apply(location=True)
    car.location = Vector((0,0,0))
    car.name = "_proto_car"
    car.hide_viewport = True; car.hide_render = True
    print(f"[SUV] FINAL dims={[round(v,3) for v in car.dimensions]}")
    return car

def _make_box_car():
    W, L, H = 1.9, 4.5, 1.5
    parts = [box("_cb",0,0,H*.30,W,L,H*.52), box("_cr",0,L*.02,H*.52+H*.20,W*.72,L*.46,H*.36)]
    car = join(parts, "_proto_car")
    ground_obj(car)
    car.hide_viewport = True; car.hide_render = True
    return car

def make_ped_proto():
    H = 1.75
    parts = [
        cyl("_pl",0,0,H*.20,.13,H*.38,8), cyl("_pt",0,0,H*.57,.18,H*.32,8),
        sph("_ph",0,0,H*.88,H*.10,8),
        cyl("_pa_l",-.22,0,H*.56,.07,H*.28,6), cyl("_pa_r",.22,0,H*.56,.07,H*.28,6),
    ]
    for arm in parts[3:]:
        arm.rotation_euler = Euler((0,math.radians(12*(1 if arm.location.x<0 else -1)),0))
        bpy.ops.object.select_all(action='DESELECT')
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.transform_apply(rotation=True)
    ped = join(parts, "_proto_ped")
    ground_obj(ped)
    ped.hide_viewport = True; ped.hide_render = True
    return ped

_protos = {}
def get_proto(key, fn):
    if key not in _protos: _protos[key] = fn()
    return _protos[key]

def inst(key, fn, name, mat):
    proto = get_proto(key, fn)
    o = proto.copy()
    if proto.data: o.data = proto.data.copy()
    bpy.context.collection.objects.link(o)
    o.name = name; o.hide_viewport = False; o.hide_render = False
    setmat(o, mat)
    return o

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=True)
    for d in [bpy.data.meshes, bpy.data.curves, bpy.data.cameras,
              bpy.data.lights, bpy.data.materials]:
        for x in list(d):
            try: d.remove(x)
            except: pass
    _protos.clear()

def enable_gpu():
    """Enable GPU rendering — tries OPTIX first (faster), then CUDA."""
    sc = bpy.context.scene
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dtype in ["OPTIX", "CUDA", "HIP", "METAL"]:
            try:
                prefs.compute_device_type = dtype
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type != "CPU"]
                if gpus:
                    for d in prefs.devices:
                        # Use GPU only, explicitly disable CPU
                        d.use = (d.type != "CPU")
                    # Also tell Cycles to NOT use CPU at all
                    prefs.use_synchronize = False
                    sc.cycles.device = "GPU"
                    names = [d.name for d in gpus]
                    print(f"[GPU] ✓ {dtype}: {names}")
                    return True
            except Exception as e:
                continue
        sc.cycles.device = "CPU"
        print("[GPU] No GPU found — using CPU")
        return False
    except Exception as e:
        print(f"[GPU] Error: {e} — using CPU")
        sc.cycles.device = "CPU"
        return False

def setup_render(W, H, fps, samples, out):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    # Enable GPU first
    enable_gpu()

    # Sample count — low is fine for emission-only materials
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True

    # Adaptive sampling stops early when pixel converges
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold    = 0.01
    sc.cycles.adaptive_min_samples  = 4

    # Minimal light bounces — emission materials need almost none
    sc.cycles.max_bounces          = 2
    sc.cycles.diffuse_bounces      = 1
    sc.cycles.glossy_bounces       = 1
    sc.cycles.transmission_bounces = 1
    sc.cycles.volume_bounces       = 0

    # Max GPU tile size — fills VRAM with work
    sc.cycles.tile_size = 4096  # use as much VRAM as possible

    # Persistent data — keep scene in GPU VRAM between frames (big speedup)
    sc.render.use_persistent_data = True

    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.fps = int(fps)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode  = "RGBA"
    sc.render.film_transparent = True

    fd = out.replace(".mp4", "_frames/")
    os.makedirs(fd, exist_ok=True)
    sc.render.filepath = os.path.join(fd, "frame_")
    sc["_out"] = out; sc["_frames"] = fd; sc["_fps"] = fps

def setup_world():
    sc = bpy.context.scene
    w = sc.world or bpy.data.worlds.new("W"); sc.world = w
    w.node_tree.nodes.clear()
    t = w.node_tree
    o = t.nodes.new("ShaderNodeOutputWorld")
    b = t.nodes.new("ShaderNodeBackground")
    b.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    b.inputs[1].default_value = 2.5
    t.links.new(b.outputs[0], o.inputs[0])

def setup_lighting():
    bpy.ops.object.light_add(type='AREA', location=(0,10,35))
    a = bpy.context.active_object
    a.data.energy = 8000; a.data.size = 50
    a.rotation_euler = Euler((math.radians(10),0,0))

def setup_camera():
    bpy.ops.object.camera_add(location=(0,-7,18))
    c = bpy.context.active_object
    c.rotation_euler = Euler((math.radians(52),0,0))
    c.data.lens = 24; c.data.clip_end = 500
    bpy.context.scene.camera = c

def build_road():
    def pl(nm,sx,sy,x,y,z=0):
        bpy.ops.mesh.primitive_plane_add(size=1,location=(x,y,z))
        o = bpy.context.active_object; o.name = nm; o.scale = (sx,sy,1)
        bpy.ops.object.transform_apply(scale=True); return o
    setmat(pl("Road",RW*2,RY,0,RY/2),      M("road",.80,.80,.78,strength=.88))
    for x in [-CX, CX]:
        setmat(pl(f"curb{x}",.38,RY,x,RY/2,.003), M("curb",.92,.12,.06,strength=2.5))
    for x in [-.11, .11]:
        setmat(pl(f"yel{x}",.14,RY,x,RY/2,.006),  M("yellow",1.0,.82,0,strength=2.2))
    dl, dg = 3.0, 9.0
    for lx in [-LX, LX]:
        y, n = dl/2, 0
        while y < RY:
            setmat(pl(f"d{lx}_{n}",.14,dl,lx,y,.006), M("white",1,1,1,strength=1.6))
            y += dl+dg; n += 1
    for sx in [-(CX+2.0), (CX+2.0)]:
        setmat(pl(f"sw{sx}",3.8,RY,sx,RY/2,.001), M("sw",.72,.70,.67,strength=.80))
    proto = get_proto("car", make_car_proto)
    ego = proto.copy()
    if proto.data: ego.data = proto.data.copy()
    bpy.context.collection.objects.link(ego)
    ego.name = "EgoCar"; ego.hide_viewport = False; ego.hide_render = False
    ego.location = Vector((0, 3.0, 0))
    setmat(ego, M("egomat",.04,.04,.04,strength=.5))

def to3d(bbox, iw, ih):
    x1,y1,x2,y2 = bbox; cx = (x1+x2)/2.0; bh = max(y2-y1,1)
    focal = ih*0.85; depth = max(3.5, min(30.0, focal*1.4/bh))
    x3d = (cx/iw-0.5)*RW*1.8; x3d = max(-CX+0.4, min(CX-0.4, x3d))
    return (x3d, depth, 0.0)

def spawn_car(name, loc):
    o = inst("car", make_car_proto, name, M("vehmat",.32,.32,.35,strength=.65))
    o.location = Vector((loc[0],loc[1],0.0)); return o

def spawn_ped(name, loc):
    o = inst("ped", make_ped_proto, name, M("pedmat",.14,.14,.14,strength=.55))
    o.location = Vector((loc[0],loc[1],0.0))
    o.rotation_euler = Euler((0,0,math.radians(180))); return o

def spawn_tl(name, loc, col):
    cmap = {"red":(1,.03,.03),"yellow":(1,.8,0),"green":(0,.95,.08),"unknown":(.5,.5,.5)}
    rgb = cmap.get(col, cmap["unknown"])
    x, y = loc[0], loc[1]; tl_x = CX-0.3 if x>=0 else -(CX-0.3)
    pole = cyl(name+"_p", tl_x,y,2.25,.06,4.5,8)
    setmat(pole, M(f"tlp{name}",.08,.08,.08,strength=.4))
    hbox = box(name+"_h", tl_x,y,4.85,.28,.16,.65)
    setmat(hbox, M(f"tlh{name}",.05,.05,.05,strength=.3))
    col_map = {"red":0,"yellow":1,"green":2,"unknown":2}; active = col_map.get(col,2)
    disc_z = [5.12,4.85,4.58]; disc_clr = [(1,.03,.03),(.9,.8,0),(0,.9,.08)]
    for i,(dz,clr) in enumerate(zip(disc_z,disc_clr)):
        disc = sph(f"{name}_d{i}", tl_x,y-0.09,dz,.10,6)
        setmat(disc, M(f"{name}_dl{i}",*clr,strength=16.0 if i==active else 0.3))
    return pole

def spawn_stop(name, loc, assets_dir):
    x, y = loc[0], loc[1]
    # White octagon backing
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.50, depth=0.03, location=(x,y+0.03,2.7))
    backing = bpy.context.active_object; backing.name = name+"_back"
    backing.rotation_euler = Euler((math.radians(90),0,math.radians(22.5)))
    _apply_rot(backing)
    setmat(backing, M(f"ss_wht_{name}",1.0,1.0,1.0,strength=2.0))
    # Red octagon face
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.44, depth=0.05, location=(x,y,2.7))
    face = bpy.context.active_object; face.name = name+"_face"
    face.rotation_euler = Euler((math.radians(90),0,math.radians(22.5)))
    _apply_rot(face)
    setmat(face, M(f"ss_red_{name}",0.88,0.04,0.04,strength=4.0))
    # STOP text — convert to mesh before applying rotation
    bpy.ops.object.text_add(location=(x,y-0.04,2.68))
    txt = bpy.context.active_object; txt.name = name+"_txt"
    txt.data.body = "STOP"; txt.data.size = 0.20
    txt.data.align_x = 'CENTER'; txt.data.align_y = 'CENTER'
    txt.rotation_euler = Euler((math.radians(90),0,0))
    bpy.ops.object.select_all(action='DESELECT')
    txt.select_set(True); bpy.context.view_layer.objects.active = txt
    bpy.ops.object.convert(target='MESH')
    bpy.ops.object.transform_apply(rotation=True, scale=True)
    setmat(txt, M(f"ss_txt_{name}",1.0,1.0,1.0,strength=5.0))
    # Post
    post = cyl(name+"_post", x,y,1.35,0.035,2.7,8)
    setmat(post, M(f"ss_post_{name}",0.3,0.3,0.3,strength=0.5))
    return face

def draw_lane(name, pts, iw, ih, col, style):
    rgba = {"white":(1,1,1,1),"yellow":(1,.85,0,1)}.get(col,(1,1,1,1))
    hor = ih*0.40; p3d = []
    for px,py in pts:
        py = max(hor+1, float(py)); bh = max(1, ih-py)
        d = max(3.5, min(30, ih*0.85*1.4/max(bh,1)))
        xw = (px/iw-0.5)*RW*1.8; xw = max(-CX+.1, min(CX-.1,xw))
        p3d.append((xw,d,.015))
    if len(p3d) < 2: return None
    cd = bpy.data.curves.new(name,'CURVE'); cd.dimensions = '3D'
    cd.bevel_depth = .07 if style=="solid" else .045
    sp = cd.splines.new('NURBS'); sp.points.add(len(p3d)-1)
    for i,(x,y,z) in enumerate(p3d): sp.points[i].co = (x,y,z,1)
    co = bpy.data.objects.new(name,cd); bpy.context.collection.objects.link(co)
    cd.materials.append(M(f"lm_{col}",*rgba[:3],strength=2.2))
    return co

def vis(obj, hide, f):
    obj.hide_viewport = hide; obj.hide_render = hide
    obj.keyframe_insert("hide_viewport", frame=f)
    obj.keyframe_insert("hide_render",   frame=f)

def update(idx, fd, iw, ih, adir, objs, lanes):
    f = idx+1; bpy.context.scene.frame_set(f)
    placed_locs = []; vehs = fd.get("vehicles",[]); seen = set()
    LANE_CENTERS = [-5.0,-3.0,-1.0,1.0,3.0,5.0]
    DEPTH_MIN=6.0; DEPTH_MAX=28.0; MIN_SEP_Y=9.0; MAX_CARS=8
    vehs_sorted = sorted(vehs, key=lambda v:(v["bbox"][2]-v["bbox"][0])*(v["bbox"][3]-v["bbox"][1]), reverse=True)
    occupied = set(); placed = 0
    for v in vehs_sorted:
        if placed >= MAX_CARS: break
        raw_x,raw_y,_ = to3d(v["bbox"],iw,ih)
        if raw_y < DEPTH_MIN or raw_y > DEPTH_MAX: continue
        best_lane = min(range(len(LANE_CENTERS)), key=lambda i:abs(raw_x-LANE_CENTERS[i]))
        depth_bucket = round(raw_y/MIN_SEP_Y); placed_this = False
        for lane_try in [best_lane,best_lane+1,best_lane-1,best_lane+2,best_lane-2]:
            if lane_try < 0 or lane_try >= len(LANE_CENTERS): continue
            slot = (lane_try, depth_bucket)
            if slot not in occupied:
                occupied.add(slot); fx = LANE_CENTERS[lane_try]
                fy = max(DEPTH_MIN, min(DEPTH_MAX, depth_bucket*MIN_SEP_Y))
                k = f"v{placed}"; seen.add(k); placed_locs.append((fx,fy))
                if k not in objs: objs[k] = spawn_car(k,(fx,fy,0))
                objs[k].location = Vector((fx,fy,0))
                objs[k].keyframe_insert("location",frame=f)
                vis(objs[k],False,f); placed+=1; placed_this=True; break
        if not placed_this:
            for db_try in [depth_bucket+1,depth_bucket-1,depth_bucket+2,depth_bucket-2]:
                slot = (best_lane, db_try)
                if slot not in occupied:
                    occupied.add(slot); fx = LANE_CENTERS[best_lane]
                    fy = max(DEPTH_MIN, min(DEPTH_MAX, db_try*MIN_SEP_Y))
                    k = f"v{placed}"; seen.add(k); placed_locs.append((fx,fy))
                    if k not in objs: objs[k] = spawn_car(k,(fx,fy,0))
                    objs[k].location = Vector((fx,fy,0))
                    objs[k].keyframe_insert("location",frame=f)
                    vis(objs[k],False,f); placed+=1; break
    for k,o in list(objs.items()):
        if k.startswith("v") and not k.startswith("vi") and k not in seen: vis(o,True,f)

    peds = fd.get("pedestrians",[]); seenp = set()
    for i,p in enumerate(peds):
        k = f"p{i}"; seenp.add(k)
        px,py,_ = to3d(p["bbox"],iw,ih)
        px = max(-(CX-0.3), min(CX-0.3,px)); py = max(3.0, min(28.0,py))
        for cx2,cy2 in placed_locs:
            if abs(px-cx2)<2.5 and abs(py-cy2)<4.0:
                px = cx2+3.0 if px>=cx2 else cx2-3.0
                px = max(-(CX-0.3), min(CX-0.3,px)); break
        if k not in objs: objs[k] = spawn_ped(k,(px,py,0))
        objs[k].location = Vector((px,py,0))
        objs[k].keyframe_insert("location",frame=f)
        vis(objs[k],False,f)
    for k,o in list(objs.items()):
        if k.startswith("p") and not k.startswith("po") and k not in seenp: vis(o,True,f)

    for i,tl in enumerate(fd.get("traffic_lights",[])):
        k = f"tl{i}"
        if k not in objs:
            loc = to3d(tl["bbox"],iw,ih)
            objs[k] = spawn_tl(k,loc,tl.get("light_color","unknown"))

    stops = fd.get("stop_signs",[]); seens = set()
    for i,ss in enumerate(stops):
        k = f"ss{i}"; seens.add(k)
        if k not in objs:
            loc = to3d(ss["bbox"],iw,ih); bbox = ss["bbox"]
            cx_norm = ((bbox[0]+bbox[2])/2.0)/iw
            edge_x = (CX-0.4) if cx_norm>0.5 else -(CX-0.4)
            objs[k] = spawn_stop(k,(edge_x,loc[1],0),adir)
            objs[k+"_last_seen"] = f  # track last frame seen
        else:
            objs[k+"_last_seen"] = f  # update last seen
        vis(objs[k],False,f)
    # Hide stop signs not seen for more than 90 frames
    for k,o in list(objs.items()):
        if k.startswith("ss") and not k.endswith("_last_seen") and k not in seens:
            last = objs.get(k+"_last_seen", 0)
            if f - last > 90:
                vis(o,True,f)
            else:
                vis(o,False,f)  # keep visible for 90 frames after last detection

    if idx%3 == 0:
        for lo in lanes:
            try: bpy.data.objects.remove(lo,do_unlink=True)
            except: pass
        lanes.clear()
        for j,ln in enumerate(fd.get("lanes",[])):
            pts = ln.get("points",[])
            if len(pts) >= 2:
                lo = draw_lane(f"ln{idx}_{j}",pts,iw,ih,ln.get("color","white"),ln.get("style","solid"))
                if lo: lanes.append(lo)

def composite(vid, fdir, out, fps):
    try: import cv2, numpy as np
    except: print("[COMP] OpenCV not available"); return
    pngs = sorted(glob.glob(os.path.join(fdir,"frame_*.png")))
    if not pngs: print("[COMP] No frames found"); return
    cap = cv2.VideoCapture(str(vid))
    W = int(cap.get(3)); H = int(cap.get(4)); vfps = cap.get(5) or fps
    tmp = out.replace(".mp4","_tmp.mp4")
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), vfps, (W,H))
    for i,pf in enumerate(pngs):
        ret,bg = cap.read()
        if not ret: bg = np.zeros((H,W,3),np.uint8)
        rgba = cv2.imread(pf, cv2.IMREAD_UNCHANGED)
        if rgba is None: wr.write(bg); continue
        if rgba.shape[1]!=W or rgba.shape[0]!=H:
            rgba = cv2.resize(rgba,(W,H),interpolation=cv2.INTER_LINEAR)
        if rgba.shape[2]==4:
            fg = rgba[:,:,:3].astype(np.float32)
            a  = rgba[:,:,3:4].astype(np.float32)/255
            out_f = np.clip(fg*a+bg.astype(np.float32)*(1-a),0,255).astype(np.uint8)
        else: out_f = rgba[:,:,:3]
        wr.write(out_f)
        if i%200==0: print(f"[COMP] {i+1}/{len(pngs)}")
    cap.release(); wr.release()
    r = subprocess.run(["ffmpeg","-y","-i",tmp,"-c:v","libx264","-pix_fmt","yuv420p","-crf","18",out],capture_output=True)
    if r.returncode==0: os.remove(tmp)
    else: os.rename(tmp,out)
    print(f"[COMP] → {out}")

def main():
    args = parse_args()
    with open(args.json) as f: data = json.load(f)
    frames = data["frames"]; iw = data.get("width",1920); ih = data.get("height",1080)
    fps = data.get("fps",args.fps); N = len(frames)
    print(f"[B] {N} frames {iw}x{ih} @ {fps:.1f}fps")
    global _ASSETS_DIR; _ASSETS_DIR = args.assets
    clear_scene()
    setup_render(args.width,args.height,fps,args.samples,args.output)
    setup_world(); setup_lighting(); setup_camera()
    get_proto("car",make_car_proto); get_proto("ped",make_ped_proto)
    build_road()
    sc = bpy.context.scene; sc.frame_start=1; sc.frame_end=N
    objs={}; lanes=[]
    for i,fd in enumerate(frames):
        update(i,fd,iw,ih,args.assets,objs,lanes)
        if i%50==0: print(f"[B] {i+1}/{N}")
    print("[B] Rendering...")
    bpy.ops.render.render(animation=True)
    sc = bpy.context.scene
    composite(args.video,sc.get("_frames",""),sc.get("_out",args.output),sc.get("_fps",fps))

if __name__=="__main__":
    main()