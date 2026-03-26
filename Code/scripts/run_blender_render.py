import bpy
import json
import math
import sys
import subprocess
import shutil
from pathlib import Path
from mathutils import Vector


def get_argv():
    argv = sys.argv
    if "--" in argv:
        return argv[argv.index("--") + 1:]
    return []


def arg_value(args, name, default=None):
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return default


ARGS = get_argv()
SCENE_DIR = Path(arg_value(ARGS, "--scene_dir", "outputs/scene1_scene/scene_frames"))
OUT_PATH = Path(arg_value(ARGS, "--out", "outputs/scene1_render.mp4"))
FPS = int(arg_value(ARGS, "--fps", "20"))
PREVIEW_FRAMES = int(arg_value(ARGS, "--preview_frames", "-1"))
START_FRAME = int(arg_value(ARGS, "--start_frame", "-1"))
FRAME_STEP = int(arg_value(ARGS, "--frame_step", "1"))

SUV_BLEND = Path(arg_value(ARGS, "--suv_blend", "data/Assets/Vehicles/SUV.blend"))
TRUCK_BLEND = Path(arg_value(ARGS, "--truck_blend", "data/Assets/Vehicles/Truck.blend"))
PEDESTRIAN_BLEND = Path(arg_value(ARGS, "--ped_blend", "data/Assets/Pedestrain.blend"))
TRAFFICLIGHT_BLEND = Path(arg_value(ARGS, "--tl_blend", "data/Assets/TrafficSignal.blend"))
STOPSIGN_PNG = Path(arg_value(ARGS, "--stop_png", "data/Assets/StopSignImage.png"))

if not SCENE_DIR.exists():
    raise SystemExit(f"Scene dir not found: {SCENE_DIR}")

if FRAME_STEP < 1:
    FRAME_STEP = 1


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for block in list(bpy.data.meshes):
        if block.users == 0:
            bpy.data.meshes.remove(block)
    for block in list(bpy.data.curves):
        if block.users == 0:
            bpy.data.curves.remove(block)
    for block in list(bpy.data.materials):
        if block.users == 0:
            bpy.data.materials.remove(block)
    for block in list(bpy.data.images):
        if block.users == 0:
            bpy.data.images.remove(block)


def set_render(output_path: Path, fps=20):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.fps = fps

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = output_path.parent / (output_path.stem + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = str(frames_dir / "frame_")

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100

    eevee = scene.eevee
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = 96
    if hasattr(eevee, "use_bloom"):
        eevee.use_bloom = True
    if hasattr(eevee, "bloom_intensity"):
        eevee.bloom_intensity = 0.12
    if hasattr(eevee, "use_gtao"):
        eevee.use_gtao = True
    if hasattr(eevee, "gtao_factor"):
        eevee.gtao_factor = 1.0

    return frames_dir


def make_video_and_cleanup(frames_dir: Path, out_path: Path, fps: int):
    input_pattern = str(frames_dir / "frame_%04d.png")
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate", str(fps),
        "-i", input_pattern,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        str(out_path),
    ]

    print("Running ffmpeg:")
    print(" ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("ffmpeg failed.")
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError("Video creation failed, PNG frames were kept.")

    print(f"Video created successfully: {out_path}")

    try:
        shutil.rmtree(frames_dir)
        print(f"Deleted PNG frames folder: {frames_dir}")
    except Exception as e:
        print(f"Video was created, but failed to delete frames folder: {e}")


def look_at(obj, target):
    direction = Vector(target) - obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def make_material(name, base_color=(1, 1, 1, 1), roughness=0.5, emission=(0, 0, 0, 1), emission_strength=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_volume_material(name="FogVolume", density=0.0025):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    output = nt.nodes.new("ShaderNodeOutputMaterial")
    volume = nt.nodes.new("ShaderNodeVolumePrincipled")
    volume.inputs["Density"].default_value = density
    volume.inputs["Color"].default_value = (0.85, 0.85, 0.85, 1.0)
    nt.links.new(volume.outputs["Volume"], output.inputs["Volume"])
    return mat


def make_image_material(name: str, image_path: Path):
    if name in bpy.data.materials:
        return bpy.data.materials[name]

    if not image_path.exists():
        print(f"Stop sign PNG not found: {image_path}")
        return make_material(name + "_fallback", base_color=(0.9, 0.1, 0.1, 1), roughness=0.3)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.blend_method = "BLEND"
    if hasattr(mat, "shadow_method"):
        mat.shadow_method = "NONE"
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False

    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")

    tex.image = bpy.data.images.load(str(image_path), check_existing=True)

    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Alpha" in tex.outputs and "Alpha" in bsdf.inputs:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return mat


def override_object_material(obj, mat):
    if obj is None:
        return
    if obj.type == "MESH" and obj.data is not None:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            for i in range(len(obj.data.materials)):
                obj.data.materials[i] = mat


def append_best_mesh_from_blend(blend_path: Path):
    if not blend_path.exists():
        print(f"Asset not found: {blend_path}")
        return None

    try:
        with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
            object_names = list(data_from.objects)

        if not object_names:
            print(f"No objects found in blend: {blend_path}")
            return None

        directory = str(blend_path) + "/Object/"
        before = set(bpy.data.objects.keys())

        for obj_name in object_names:
            try:
                bpy.ops.wm.append(directory=directory, filename=obj_name)
            except Exception as e:
                print(f"Append failed for {obj_name}: {e}")

        after = set(bpy.data.objects.keys())
        new_names = list(after - before)

        mesh_candidates = []
        for name in new_names:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == "MESH":
                mesh_candidates.append(obj)

        if mesh_candidates:
            def score(o):
                d = o.dimensions
                return d.x * d.y * d.z
            best = max(mesh_candidates, key=score)
            print(f"Using imported mesh: {best.name}, dims={best.dimensions}")
            return best
    except Exception as e:
        print(f"Failed loading {blend_path}: {e}")

    return None


def duplicate_asset(obj, new_name):
    dup = obj.copy()
    if obj.data:
        dup.data = obj.data.copy()
    dup.name = new_name
    bpy.context.scene.collection.objects.link(dup)
    return dup


def create_placeholder_vehicle(name, ego=False):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    body = bpy.context.active_object
    body.name = name
    body.scale = (1.0, 2.1, 0.45) if ego else (0.95, 2.0, 0.5)
    body.location.z = 0.45
    body.data.materials.append(make_material(
        "EgoCarMat" if ego else "VehicleMat",
        base_color=(0.02, 0.02, 0.02, 1.0) if ego else (0.10, 0.45, 0.95, 1.0),
        roughness=0.35
    ))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0.25, 1.0))
    roof = bpy.context.active_object
    roof.scale = (0.72, 0.95, 0.28)
    roof.data.materials.append(make_material(
        "GlassMat",
        base_color=(0.08, 0.08, 0.08, 1.0),
        roughness=0.05
    ))
    roof.parent = body
    return body


def create_placeholder_truck(name):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    body = bpy.context.active_object
    body.name = name
    body.scale = (1.15, 3.0, 0.7)
    body.location.z = 0.7
    body.data.materials.append(make_material(
        "TruckMat",
        base_color=(0.85, 0.45, 0.08, 1.0),
        roughness=0.4
    ))
    return body


def create_placeholder_pedestrian(name):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.16, depth=1.05, location=(0, 0, 0.82))
    body = bpy.context.active_object
    body.name = name
    body.data.materials.append(make_material(
        "PedMat",
        base_color=(0.35, 0.35, 0.35, 1.0),
        roughness=0.9
    ))

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(0, 0, 1.43))
    head = bpy.context.active_object
    head.parent = body
    head.data.materials.append(make_material(
        "PedMat",
        base_color=(0.35, 0.35, 0.35, 1.0),
        roughness=0.9
    ))
    return body


def create_stop_sign_billboard(name, image_path: Path):
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(make_image_material("StopSignPNGMat", image_path))
    return obj


def set_placeholder_traffic_light_state(obj, state: str):
    red_mat_on = make_material("TL_Red_On", base_color=(0.9, 0.1, 0.1, 1), roughness=0.2,
                               emission=(1.0, 0.1, 0.1, 1), emission_strength=8.0)
    yellow_mat_on = make_material("TL_Yellow_On", base_color=(1.0, 0.85, 0.1, 1), roughness=0.2,
                                  emission=(1.0, 0.85, 0.1, 1), emission_strength=8.0)
    green_mat_on = make_material("TL_Green_On", base_color=(0.1, 0.9, 0.1, 1), roughness=0.2,
                                 emission=(0.1, 1.0, 0.1, 1), emission_strength=8.0)
    lamp_off = make_material("TL_Off", base_color=(0.15, 0.15, 0.15, 1), roughness=0.35)

    children = list(obj.children_recursive) if hasattr(obj, "children_recursive") else []
    for child in children:
        nm = child.name.lower()
        if child.type != "MESH":
            continue

        if "red" in nm:
            override_object_material(child, red_mat_on if state == "red" else lamp_off)
        elif "yellow" in nm:
            override_object_material(child, yellow_mat_on if state == "yellow" else lamp_off)
        elif "green" in nm:
            override_object_material(child, green_mat_on if state == "green" else lamp_off)


def create_placeholder_traffic_light(name):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=3.0, location=(0, 0, 1.5))
    pole = bpy.context.active_object
    pole.name = name
    pole.data.materials.append(make_material("PoleMat", base_color=(0.45, 0.45, 0.45, 1), roughness=0.8))

    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0.0, 0.0, 2.75))
    box = bpy.context.active_object
    box.name = f"{name}_box"
    box.scale = (0.26, 0.16, 0.60)
    box.data.materials.append(make_material("TLBoxMat", base_color=(0.1, 0.1, 0.1, 1), roughness=0.5))
    box.parent = pole

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.06, location=(0.16, 0.0, 3.00))
    red_lamp = bpy.context.active_object
    red_lamp.name = f"{name}_red"
    red_lamp.parent = pole

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.06, location=(0.16, 0.0, 2.75))
    yellow_lamp = bpy.context.active_object
    yellow_lamp.name = f"{name}_yellow"
    yellow_lamp.parent = pole

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.06, location=(0.16, 0.0, 2.50))
    green_lamp = bpy.context.active_object
    green_lamp.name = f"{name}_green"
    green_lamp.parent = pole

    set_placeholder_traffic_light_state(pole, "red")
    return pole


ASSET_CACHE = {}


def asset_kind_for_obj(obj):
    rk = obj.get("render_kind")
    cls = obj.get("cls_name", "")

    if rk == "vehicle":
        if cls == "truck":
            return "truck"
        return "vehicle"

    return rk or "vehicle"


def load_asset(kind):
    if kind in ASSET_CACHE:
        return ASSET_CACHE[kind]

    obj = None
    blend_path = None

    if kind == "ego":
        blend_path = SUV_BLEND
    elif kind == "vehicle":
        blend_path = SUV_BLEND
    elif kind == "truck":
        blend_path = TRUCK_BLEND
    elif kind == "person":
        blend_path = PEDESTRIAN_BLEND
    elif kind == "traffic light":
        blend_path = TRAFFICLIGHT_BLEND

    if kind == "stop sign":
        print(f"Using stop sign PNG billboard from: {STOPSIGN_PNG}")
        obj = create_stop_sign_billboard("sign_template", STOPSIGN_PNG)

    elif blend_path is not None:
        print(f"Trying asset for {kind} from: {blend_path}")
        if blend_path.exists():
            obj = append_best_mesh_from_blend(blend_path)
            if obj is not None:
                if kind == "ego":
                    override_object_material(obj, make_material(
                        "ImportedEgoMat",
                        base_color=(0.02, 0.02, 0.02, 1.0),
                        roughness=0.35
                    ))
                elif kind == "vehicle":
                    override_object_material(obj, make_material(
                        "ImportedVehicleMat",
                        base_color=(0.05, 0.45, 0.95, 1.0),
                        roughness=0.35
                    ))
                elif kind == "truck":
                    override_object_material(obj, make_material(
                        "ImportedTruckMat",
                        base_color=(0.90, 0.45, 0.05, 1.0),
                        roughness=0.40
                    ))
                elif kind == "person":
                    override_object_material(obj, make_material(
                        "ImportedPedMat",
                        base_color=(0.35, 0.35, 0.35, 1.0),
                        roughness=0.85
                    ))
                print(f"Using imported asset for {kind}: {obj.name}")
        else:
            print(f"Asset path does not exist for {kind}: {blend_path}")

    if obj is None:
        print(f"Falling back to placeholder for {kind}")
        if kind == "ego":
            obj = create_placeholder_vehicle("ego_template", ego=True)
        elif kind == "vehicle":
            obj = create_placeholder_vehicle("vehicle_template", ego=False)
        elif kind == "truck":
            obj = create_placeholder_truck("truck_template")
        elif kind == "person":
            obj = create_placeholder_pedestrian("ped_template")
        elif kind == "traffic light":
            obj = create_placeholder_traffic_light("tl_template")
        elif kind == "stop sign":
            obj = create_stop_sign_billboard("sign_template", STOPSIGN_PNG)
        else:
            obj = create_placeholder_vehicle("generic_template", ego=False)

    obj.hide_render = True
    obj.hide_viewport = True
    ASSET_CACHE[kind] = obj
    return obj


def get_instance(kind, name):
    template = load_asset(kind)
    return duplicate_asset(template, name)


def setup_world_and_camera():
    scene = bpy.context.scene
    world = bpy.data.worlds["World"]
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.79, 0.79, 0.79, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    cam_data = bpy.data.cameras.new("RenderCam")
    cam = bpy.data.objects.new("RenderCam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    scene.camera = cam

    cam.location = (-9.5, -9.5, 8.2)
    look_at(cam, (0.0, 18.0, 0.0))
    cam.data.lens = 28

    light_data = bpy.data.lights.new(name="Sun", type="SUN")
    light_data.energy = 3.5
    if hasattr(light_data, "use_shadow"):
        light_data.use_shadow = False
    light = bpy.data.objects.new(name="Sun", object_data=light_data)
    bpy.context.scene.collection.objects.link(light)
    light.rotation_euler = (math.radians(45), math.radians(0), math.radians(35))

    bpy.ops.mesh.primitive_cube_add(size=150, location=(0, 25, 15))
    fog = bpy.context.active_object
    fog.name = "FogVolume"
    fog.display_type = "WIRE"
    fog.data.materials.append(make_volume_material(density=0.0025))



def setup_ground():
    road_mat = make_material("RoadMat", base_color=(0.93, 0.93, 0.93, 1), roughness=0.95)
    side_mat = make_material("GroundMat", base_color=(0.86, 0.86, 0.86, 1), roughness=1.0)
    edge_mat = make_material(
        "EdgeGlowMat",
        base_color=(1.0, 0.22, 0.12, 1),
        roughness=0.20,
        emission=(1.0, 0.12, 0.05, 1),
        emission_strength=14.0
    )
    lane_white_mat = make_material(
        "LaneWhite",
        base_color=(1.0, 1.0, 1.0, 1),
        roughness=0.20,
        emission=(1.0, 1.0, 1.0, 1),
        emission_strength=1.2
    )
    lane_yellow_mat = make_material(
        "LaneYellow",
        base_color=(1.0, 0.92, 0.05, 1),
        roughness=0.25,
        emission=(1.0, 0.85, 0.05, 1),
        emission_strength=2.5
    )

    bpy.ops.mesh.primitive_plane_add(size=300, location=(0, 25, -0.02))
    ground = bpy.context.active_object
    ground.data.materials.append(side_mat)

    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 26, 0))
    road = bpy.context.active_object
    road.scale = (5.2, 40.0, 1.0)
    road.data.materials.append(road_mat)

    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 16.5, 0.001))
    cross = bpy.context.active_object
    cross.scale = (11.5, 4.5, 1.0)
    cross.rotation_euler[2] = math.radians(90)
    cross.data.materials.append(road_mat)

    for x in (-5.2, 5.2):
        bpy.ops.mesh.primitive_plane_add(size=2, location=(x, 26, 0.01))
        edge = bpy.context.active_object
        edge.scale = (0.14, 40.0, 1.0)
        edge.data.materials.append(edge_mat)

    for y in (11.8, 21.2):
        bpy.ops.mesh.primitive_plane_add(size=2, location=(0, y, 0.01))
        edge = bpy.context.active_object
        edge.scale = (11.5, 0.14, 1.0)
        edge.data.materials.append(edge_mat)

    for x in (-0.18, 0.18):
        bpy.ops.mesh.primitive_plane_add(size=2, location=(x, 24, 0.02))
        lane = bpy.context.active_object
        lane.scale = (0.08, 32.0, 1.0)
        lane.data.materials.append(lane_yellow_mat)

    for y in range(7, 39, 5):
        for x in (-2.1, 2.1):
            bpy.ops.mesh.primitive_plane_add(size=2, location=(x, y, 0.02))
            dash = bpy.context.active_object
            dash.scale = (0.05, 1.25, 1.0)
            dash.data.materials.append(lane_white_mat)


def object_key(obj):
    tid = obj.get("track_id")
    tid = 10**9 if tid is None else tid
    return (tid, obj["position_world"][1], obj["position_world"][0])


def set_obj_visibility(obj, visible, frame_idx):
    obj.hide_render = not visible
    obj.hide_viewport = not visible
    obj.keyframe_insert(data_path="hide_render", frame=frame_idx)
    obj.keyframe_insert(data_path="hide_viewport", frame=frame_idx)


frame_files = sorted(SCENE_DIR.glob("frame_*.json"))
if not frame_files:
    raise SystemExit(f"No frame JSON files found in {SCENE_DIR}")

frames = []
for fp in frame_files:
    with open(fp, "r") as f:
        frames.append(json.load(f))

if START_FRAME < 0:
    first_nonempty = 0
    for i, fr in enumerate(frames):
        if len(fr["objects"]) > 0 or len(fr["lanes"]) > 0:
            first_nonempty = i
            break
    START_FRAME = first_nonempty

frames = frames[START_FRAME::FRAME_STEP]

if PREVIEW_FRAMES > 0:
    frames = frames[:PREVIEW_FRAMES]

print(f"Using start frame index: {START_FRAME}")
print(f"Using frame step: {FRAME_STEP}")
print(f"Loaded {len(frames)} scene frames after trimming/skipping")
for i, fr in enumerate(frames[:5]):
    print(f"Trimmed frame {i}: {len(fr['objects'])} objects, {len(fr['lanes'])} lanes")

clear_scene()
FRAMES_DIR = set_render(OUT_PATH, fps=FPS)
setup_world_and_camera()
setup_ground()

ego = get_instance("ego", "EgoVehicle")
ego.location = (0.0, 4.5, 0.1)
ego.scale = (3.6, 3.6, 3.6)
ego.rotation_euler[2] = 0.0
ego.hide_render = False
ego.hide_viewport = False

max_counts = {"vehicle": 0, "truck": 0, "person": 0, "traffic light": 0, "stop sign": 0}
for fr in frames:
    bucketed = {"vehicle": [], "truck": [], "person": [], "traffic light": [], "stop sign": []}
    for obj in fr["objects"]:
        bucketed[asset_kind_for_obj(obj)].append(obj)
    for k in max_counts:
        max_counts[k] = max(max_counts[k], len(bucketed[k]))

max_counts["stop sign"] = min(max_counts["stop sign"], 1)
max_counts["traffic light"] = min(max_counts["traffic light"], 2)

print("Max counts:", max_counts)

pools = {}
for kind, count in max_counts.items():
    pools[kind] = []
    for i in range(count):
        obj = get_instance(kind, f"{kind}_{i}")
        obj.hide_render = True
        obj.hide_viewport = True
        pools[kind].append(obj)

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = len(frames)

for frame_num, fr in enumerate(frames, start=1):
    scene.frame_set(frame_num)

    bucketed = {"vehicle": [], "truck": [], "person": [], "traffic light": [], "stop sign": []}
    for obj in fr["objects"]:
        bucketed[asset_kind_for_obj(obj)].append(obj)

    for k in bucketed:
        bucketed[k].sort(key=object_key)

    for kind, obj_list in pools.items():
        current = bucketed[kind]

        for i, obj in enumerate(obj_list):
            if i < len(current):
                data = current[i]
                x, y, z = data["position_world"]

                y = 5.5 + 0.45 * y
                x = 1.9 * x

                if kind == "vehicle":
                    dist = max(5.0, y)
                    scale = max(2.0, min(4.5, 24.0 / dist))
                    obj.scale = (scale, scale, scale)
                    obj.rotation_euler = (0.0, 0.0, 0.0)
                    z = 0.20

                elif kind == "truck":
                    dist = max(5.0, y)
                    scale = max(2.3, min(5.2, 28.0 / dist))
                    obj.scale = (scale, scale, scale)
                    obj.rotation_euler = (0.0, 0.0, 0.0)
                    z = 0.20

                elif kind == "person":
                    dist = max(5.0, y)
                    scale = max(1.2, min(2.0, 14.0 / dist))
                    obj.scale = (scale, scale, scale)
                    obj.rotation_euler = (0.0, 0.0, math.radians(180))
                    z = 0.05

                elif kind == "traffic light":
                    obj.scale = (1.5, 1.5, 1.5)
                    x = 3.8 if x >= 0 else -3.8
                    z = 0.0
                    state = data.get("state", "unknown")
                    set_placeholder_traffic_light_state(obj, state)
                elif kind == "stop sign":
                    obj.scale = (1.2, 1.2, 1.2)
                    x = 3.9 if x >= 0 else -3.9
                    z = 2.0
                    obj.rotation_euler = (math.radians(90), 0.0, 0.0)

                obj.location = (x, y, z)
                set_obj_visibility(obj, True, frame_num)
                obj.keyframe_insert(data_path="location", frame=frame_num)
                obj.keyframe_insert(data_path="rotation_euler", frame=frame_num)
                obj.keyframe_insert(data_path="scale", frame=frame_num)
            else:
                set_obj_visibility(obj, False, frame_num)

print(f"Rendering PNG frames to {FRAMES_DIR}")
bpy.ops.render.render(animation=True)
print("Finished rendering PNG frames.")

make_video_and_cleanup(FRAMES_DIR, OUT_PATH, FPS)
print("Done.")