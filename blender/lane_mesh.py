"""Build lane ribbon meshes from polyline points.

Used by render_scene.py to create solid/dashed lane visuals.
"""

# NOTE: This file is meant to run inside Blender's Python (bpy) environment.

import bpy


def create_lane_ribbon(name, points, width=0.15):
    """Create a ribbon mesh along a list of (x, y, z) points."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    # Simple placeholder: create a polyline without width.
    # TODO: expand to a ribbon by generating left/right offsets.
    verts = [(p[0], p[1], p[2]) for p in points]
    edges = [(i, i + 1) for i in range(len(verts) - 1)]
    mesh.from_pydata(verts, edges, [])
    mesh.update()
    return obj
