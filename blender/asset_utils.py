"""Utility helpers for loading and placing Blender assets.

Used by render_scene.py to keep scene assembly readable.
"""

# NOTE: This file is meant to run inside Blender's Python (bpy) environment.

import bpy


def import_gltf(filepath: str):
    """Import a GLTF/GLB file and return imported objects."""
    existing = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=filepath)
    imported = [obj for obj in bpy.data.objects if obj not in existing]
    return imported


def link_collection_from_blend(blend_path, collection_name):
    """Link a collection from a .blend file into the current scene."""
    with bpy.data.libraries.load(blend_path, link=False) as (data_from, data_to):
        if collection_name in data_from.collections:
            data_to.collections = [collection_name]
    for col in data_to.collections:
        bpy.context.scene.collection.children.link(col)


def duplicate_object(obj_name):
    """Duplicate an existing object by name and return the new object."""
    obj = bpy.data.objects.get(obj_name)
    if obj is None:
        raise ValueError(f"Object not found: {obj_name}")
    new_obj = obj.copy()
    new_obj.data = obj.data.copy()
    bpy.context.collection.objects.link(new_obj)
    return new_obj


def clear_collection(collection_name):
    """Remove all objects in a collection to avoid stale objects per frame."""
    col = bpy.data.collections.get(collection_name)
    if col is None:
        return
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
