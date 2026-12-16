"""Standalone real-time 3D FBT mannequin & custom .glb/.fbx character viewer for Blender 3.6 - 5.x.

Run directly inside Blender's Scripting workspace or from CLI:
    blender --python tools/blender_fbt_viewer.py
    blender --background --python tools/blender_fbt_viewer.py -- --test-import

Uses only Blender built-in Python modules (bpy, bmesh, mathutils, socket, json, struct, pathlib).
Listens on local UDP (default 127.0.0.1:9870) in Blender right-handed Z-up meters:
    +X = anatomical Right, +Y = Forward, +Z = Up (floor plane Z = 0).
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

MANNEQUIN_COLLECTION = "VRCT_Mannequin"
TARGETS_COLLECTION = "VRCT_Targets"
CHARACTER_COLLECTION = "VRCT_Character"
CHARACTER_ROOT_NAME = "VRCT_CharacterRoot"
DEFAULT_UDP_HOST = "127.0.0.1"
DEFAULT_UDP_PORT = 9870

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_ALIGNMENT_PATH = Path(__file__).resolve().parent.parent / "tpose_alignment.json"
DEFAULT_REPLAY_NPZ_PATH = Path(__file__).resolve().parent.parent / "stage2_out" / "live_raw_30s.npz"

TRACKER_EMPTY_NAMES: dict[str, str] = {
    "waist": "Waist",
    "chest": "Chest",
    "head": "Head",
    "left_foot": "LeftFoot",
    "right_foot": "RightFoot",
    "left_knee": "LeftKnee",
    "right_knee": "RightKnee",
    "left_elbow": "LeftElbow",
    "right_elbow": "RightElbow",
    "left_wrist": "LeftWrist",
    "right_wrist": "RightWrist",
}

LIMB_SEGMENTS: tuple[tuple[str, str, str, float, str], ...] = (
    ("VRCT_Spine", "hip", "neck", 0.045, "torso"),
    ("VRCT_Neck", "neck", "head", 0.040, "torso"),
    ("VRCT_UpperArm_L", "left_shoulder", "left_elbow", 0.042, "left"),
    ("VRCT_LowerArm_L", "left_elbow", "left_wrist", 0.034, "left"),
    ("VRCT_UpperArm_R", "right_shoulder", "right_elbow", 0.042, "right"),
    ("VRCT_LowerArm_R", "right_elbow", "right_wrist", 0.034, "right"),
    ("VRCT_Thigh_L", "left_hip", "left_knee", 0.062, "left"),
    ("VRCT_Shin_L", "left_knee", "left_ankle", 0.046, "left"),
    ("VRCT_Thigh_R", "right_hip", "right_knee", 0.062, "right"),
    ("VRCT_Shin_R", "right_knee", "right_ankle", 0.046, "right"),
)

JOINT_SPHERES: tuple[tuple[str, float, str], ...] = (
    ("left_shoulder", 0.046, "left"),
    ("right_shoulder", 0.046, "right"),
    ("left_elbow", 0.038, "left"),
    ("right_elbow", 0.038, "right"),
    ("left_wrist", 0.032, "left"),
    ("right_wrist", 0.032, "right"),
    ("left_hip", 0.056, "left"),
    ("right_hip", 0.056, "right"),
    ("left_knee", 0.048, "left"),
    ("right_knee", 0.048, "right"),
    ("left_ankle", 0.038, "left"),
    ("right_ankle", 0.038, "right"),
    ("neck", 0.042, "joint"),
)

# Default standing T/A-pose in Blender Z-up meters (floor Z = 0, facing +Y)
REST_JOINTS: dict[str, tuple[float, float, float]] = {
    "nose": (0.0, 0.10, 1.56),
    "head": (0.0, 0.0, 1.58),
    "neck": (0.0, 0.0, 1.42),
    "hip": (0.0, 0.0, 0.92),
    "left_shoulder": (-0.18, 0.0, 1.40),
    "right_shoulder": (0.18, 0.0, 1.40),
    "left_elbow": (-0.42, 0.02, 1.24),
    "right_elbow": (0.42, 0.02, 1.24),
    "left_wrist": (-0.64, 0.05, 1.08),
    "right_wrist": (0.64, 0.05, 1.08),
    "left_hip": (-0.10, 0.0, 0.90),
    "right_hip": (0.10, 0.0, 0.90),
    "left_knee": (-0.10, 0.02, 0.48),
    "right_knee": (0.10, 0.02, 0.48),
    "left_ankle": (-0.10, 0.0, 0.02),
    "right_ankle": (0.10, 0.0, 0.02),
}

REST_TRACKERS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
    "waist": ((0.0, 0.0, 0.90), (1.0, 0.0, 0.0, 0.0)),
    "chest": ((0.0, 0.0, 1.28), (1.0, 0.0, 0.0, 0.0)),
    "head": ((0.0, 0.0, 1.58), (1.0, 0.0, 0.0, 0.0)),
    "left_foot": ((-0.10, 0.0, 0.02), (1.0, 0.0, 0.0, 0.0)),
    "right_foot": ((0.10, 0.0, 0.02), (1.0, 0.0, 0.0, 0.0)),
    "left_knee": ((-0.10, 0.02, 0.48), (1.0, 0.0, 0.0, 0.0)),
    "right_knee": ((0.10, 0.02, 0.48), (1.0, 0.0, 0.0, 0.0)),
    "left_elbow": ((-0.42, 0.02, 1.24), (1.0, 0.0, 0.0, 0.0)),
    "right_elbow": ((0.42, 0.02, 1.24), (1.0, 0.0, 0.0, 0.0)),
    "left_wrist": ((-0.64, 0.05, 1.08), (1.0, 0.0, 0.0, 0.0)),
    "right_wrist": ((0.64, 0.05, 1.08), (1.0, 0.0, 0.0, 0.0)),
}

# Canonical Humanoid / Mixamo / VRChat bone name aliases (normalized lowercase tokens)
BONE_ALIASES: dict[str, tuple[str, ...]] = {
    "hips": ("hips", "pelvis", "hip", "roothips", "bip01pelvis", "j_bip_c_hips"),
    "chest": ("upperchest", "chest", "spine2", "spine1", "spine", "j_bip_c_upperchest", "j_bip_c_chest", "j_bip_c_spine"),
    "head": ("head", "j_bip_c_head"),
    "left_upper_leg": ("leftupleg", "leftupperleg", "leftthigh", "thighl", "lthigh", "uplegl", "j_bip_l_upperleg"),
    "right_upper_leg": ("rightupleg", "rightupperleg", "rightthigh", "thighr", "rthigh", "uplegr", "j_bip_r_upperleg"),
    "left_lower_leg": ("leftleg", "leftlowerleg", "leftshin", "leftcalf", "shinl", "calfl", "lcalf", "j_bip_l_lowerleg"),
    "right_lower_leg": ("rightleg", "rightlowerleg", "rightshin", "rightcalf", "shinr", "calfr", "rcalf", "j_bip_r_lowerleg"),
    "left_foot": ("leftfoot", "leftankle", "footl", "lfoot", "j_bip_l_foot"),
    "right_foot": ("rightfoot", "rightankle", "footr", "rfoot", "j_bip_r_foot"),
    "left_upper_arm": ("leftarm", "leftupperarm", "upperarml", "lupperarm", "j_bip_l_upperarm"),
    "right_upper_arm": ("rightarm", "rightupperarm", "upperarmr", "rupperarm", "j_bip_r_upperarm"),
    "left_lower_arm": ("leftforearm", "leftlowerarm", "forearml", "lforearm", "j_bip_l_lowerarm"),
    "right_lower_arm": ("rightforearm", "rightlowerarm", "forearmr", "rforearm", "j_bip_r_lowerarm"),
}

_RUNTIME: dict[str, Any] = {
    "stop_requested": False,
    "running": False,
    "packet_count": 0,
    "fps_ema": 0.0,
    "last_rx_wall": 0.0,
    "last_frame_id": -1,
}


def glb_has_skins(path: Path) -> bool:
    """Inspect glTF 2.0 binary header to verify whether the .glb contains rigged skins."""
    if not path.is_file() or path.suffix.lower() != ".glb":
        return False
    try:
        with path.open("rb") as f:
            header = f.read(12)
            if len(header) < 12:
                return False
            magic, _version, _total_len = struct.unpack("<4sII", header)
            if magic != b"glTF":
                return False
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                return False
            chunk_len, chunk_type = struct.unpack("<I4s", chunk_hdr)
            if chunk_type != b"JSON":
                return False
            gltf = json.loads(f.read(chunk_len).decode("utf-8"))
        return len(gltf.get("skins", [])) > 0
    except Exception:
        return False


def discover_model_path(models_dir: Path | None = None) -> str:
    """Find the best candidate .glb/.fbx character file in models/ (preferring rigged .glb)."""
    root = models_dir if models_dir is not None else DEFAULT_MODELS_DIR
    if not root.is_dir():
        return ""
    candidates = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".glb", ".fbx")
    )
    if not candidates:
        return ""
    for p in candidates:
        if glb_has_skins(p):
            return str(p)
    for p in candidates:
        if p.suffix.lower() == ".glb":
            return str(p)
    return str(candidates[0])


def _is_helper_bone(name: str) -> bool:
    """Return True for twist/helper bones such as *Sub that must not be bound."""
    base = name.rsplit(":", 1)[-1].strip()
    return bool(re.search(r"sub$", base, re.IGNORECASE))


def _bone_name_candidates(name: str) -> list[tuple[int, str]]:
    """Return (priority, normalized_key) candidates stripping namespace/character prefixes."""
    raw = name.rsplit(":", 1)[-1].strip()
    low = raw.lower()
    if low.startswith("j_bip_"):
        return [(0, low)]

    for prefix in ("mixamorig_", "valvebiped.", "bip01_", "bip01 "):
        if low.startswith(prefix):
            low = low[len(prefix):]
            break

    tokens = [t for t in re.split(r"[_\.\-\s]+", low) if t]
    if not tokens:
        return []

    candidates: list[tuple[int, str]] = []
    full = re.sub(r"[^a-z0-9]", "", "".join(tokens))
    if full:
        candidates.append((0, full))
    for i in range(1, len(tokens)):
        suffix = re.sub(r"[^a-z0-9]", "", "".join(tokens[i:]))
        if suffix:
            candidates.append((i, suffix))
    return candidates


def _normalize_bone_name(name: str) -> str:
    cands = _bone_name_candidates(name)
    return cands[0][1] if cands else ""


def _match_humanoid_bones(armature_obj: bpy.types.Object) -> dict[str, str]:
    """Map canonical humanoid slots to exact bone names, stripping custom prefixes and ignoring *Sub."""
    # Map normalized key -> (priority, raw_bone_name), preferring exact full matches (priority 0)
    key_best: dict[str, tuple[int, str]] = {}
    for bone in armature_obj.data.bones:
        if _is_helper_bone(bone.name):
            continue
        for prio, key in _bone_name_candidates(bone.name):
            prev = key_best.get(key)
            if prev is None or prio < prev[0]:
                key_best[key] = (prio, bone.name)

    matched: dict[str, str] = {}
    for slot, aliases in BONE_ALIASES.items():
        for alias in aliases:
            if alias in key_best:
                matched[slot] = key_best[alias][1]
                break
    return matched


def _get_or_create_collection(name: str, clear_objects: bool = False) -> bpy.types.Collection:
    scene_col = bpy.context.scene.collection
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        scene_col.children.link(col)
    elif col.name not in scene_col.children:
        scene_col.children.link(col)

    if clear_objects:
        _clear_collection_objects(col)
    return col


def _clear_collection_objects(col: bpy.types.Collection) -> None:
    for obj in list(col.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Armature):
                bpy.data.armatures.remove(data)


def _find_layer_collection(layer_col: bpy.types.LayerCollection, target_name: str) -> bpy.types.LayerCollection | None:
    if layer_col.collection.name == target_name:
        return layer_col
    for child in layer_col.children:
        found = _find_layer_collection(child, target_name)
        if found is not None:
            return found
    return None


def _set_collection_visible(col_name: str, visible: bool) -> None:
    col = bpy.data.collections.get(col_name)
    if col is not None:
        col.hide_viewport = not visible
        col.hide_render = not visible
        for obj in col.objects:
            obj.hide_set(not visible)
    vl = bpy.context.view_layer
    if vl is not None:
        lc = _find_layer_collection(vl.layer_collection, col_name)
        if lc is not None:
            lc.hide_viewport = not visible


def _on_toggle_mannequin(self: Any, context: bpy.types.Context) -> None:
    _set_collection_visible(MANNEQUIN_COLLECTION, bool(self.vrct_show_mannequin))
    _redraw_viewports()


def _on_toggle_character(self: Any, context: bpy.types.Context) -> None:
    _set_collection_visible(CHARACTER_COLLECTION, bool(self.vrct_show_character))
    _redraw_viewports()


def _get_or_create_material(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.45) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = None
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            bsdf = node
            break
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
        out = nt.nodes.new(type="ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = rgba
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _set_smooth_shading(mesh: bpy.types.Mesh) -> None:
    for poly in mesh.polygons:
        poly.use_smooth = True


def _link_object(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    col.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    return obj


def _create_cylinder_mesh(name: str, radius: float = 1.0, segments: int = 14) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius * 0.85,
        depth=1.0,
    )
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth_shading(mesh)
    return mesh


def _create_sphere_mesh(name: str, radius: float = 1.0) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth_shading(mesh)
    return mesh


def _create_beveled_box_mesh(
    name: str,
    size_xyz: tuple[float, float, float],
    taper_top_x: float = 1.0,
    indicator_mat_idx: int = 1,
) -> bpy.types.Mesh:
    """Create a smoothed, beveled volumetric torso/pelvis box with a +Y front indicator."""
    sx, sy, sz = size_xyz
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()

    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    tx = hx * taper_top_x
    verts = [
        bm.verts.new((-hx, -hy, -hz)),
        bm.verts.new((hx, -hy, -hz)),
        bm.verts.new((hx, hy, -hz)),
        bm.verts.new((-hx, hy, -hz)),
        bm.verts.new((-tx, -hy * 0.9, hz)),
        bm.verts.new((tx, -hy * 0.9, hz)),
        bm.verts.new((tx, hy * 0.9, hz)),
        bm.verts.new((-tx, hy * 0.9, hz)),
    ]
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    for f in faces:
        bm.faces.new([verts[i] for i in f])

    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=min(sx, sy, sz) * 0.14,
        segments=2,
        affect="EDGES",
    )

    res = bmesh.ops.create_cube(bm, size=1.0)
    ind_verts = res["verts"]
    for v in ind_verts:
        v.co.x *= sx * 0.28
        v.co.y = v.co.y * 0.025 + hy + 0.012
        v.co.z = v.co.z * (sz * 0.25) + sz * 0.10
    for f in bm.faces:
        if all(v in ind_verts for v in f.verts):
            f.material_index = indicator_mat_idx

    bm.to_mesh(mesh)
    bm.free()
    _set_smooth_shading(mesh)
    return mesh


def _create_head_mesh(name: str) -> bpy.types.Mesh:
    """Create volumetric head ellipsoid + dark forward visor on +Y."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    res_head = bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=14, radius=0.10)
    for v in res_head["verts"]:
        v.co.x *= 0.85
        v.co.y *= 0.98
        v.co.z *= 1.15

    res_visor = bmesh.ops.create_cube(bm, size=1.0)
    visor_verts = res_visor["verts"]
    for v in visor_verts:
        v.co.x *= 0.135
        v.co.y = v.co.y * 0.055 + 0.088
        v.co.z = v.co.z * 0.042 + 0.015
    for f in bm.faces:
        if all(v in visor_verts for v in f.verts):
            f.material_index = 1

    bm.to_mesh(mesh)
    bm.free()
    _set_smooth_shading(mesh)
    return mesh


def _create_foot_wedge_mesh(name: str) -> bpy.types.Mesh:
    """Create directional foot wedge: ankle at origin, flat sole at Z=-0.02, toe pointing +Y."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()

    z_sole = -0.02
    v_hb_l = bm.verts.new((-0.036, -0.050, z_sole))
    v_hb_r = bm.verts.new((0.036, -0.050, z_sole))
    v_tb_l = bm.verts.new((-0.046, 0.175, z_sole))
    v_tb_r = bm.verts.new((0.046, 0.175, z_sole))

    v_ht_l = bm.verts.new((-0.032, -0.040, 0.040))
    v_ht_r = bm.verts.new((0.032, -0.040, 0.040))
    v_tt_l = bm.verts.new((-0.040, 0.175, 0.008))
    v_tt_r = bm.verts.new((0.040, 0.175, 0.008))

    faces = [
        (v_hb_l, v_hb_r, v_tb_r, v_tb_l),
        (v_ht_l, v_tt_l, v_tt_r, v_ht_r),
        (v_hb_l, v_ht_l, v_ht_r, v_hb_r),
        (v_tb_l, v_tb_r, v_tt_r, v_tt_l),
        (v_hb_l, v_tb_l, v_tt_l, v_ht_l),
        (v_hb_r, v_ht_r, v_tt_r, v_tb_r),
    ]
    for f in faces:
        bm.faces.new(f)

    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=0.005,
        segments=2,
        affect="EDGES",
    )
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth_shading(mesh)
    return mesh


def _create_floor_and_axes(col: bpy.types.Collection, mat_floor: bpy.types.Material, mat_x: bpy.types.Material, mat_y: bpy.types.Material) -> None:
    floor_mesh = bpy.data.meshes.new("VRCT_FloorMesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=1.0)
    bm.to_mesh(floor_mesh)
    bm.free()
    floor_obj = bpy.data.objects.new("VRCT_Floor", floor_mesh)
    floor_obj.location = Vector((0.0, 0.0, -0.001))
    floor_obj.data.materials.append(mat_floor)
    _link_object(floor_obj, col)

    grid_mesh = bpy.data.meshes.new("VRCT_FloorGridMesh")
    bm_g = bmesh.new()
    half = 1.0
    step = 0.25
    bar_w = 0.003
    for i in range(-4, 5):
        coord = i * step
        for is_x in (True, False):
            res = bmesh.ops.create_cube(bm_g, size=1.0)
            for v in res["verts"]:
                if is_x:
                    v.co.x *= half * 2.0
                    v.co.y = v.co.y * bar_w + coord
                else:
                    v.co.x = v.co.x * bar_w + coord
                    v.co.y *= half * 2.0
                v.co.z = v.co.z * 0.001 + 0.0002
    bm_g.to_mesh(grid_mesh)
    bm_g.free()
    grid_obj = bpy.data.objects.new("VRCT_FloorGrid", grid_mesh)
    grid_obj.data.materials.append(_get_or_create_material("VRCT_Mat_Grid", (0.28, 0.30, 0.35, 1.0), 0.7))
    _link_object(grid_obj, col)

    for axis_name, dims, pos, mat in (
        ("VRCT_Axis_Forward_Y", (0.02, 0.45, 0.004), (0.0, 0.225, 0.002), mat_y),
        ("VRCT_Axis_Right_X", (0.45, 0.02, 0.004), (0.225, 0.0, 0.002), mat_x),
    ):
        mesh = bpy.data.meshes.new(axis_name + "_Mesh")
        bm_a = bmesh.new()
        res = bmesh.ops.create_cube(bm_a, size=1.0)
        for v in res["verts"]:
            v.co.x *= dims[0]
            v.co.y *= dims[1]
            v.co.z *= dims[2]
        bm_a.to_mesh(mesh)
        bm_a.free()
        obj = bpy.data.objects.new(axis_name, mesh)
        obj.location = Vector(pos)
        obj.data.materials.append(mat)
        _link_object(obj, col)


def ensure_targets() -> bpy.types.Collection:
    """Ensure VRCT_Targets collection and its 9 named Empty objects exist."""
    col_tgt = _get_or_create_collection(TARGETS_COLLECTION, clear_objects=False)
    for empty_name in TRACKER_EMPTY_NAMES.values():
        if bpy.data.objects.get(empty_name) is None:
            emp = bpy.data.objects.new(empty_name, None)
            emp.empty_display_type = "ARROWS"
            emp.empty_display_size = 0.12
            _link_object(emp, col_tgt)
    return col_tgt


def build_mannequin() -> None:
    """Create or rebuild the volumetric VRCT_Mannequin and VRCT_Targets collections."""
    col_man = _get_or_create_collection(MANNEQUIN_COLLECTION, clear_objects=True)
    ensure_targets()

    mats = {
        "torso": _get_or_create_material("VRCT_Mat_Torso", (0.18, 0.45, 0.56, 1.0), 0.45),
        "head": _get_or_create_material("VRCT_Mat_Head", (0.86, 0.84, 0.78, 1.0), 0.40),
        "visor": _get_or_create_material("VRCT_Mat_Visor", (0.05, 0.07, 0.11, 1.0), 0.20),
        "left": _get_or_create_material("VRCT_Mat_Left", (0.15, 0.62, 0.88, 1.0), 0.40),
        "right": _get_or_create_material("VRCT_Mat_Right", (0.92, 0.45, 0.14, 1.0), 0.40),
        "joint": _get_or_create_material("VRCT_Mat_Joint", (0.80, 0.83, 0.87, 1.0), 0.35),
        "floor": _get_or_create_material("VRCT_Mat_Floor", (0.12, 0.13, 0.16, 1.0), 0.85),
        "axis_x": _get_or_create_material("VRCT_Mat_AxisX", (0.85, 0.18, 0.18, 1.0), 0.50),
        "axis_y": _get_or_create_material("VRCT_Mat_AxisY", (0.18, 0.82, 0.25, 1.0), 0.50),
    }

    _create_floor_and_axes(col_man, mats["floor"], mats["axis_x"], mats["axis_y"])

    head_mesh = _create_head_mesh("VRCT_HeadMesh")
    head_mesh.materials.append(mats["head"])
    head_mesh.materials.append(mats["visor"])
    _link_object(bpy.data.objects.new("VRCT_Head", head_mesh), col_man)

    chest_mesh = _create_beveled_box_mesh("VRCT_ChestMesh", (0.28, 0.17, 0.26), taper_top_x=1.18)
    chest_mesh.materials.append(mats["torso"])
    chest_mesh.materials.append(mats["visor"])
    _link_object(bpy.data.objects.new("VRCT_Chest", chest_mesh), col_man)

    pelvis_mesh = _create_beveled_box_mesh("VRCT_PelvisMesh", (0.25, 0.16, 0.15), taper_top_x=0.92)
    pelvis_mesh.materials.append(mats["torso"])
    pelvis_mesh.materials.append(mats["visor"])
    _link_object(bpy.data.objects.new("VRCT_Pelvis", pelvis_mesh), col_man)

    for foot_obj_name, mat_key in (("VRCT_Foot_L", "left"), ("VRCT_Foot_R", "right")):
        foot_mesh = _create_foot_wedge_mesh(foot_obj_name + "_Mesh")
        foot_mesh.materials.append(mats[mat_key])
        _link_object(bpy.data.objects.new(foot_obj_name, foot_mesh), col_man)

    for seg_name, _, _, _, side in LIMB_SEGMENTS:
        seg_mesh = _create_cylinder_mesh(seg_name + "_Mesh", radius=1.0, segments=14)
        seg_mesh.materials.append(mats[side])
        _link_object(bpy.data.objects.new(seg_name, seg_mesh), col_man)

    for jname, radius, side in JOINT_SPHERES:
        sph_mesh = _create_sphere_mesh(f"VRCT_Joint_{jname}_Mesh", radius=radius)
        sph_mesh.materials.append(mats[side])
        _link_object(bpy.data.objects.new(f"VRCT_Joint_{jname}", sph_mesh), col_man)

    reset_pose()


def _clear_bind_offsets() -> None:
    for obj in list(bpy.data.objects):
        if obj.name.startswith("VRCT_Bind_"):
            bpy.data.objects.remove(obj, do_unlink=True)


def _create_bind_offset_empty(
    name: str,
    target_obj: bpy.types.Object,
    world_pos: Vector,
    world_quat: Quaternion,
    col_tgt: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a child Empty under target_obj matching exact rest world pose."""
    existing = bpy.data.objects.get(name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    emp = bpy.data.objects.new(name, None)
    emp.empty_display_type = "PLAIN_AXES"
    emp.empty_display_size = 0.04
    _link_object(emp, col_tgt)

    world_mat = Matrix.Translation(world_pos) @ world_quat.normalized().to_matrix().to_4x4()
    rel_mat = target_obj.matrix_world.inverted() @ world_mat
    loc, rot, _ = rel_mat.decompose()

    emp.parent = target_obj
    emp.matrix_parent_inverse = Matrix.Identity(4)
    emp.location = loc
    emp.rotation_quaternion = rot.normalized()
    emp.scale = Vector((1.0, 1.0, 1.0))
    return emp


def _compute_ik_pole_angle(
    armature_obj: bpy.types.Object,
    upper_bone_name: str | None,
    lower_bone_name: str,
    pole_world_pos: Vector,
) -> float:
    """Compute exact IK pole_angle so upper_bone's local +X matches the rest knee-bend plane."""
    if not upper_bone_name:
        return 0.0
    upper_pbone = armature_obj.pose.bones.get(upper_bone_name)
    lower_pbone = armature_obj.pose.bones.get(lower_bone_name)
    if upper_pbone is None or lower_pbone is None:
        return 0.0

    mw = armature_obj.matrix_world
    p_hip = mw @ upper_pbone.head
    p_ankle = mw @ lower_pbone.tail
    chain_dir = p_ankle - p_hip
    if chain_dir.length < 1e-5:
        return 0.0
    chain_dir.normalize()

    to_pole = pole_world_pos - p_hip
    to_pole_orth = to_pole - chain_dir * to_pole.dot(chain_dir)
    if to_pole_orth.length < 1e-4:
        return 0.0
    to_pole_orth.normalize()

    bone_world_rot = (mw @ upper_pbone.matrix).to_3x3().normalized()
    bone_x = bone_world_rot @ Vector((1.0, 0.0, 0.0))
    bone_x_orth = bone_x - chain_dir * bone_x.dot(chain_dir)
    if bone_x_orth.length < 1e-4:
        return 0.0
    bone_x_orth.normalize()

    dot = max(-1.0, min(1.0, bone_x_orth.dot(to_pole_orth)))
    angle = math.acos(dot)
    # Signed angle from to_pole_orth to bone_x_orth around chain_dir (Blender IK pole_angle convention)
    if chain_dir.dot(to_pole_orth.cross(bone_x_orth)) < 0.0:
        angle = -angle
    return angle


def _pose_bone_world_pose(armature_obj: bpy.types.Object, bone_name: str) -> tuple[Vector, Quaternion]:
    """Return unit-scale world (position, quaternion) of a PoseBone."""
    pbone = armature_obj.pose.bones[bone_name]
    mat = armature_obj.matrix_world @ pbone.matrix
    pos = mat.to_translation()
    rot = mat.to_3x3().normalized().to_quaternion().normalized()
    return pos, rot


def _measure_rest_pose_deltas(
    armature_obj: bpy.types.Object,
    mapped: dict[str, str],
    rest_poses: dict[str, tuple[Vector, Quaternion]],
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    """Measure max (pos_delta_mm, rot_delta_deg) across all mapped bones after binding."""
    bpy.context.view_layer.update()
    max_pos_mm = 0.0
    max_rot_deg = 0.0
    per_bone: dict[str, tuple[float, float]] = {}
    for slot, bname in mapped.items():
        if slot not in rest_poses:
            continue
        p0, q0 = rest_poses[slot]
        p1, q1 = _pose_bone_world_pose(armature_obj, bname)
        if q0.dot(q1) < 0.0:
            q1 = -q1
        pos_mm = float((p1 - p0).length * 1000.0)
        rot_deg = float(math.degrees(q0.rotation_difference(q1).angle))
        per_bone[slot] = (round(pos_mm, 3), round(rot_deg, 3))
        if pos_mm > max_pos_mm:
            max_pos_mm = pos_mm
        if rot_deg > max_rot_deg:
            max_rot_deg = rot_deg
    return max_pos_mm, max_rot_deg, per_bone


def bind_armature_to_targets(armature_obj: bpy.types.Object) -> dict[str, Any]:
    """Bind a rigged Armature's PoseBones to VRCT_Targets empties with exact world-space rest offsets."""
    col_tgt = ensure_targets()
    _clear_bind_offsets()

    mapped = _match_humanoid_bones(armature_obj)
    if not mapped:
        return {"mapped_bones": {}, "constraints": 0, "max_pos_delta_mm": 0.0, "max_rot_delta_deg": 0.0}

    # Temporarily snapshot current live target poses and reset targets to canonical rest pose for binding
    saved_targets: dict[str, tuple[Vector, Quaternion]] = {}
    for empty_name in TRACKER_EMPTY_NAMES.values():
        emp = bpy.data.objects.get(empty_name)
        if emp is not None:
            saved_targets[empty_name] = (emp.location.copy(), emp.rotation_quaternion.copy())
    reset_pose()

    def _clear_vrct_constraints(pbone: bpy.types.PoseBone) -> None:
        for c in list(pbone.constraints):
            if c.name.startswith("VRCT_"):
                pbone.constraints.remove(c)

    # Clear any prior VRCT constraints and reset pose bones so we capture true unbound rest matrices
    for pbone in armature_obj.pose.bones:
        _clear_vrct_constraints(pbone)
        pbone.location = Vector((0.0, 0.0, 0.0))
        pbone.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pbone.rotation_euler = (0.0, 0.0, 0.0)
        pbone.scale = Vector((1.0, 1.0, 1.0))

    bpy.context.view_layer.update()

    rest_poses: dict[str, tuple[Vector, Quaternion]] = {
        slot: _pose_bone_world_pose(armature_obj, bname) for slot, bname in mapped.items()
    }
    created_constraints = 0

    # 1. Hips (WORLD-space Copy Location + Copy Rotation via VRCT_Bind_hips under Waist)
    if "hips" in mapped:
        bname = mapped["hips"]
        pbone = armature_obj.pose.bones[bname]
        waist_obj = bpy.data.objects["Waist"]
        pos_w, quat_w = rest_poses["hips"]
        off_hips = _create_bind_offset_empty("VRCT_Bind_hips", waist_obj, pos_w, quat_w, col_tgt)

        c_loc = pbone.constraints.new(type="COPY_LOCATION")
        c_loc.name = "VRCT_Hips_Loc"
        c_loc.target = off_hips
        c_loc.target_space = "WORLD"
        c_loc.owner_space = "WORLD"
        created_constraints += 1

        c_rot = pbone.constraints.new(type="COPY_ROTATION")
        c_rot.name = "VRCT_Hips_Rot"
        c_rot.target = off_hips
        c_rot.target_space = "WORLD"
        c_rot.owner_space = "WORLD"
        created_constraints += 1

    # 2. Chest & Head (WORLD-space Copy Rotation via rest-offset empties)
    for slot, target_name, influence in (("chest", "Chest", 0.85), ("head", "Head", 1.0)):
        if slot not in mapped:
            continue
        bname = mapped[slot]
        pbone = armature_obj.pose.bones[bname]
        tgt_obj = bpy.data.objects[target_name]
        pos_w, quat_w = rest_poses[slot]
        off_obj = _create_bind_offset_empty(f"VRCT_Bind_{slot}", tgt_obj, pos_w, quat_w, col_tgt)

        c_rot = pbone.constraints.new(type="COPY_ROTATION")
        c_rot.name = f"VRCT_{slot}_Rot"
        c_rot.target = off_obj
        c_rot.target_space = "WORLD"
        c_rot.owner_space = "WORLD"
        c_rot.influence = influence
        created_constraints += 1

    # 3. Legs: 2-bone IK on LowerLeg (with rest-aligned IK & knee pole empties) + Copy Rotation on Foot
    mw = armature_obj.matrix_world
    for side, lower_slot, upper_slot, foot_slot, foot_tgt, knee_tgt in (
        ("L", "left_lower_leg", "left_upper_leg", "left_foot", "LeftFoot", "LeftKnee"),
        ("R", "right_lower_leg", "right_upper_leg", "right_foot", "RightFoot", "RightKnee"),
    ):
        foot_obj = bpy.data.objects[foot_tgt]
        knee_obj = bpy.data.objects[knee_tgt]

        if lower_slot in mapped:
            bname = mapped[lower_slot]
            pbone = armature_obj.pose.bones[bname]
            ankle_world = mw @ pbone.tail
            knee_world = mw @ pbone.head
            ik_emp = _create_bind_offset_empty(
                f"VRCT_Bind_leg_ik_{side}", foot_obj, ankle_world, Quaternion((1.0, 0.0, 0.0, 0.0)), col_tgt
            )
            pole_world = knee_world + Vector((0.0, 0.35, 0.0))
            pole_emp = _create_bind_offset_empty(
                f"VRCT_Bind_knee_pole_{side}", knee_obj, pole_world, Quaternion((1.0, 0.0, 0.0, 0.0)), col_tgt
            )

            c_ik = pbone.constraints.new(type="IK")
            c_ik.name = f"VRCT_LegIK_{side}"
            c_ik.target = ik_emp
            c_ik.pole_target = pole_emp
            c_ik.chain_count = 2
            c_ik.pole_angle = _compute_ik_pole_angle(armature_obj, mapped.get(upper_slot), bname, pole_world)
            created_constraints += 1

        if foot_slot in mapped:
            bname = mapped[foot_slot]
            pbone = armature_obj.pose.bones[bname]
            pos_w, quat_w = rest_poses[foot_slot]
            off_foot = _create_bind_offset_empty(f"VRCT_Bind_{foot_slot}", foot_obj, pos_w, quat_w, col_tgt)
            c_rot = pbone.constraints.new(type="COPY_ROTATION")
            c_rot.name = f"VRCT_FootRot_{side}"
            c_rot.target = off_foot
            c_rot.target_space = "WORLD"
            c_rot.owner_space = "WORLD"
            created_constraints += 1

    # 4. Arms: Damped Track directly to Elbow & Wrist targets (driven by trackers or joints)
    for side, arm_slot, forearm_slot, elbow_tgt, wrist_tgt in (
        ("L", "left_upper_arm", "left_lower_arm", "LeftElbow", "LeftWrist"),
        ("R", "right_upper_arm", "right_lower_arm", "RightElbow", "RightWrist"),
    ):
        if arm_slot in mapped:
            bname = mapped[arm_slot]
            pbone = armature_obj.pose.bones[bname]
            c_trk = pbone.constraints.new(type="DAMPED_TRACK")
            c_trk.name = f"VRCT_ArmTrack_{side}"
            c_trk.target = bpy.data.objects[elbow_tgt]
            c_trk.track_axis = "TRACK_Y"
            c_trk.influence = 1.0
            created_constraints += 1

        if forearm_slot in mapped:
            bname = mapped[forearm_slot]
            pbone = armature_obj.pose.bones[bname]
            c_ftrk = pbone.constraints.new(type="DAMPED_TRACK")
            c_ftrk.name = f"VRCT_ForeArmTrack_{side}"
            c_ftrk.target = bpy.data.objects[wrist_tgt]
            c_ftrk.track_axis = "TRACK_Y"
            c_ftrk.influence = 1.0
            created_constraints += 1

    core_rest_slots = {
        k: v
        for k, v in mapped.items()
        if k not in ("left_upper_arm", "right_upper_arm", "left_lower_arm", "right_lower_arm")
    }
    max_pos_mm, max_rot_deg, per_bone = _measure_rest_pose_deltas(armature_obj, core_rest_slots, rest_poses)

    # Restore previous live target transforms if any were non-rest
    for empty_name, (loc, rot) in saved_targets.items():
        emp = bpy.data.objects.get(empty_name)
        if emp is not None:
            emp.location = loc
            emp.rotation_quaternion = rot
    bpy.context.view_layer.update()

    return {
        "mapped_bones": mapped,
        "constraints": created_constraints,
        "max_pos_delta_mm": round(max_pos_mm, 3),
        "max_rot_delta_deg": round(max_rot_deg, 3),
        "per_bone_deltas": per_bone,
    }


def _get_reference_leg_span_m(fallback: float = 0.7425) -> float:
    """Return calibrated hip-to-ankle leg span (m) from tpose_alignment.json if available."""
    if DEFAULT_ALIGNMENT_PATH.is_file():
        try:
            data = json.loads(DEFAULT_ALIGNMENT_PATH.read_text(encoding="utf-8"))
            bones = data.get("bone_lengths_m") or {}
            spans: list[float] = []
            if "left_femur" in bones and "left_tibia" in bones:
                spans.append(float(bones["left_femur"]) + float(bones["left_tibia"]))
            if "right_femur" in bones and "right_tibia" in bones:
                spans.append(float(bones["right_femur"]) + float(bones["right_tibia"]))
            if spans:
                val = sum(spans) / len(spans)
                if 0.30 < val < 1.50:
                    return val
        except Exception:
            pass
    return float(fallback)


def _get_armature_leg_span_m(armature_obj: bpy.types.Object) -> float | None:
    """Measure an armature's world-space vertical leg span (hip/upleg head to ankle/foot head)."""
    mapped = _match_humanoid_bones(armature_obj)
    mw = armature_obj.matrix_world
    hip_zs: list[float] = []
    ankle_zs: list[float] = []
    for s in ("left_upper_leg", "right_upper_leg"):
        if s in mapped:
            hip_zs.append(float((mw @ armature_obj.data.bones[mapped[s]].head_local).z))
    if not hip_zs and "hips" in mapped:
        hip_zs.append(float((mw @ armature_obj.data.bones[mapped["hips"]].head_local).z))

    for s in ("left_lower_leg", "right_lower_leg"):
        if s in mapped:
            ankle_zs.append(float((mw @ armature_obj.data.bones[mapped[s]].tail_local).z))
    if not ankle_zs:
        for s in ("left_foot", "right_foot"):
            if s in mapped:
                ankle_zs.append(float((mw @ armature_obj.data.bones[mapped[s]].head_local).z))

    if not hip_zs or not ankle_zs:
        return None
    span = (sum(hip_zs) / len(hip_zs)) - (sum(ankle_zs) / len(ankle_zs))
    return span if span > 1e-4 else None


def _compute_world_bbox(objects: list[bpy.types.Object]) -> tuple[Vector, Vector] | None:
    mesh_objs = [o for o in objects if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0]
    if not mesh_objs:
        return None
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    for obj in mesh_objs:
        mw = obj.matrix_world
        for corner in obj.bound_box:
            wc = mw @ Vector(corner)
            for i in range(3):
                if wc[i] < mins[i]:
                    mins[i] = wc[i]
                if wc[i] > maxs[i]:
                    maxs[i] = wc[i]
    return Vector(mins), Vector(maxs)


def import_and_bind_character(
    filepath: str | Path,
    auto_scale: bool = True,
    target_height_m: float = 1.65,
) -> dict[str, Any]:
    """Import a .glb/.fbx character into VRCT_Character, place feet at Z=0, and bind if rigged."""
    src = Path(filepath)
    if not src.is_file():
        raise FileNotFoundError(f"Character file not found: {src}")

    col_char = _get_or_create_collection(CHARACTER_COLLECTION, clear_objects=True)
    _clear_bind_offsets()

    before_names = set(bpy.data.objects.keys())
    ext = src.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(src), automatic_bone_orientation=True)
    else:
        raise ValueError(f"Unsupported model extension {ext!r}; expected .glb, .gltf, or .fbx")

    new_objs = [bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in before_names]
    if not new_objs:
        raise RuntimeError(f"Importer produced no objects for {src}")

    # Move imported objects exclusively to VRCT_Character
    new_set = set(new_objs)
    for obj in new_objs:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col_char.objects.link(obj)

    # Create a root Empty for uniform scaling and floor alignment
    root_empty = bpy.data.objects.new(CHARACTER_ROOT_NAME, None)
    root_empty.empty_display_type = "PLAIN_AXES"
    root_empty.empty_display_size = 0.25
    _link_object(root_empty, col_char)

    for obj in new_objs:
        if obj.parent is None or obj.parent not in new_set:
            obj.parent = root_empty
            obj.matrix_parent_inverse = Matrix.Identity(4)

    bpy.context.view_layer.update()

    # Ensure character faces +Y (anatomical Left at -X, Right at +X) matching VRCT_Targets
    armatures_pre = [o for o in new_objs if o.type == "ARMATURE"]
    if armatures_pre:
        arm0 = armatures_pre[0]
        pre_map = _match_humanoid_bones(arm0)
        l_slot, r_slot = (
            ("left_upper_leg", "right_upper_leg")
            if ("left_upper_leg" in pre_map and "right_upper_leg" in pre_map)
            else ("left_upper_arm", "right_upper_arm")
        )
        if l_slot in pre_map and r_slot in pre_map:
            lx = (arm0.matrix_world @ arm0.data.bones[pre_map[l_slot]].head_local).x
            rx = (arm0.matrix_world @ arm0.data.bones[pre_map[r_slot]].head_local).x
            if lx > rx:
                root_empty.rotation_quaternion = Quaternion((0.0, 0.0, 1.0), math.pi)
                bpy.context.view_layer.update()

    armatures = [o for o in new_objs if o.type == "ARMATURE"]
    bbox = _compute_world_bbox(new_objs)
    height_m = 0.0
    min_z = 0.0
    if bbox is not None:
        b_min, b_max = bbox
        raw_h = float(b_max.z - b_min.z)
        if auto_scale and target_height_m > 0.1:
            scale_factor: float | None = None
            if armatures:
                arm_leg_span = _get_armature_leg_span_m(armatures[0])
                if arm_leg_span is not None and arm_leg_span > 1e-4:
                    ref_leg_span = _get_reference_leg_span_m(fallback=float(target_height_m) * 0.45)
                    scale_factor = ref_leg_span / arm_leg_span
            if scale_factor is None and raw_h > 1e-4:
                scale_factor = float(target_height_m) / raw_h
            if scale_factor is not None:
                root_empty.scale = Vector((scale_factor, scale_factor, scale_factor))
                bpy.context.view_layer.update()
                b_min, b_max = _compute_world_bbox(new_objs)  # type: ignore[misc]
        mid_x = 0.5 * (b_min.x + b_max.x)
        mid_y = 0.5 * (b_min.y + b_max.y)
        root_empty.location += Vector((-mid_x, -mid_y, -b_min.z))
        bpy.context.view_layer.update()
        final_bbox = _compute_world_bbox(new_objs)
        if final_bbox is not None:
            height_m = float(final_bbox[1].z - final_bbox[0].z)
            min_z = float(final_bbox[0].z)

    if not armatures:
        return {
            "path": str(src),
            "rigged": False,
            "armature": None,
            "constraints": 0,
            "mapped_bones": {},
            "height_m": round(height_m, 4),
            "min_z": round(min_z, 5),
            "meshes": sum(1 for o in new_objs if o.type == "MESH"),
            "status": f"Static mesh (no skeleton) | H={height_m:.2f}m",
        }

    arm_obj = armatures[0]
    bind_res = bind_armature_to_targets(arm_obj)
    n_c = int(bind_res["constraints"])
    status = (
        f"Bound {len(bind_res['mapped_bones'])} bones ({n_c} constraints) | H={height_m:.2f}m"
        if n_c > 0
        else f"Armature found ({arm_obj.name}), no matching Humanoid bones"
    )
    return {
        "path": str(src),
        "rigged": True,
        "armature": arm_obj.name,
        "constraints": n_c,
        "mapped_bones": bind_res["mapped_bones"],
        "max_pos_delta_mm": bind_res.get("max_pos_delta_mm", 0.0),
        "max_rot_delta_deg": bind_res.get("max_rot_delta_deg", 0.0),
        "per_bone_deltas": bind_res.get("per_bone_deltas", {}),
        "height_m": round(height_m, 4),
        "min_z": round(min_z, 5),
        "meshes": sum(1 for o in new_objs if o.type == "MESH"),
        "status": status,
    }


def _place_limb(obj: bpy.types.Object | None, p0: Vector, p1: Vector, radius: float) -> None:
    if obj is None:
        return
    diff = p1 - p0
    length = diff.length
    if length < 1e-4:
        return
    obj.location = (p0 + p1) * 0.5
    obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(diff.normalized())
    obj.scale = Vector((radius, radius, length))


def apply_packet(packet: dict[str, Any]) -> None:
    """Update mannequin geometry and VRCT_Targets empties from a decoded UDP JSON packet."""
    joints_raw = packet.get("joints") or {}
    trackers_raw = packet.get("trackers") or {}

    joints: dict[str, Vector] = {}
    for k, coords in joints_raw.items():
        if isinstance(coords, (list, tuple)) and len(coords) == 3:
            joints[k] = Vector((float(coords[0]), float(coords[1]), float(coords[2])))

    # Compensate upper-body Z if rig.py floor-clamped below-zero ankles up to Z=0.02
    clamp_lifts: list[float] = []
    planted_foot_zs: list[float] = []
    for ft_key, ank_key in (("left_foot", "left_ankle"), ("right_foot", "right_ankle")):
        ft_data = trackers_raw.get(ft_key)
        if isinstance(ft_data, dict) and isinstance(ft_data.get("p"), (list, tuple)) and len(ft_data["p"]) == 3:
            fz = float(ft_data["p"][2])
            if fz <= 0.03:
                planted_foot_zs.append(fz)
                if ank_key in joints:
                    diff_z = fz - float(joints[ank_key].z)
                    if diff_z > 0.005:
                        clamp_lifts.append(diff_z)

    upper_lift_z = 0.0
    if clamp_lifts and "waist" in trackers_raw and isinstance(trackers_raw["waist"], dict):
        wp = trackers_raw["waist"].get("p")
        if isinstance(wp, (list, tuple)) and len(wp) == 3 and planted_foot_zs:
            raw_lift = sum(clamp_lifts) / len(clamp_lifts)
            ref_leg_span = _get_reference_leg_span_m(fallback=0.7425)
            live_span = float(wp[2]) - (sum(planted_foot_zs) / len(planted_foot_zs))
            max_needed = max(0.0, ref_leg_span - live_span)
            upper_lift_z = min(raw_lift, max_needed)

    for t_key, empty_name in TRACKER_EMPTY_NAMES.items():
        tdata = trackers_raw.get(t_key)
        emp = bpy.data.objects.get(empty_name)
        if emp is None or not isinstance(tdata, dict):
            continue
        p = tdata.get("p")
        q = tdata.get("q")
        if isinstance(p, (list, tuple)) and len(p) == 3:
            dz = upper_lift_z if t_key in ("waist", "chest", "head") else 0.0
            emp.location = Vector((float(p[0]), float(p[1]), float(p[2]) + dz))
        if isinstance(q, (list, tuple)) and len(q) == 4:
            emp.rotation_quaternion = Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3])))

    # Fallback/joint-driven arm targets so arms animate in 3pt, 6pt, and 8pt profiles
    for joint_key, empty_name in (
        ("left_elbow", "LeftElbow"),
        ("right_elbow", "RightElbow"),
        ("left_wrist", "LeftWrist"),
        ("right_wrist", "RightWrist"),
    ):
        if joint_key in trackers_raw and isinstance(trackers_raw[joint_key], dict):
            continue
        if joint_key in joints:
            emp = bpy.data.objects.get(empty_name)
            if emp is not None:
                emp.location = joints[joint_key]

    def _set_tracker_part(obj_name: str, tracker_key: str, fallback_joint: str | None = None) -> None:
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            return
        tdata = trackers_raw.get(tracker_key)
        if isinstance(tdata, dict):
            p = tdata.get("p")
            q = tdata.get("q")
            if isinstance(p, (list, tuple)) and len(p) == 3:
                obj.location = Vector((float(p[0]), float(p[1]), float(p[2])))
            if isinstance(q, (list, tuple)) and len(q) == 4:
                obj.rotation_quaternion = Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        elif fallback_joint and fallback_joint in joints:
            obj.location = joints[fallback_joint]

    _set_tracker_part("VRCT_Pelvis", "waist", "hip")
    _set_tracker_part("VRCT_Chest", "chest", "neck")
    _set_tracker_part("VRCT_Head", "head", "head")
    _set_tracker_part("VRCT_Foot_L", "left_foot", "left_ankle")
    _set_tracker_part("VRCT_Foot_R", "right_foot", "right_ankle")

    for seg_name, j_start, j_end, radius, _ in LIMB_SEGMENTS:
        if j_start in joints and j_end in joints:
            _place_limb(bpy.data.objects.get(seg_name), joints[j_start], joints[j_end], radius)

    for jname, _, _ in JOINT_SPHERES:
        if jname in joints:
            sph = bpy.data.objects.get(f"VRCT_Joint_{jname}")
            if sph is not None:
                sph.location = joints[jname]


def reset_pose() -> None:
    """Reset mannequin and VRCT_Targets to calibrated upright standing pose at Z = 0 facing +Y."""
    ref_leg_span = _get_reference_leg_span_m(fallback=0.7425)
    foot_z = 0.02
    waist_z = foot_z + ref_leg_span
    z_shift = waist_z - REST_TRACKERS["waist"][0][2]

    joints_out = {}
    for k, coords in REST_JOINTS.items():
        x, y, z = coords
        if "ankle" in k:
            joints_out[k] = [x, y, foot_z]
        elif "knee" in k:
            joints_out[k] = [x, y, foot_z + 0.5 * ref_leg_span]
        else:
            joints_out[k] = [x, y, z + z_shift]

    trackers_out = {}
    for k, (pos, quat) in REST_TRACKERS.items():
        x, y, z = pos
        if "foot" in k:
            p = [x, y, foot_z]
        elif "knee" in k:
            p = [x, y, foot_z + 0.5 * ref_leg_span]
        else:
            p = [x, y, z + z_shift]
        trackers_out[k] = {"p": p, "q": list(quat), "v": 1}

    apply_packet({"joints": joints_out, "trackers": trackers_out})


def _redraw_viewports() -> None:
    wm = bpy.context.window_manager
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


class VRCT_OT_BuildMannequin(bpy.types.Operator):
    """Build or rebuild the volumetric VRCT FBT mannequin and IK targets"""

    bl_idname = "vrct.build_mannequin"
    bl_label = "Build Mannequin"

    def execute(self, context: bpy.types.Context) -> set[str]:
        build_mannequin()
        context.scene.vrct_status_text = "Mannequin ready (Z=0, +Y forward)"
        _redraw_viewports()
        return {"FINISHED"}


class VRCT_OT_ImportCharacter(bpy.types.Operator):
    """Auto-load and bind a .glb/.fbx character from models/ to VRCT_Targets"""

    bl_idname = "vrct.import_character"
    bl_label = "Import & Bind Character"

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        model_path = scene.vrct_model_path.strip() or discover_model_path()
        if not model_path:
            self.report({"WARNING"}, f"No .glb/.fbx files found in {DEFAULT_MODELS_DIR}")
            scene.vrct_character_status = "No .glb/.fbx found in models/"
            return {"CANCELLED"}
        scene.vrct_model_path = model_path
        if bpy.data.objects.get("Waist") is None:
            build_mannequin()
        try:
            res = import_and_bind_character(
                model_path,
                auto_scale=bool(scene.vrct_auto_scale),
                target_height_m=float(scene.vrct_target_height_m),
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Import failed: {exc}")
            scene.vrct_character_status = f"Error: {exc}"
            return {"CANCELLED"}

        scene.vrct_character_status = res["status"]
        _set_collection_visible(CHARACTER_COLLECTION, bool(scene.vrct_show_character))
        if not res["rigged"]:
            self.report({"WARNING"}, f"{Path(model_path).name}: static unrigged mesh (no skeleton).")
        else:
            self.report({"INFO"}, res["status"])
        _redraw_viewports()
        return {"FINISHED"}


class VRCT_OT_ResetPose(bpy.types.Operator):
    """Reset mannequin and targets to standing pose"""

    bl_idname = "vrct.reset_pose"
    bl_label = "Reset Pose"

    def execute(self, context: bpy.types.Context) -> set[str]:
        if bpy.data.objects.get("VRCT_Pelvis") is None:
            build_mannequin()
        else:
            reset_pose()
        context.scene.vrct_status_text = "Pose reset"
        _redraw_viewports()
        return {"FINISHED"}


class VRCT_OT_StopReceive(bpy.types.Operator):
    """Stop the live UDP receiver"""

    bl_idname = "vrct.stop_receive"
    bl_label = "Stop"

    def execute(self, context: bpy.types.Context) -> set[str]:
        _RUNTIME["stop_requested"] = True
        context.scene.vrct_status_text = "Stopping..."
        return {"FINISHED"}


class VRCT_OT_LiveReceive(bpy.types.Operator):
    """Receive live FBT telemetry over non-blocking UDP at 30 Hz"""

    bl_idname = "vrct.live_receive"
    bl_label = "Start Live Receive"

    _timer: Any = None
    _sock: socket.socket | None = None

    def _cleanup(self, context: bpy.types.Context) -> None:
        wm = context.window_manager
        if self._timer is not None and wm is not None:
            try:
                wm.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        _RUNTIME["running"] = False
        _RUNTIME["stop_requested"] = False
        if context.scene is not None:
            context.scene.vrct_is_running = False

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if _RUNTIME["stop_requested"]:
            self._cleanup(context)
            context.scene.vrct_status_text = "Stopped"
            _redraw_viewports()
            return {"FINISHED"}

        if event.type != "TIMER" or self._sock is None:
            return {"PASS_THROUGH"}

        latest_raw: bytes | None = None
        while True:
            try:
                data, _ = self._sock.recvfrom(65535)
                latest_raw = data
            except BlockingIOError:
                break
            except OSError:
                break

        now = time.perf_counter()
        if latest_raw is not None:
            try:
                packet = json.loads(latest_raw.decode("utf-8"))
                if isinstance(packet, dict):
                    apply_packet(packet)
                    _RUNTIME["packet_count"] += 1
                    _RUNTIME["last_frame_id"] = int(packet.get("frame_id", -1))
                    prev_rx = float(_RUNTIME["last_rx_wall"])
                    if prev_rx > 0.0:
                        dt = max(1e-4, now - prev_rx)
                        inst_fps = min(120.0, 1.0 / dt)
                        ema = float(_RUNTIME["fps_ema"])
                        _RUNTIME["fps_ema"] = inst_fps if ema <= 0.0 else (0.85 * ema + 0.15 * inst_fps)
                    _RUNTIME["last_rx_wall"] = now
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                pass

        last_rx = float(_RUNTIME["last_rx_wall"])
        if last_rx > 0.0:
            age_ms = (now - last_rx) * 1000.0
            context.scene.vrct_status_text = (
                f"Live | {_RUNTIME['fps_ema']:.1f} FPS | "
                f"pkts={_RUNTIME['packet_count']} | age={age_ms:.0f} ms"
            )
        else:
            context.scene.vrct_status_text = f"Listening on {DEFAULT_UDP_HOST}:{context.scene.vrct_udp_port}..."

        _redraw_viewports()
        return {"PASS_THROUGH"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _RUNTIME["running"]:
            return {"CANCELLED"}

        if bpy.data.objects.get("VRCT_Pelvis") is None:
            build_mannequin()

        port = int(context.scene.vrct_udp_port)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((DEFAULT_UDP_HOST, port))
        except OSError as exc:
            sock.close()
            self.report({"ERROR"}, f"Cannot bind UDP {DEFAULT_UDP_HOST}:{port}: {exc}")
            context.scene.vrct_status_text = f"Bind error on :{port}"
            return {"CANCELLED"}

        sock.setblocking(False)
        self._sock = sock
        _RUNTIME["stop_requested"] = False
        _RUNTIME["running"] = True
        _RUNTIME["packet_count"] = 0
        _RUNTIME["fps_ema"] = 0.0
        _RUNTIME["last_rx_wall"] = 0.0
        context.scene.vrct_is_running = True
        context.scene.vrct_status_text = f"Listening on {DEFAULT_UDP_HOST}:{port}..."

        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 30.0, window=context.window)
        wm.modal_handler_add(self)
        _redraw_viewports()
        return {"RUNNING_MODAL"}


class VRCT_PT_MainPanel(bpy.types.Panel):
    """VRChatTracker Real-Time FBT Viewer N-Panel"""

    bl_label = "VRCT FBT Viewer"
    bl_idname = "VRCT_PT_MainPanel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "VRCT FBT"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene

        col = layout.column(align=True)
        col.prop(scene, "vrct_udp_port", text="UDP Port")
        col.separator()
        col.operator("vrct.build_mannequin", icon="OUTLINER_OB_ARMATURE")
        row = col.row(align=True)
        row.enabled = not scene.vrct_is_running
        row.operator("vrct.live_receive", icon="PLAY")
        row2 = col.row(align=True)
        row2.enabled = scene.vrct_is_running
        row2.operator("vrct.stop_receive", icon="PAUSE")
        col.operator("vrct.reset_pose", icon="LOOP_BACK")

        box = layout.box()
        box.label(text=scene.vrct_status_text or "Idle", icon="INFO")

        layout.separator()
        char_box = layout.box()
        char_box.label(text="Character (.glb / .fbx)", icon="ARMATURE_DATA")
        char_box.prop(scene, "vrct_model_path", text="Model")
        row_sc = char_box.row(align=True)
        row_sc.prop(scene, "vrct_auto_scale", text="Auto Scale")
        sub_h = row_sc.row(align=True)
        sub_h.enabled = scene.vrct_auto_scale
        sub_h.prop(scene, "vrct_target_height_m", text="Height (m)")
        char_box.operator("vrct.import_character", icon="IMPORT")

        row_vis = char_box.row(align=True)
        row_vis.prop(scene, "vrct_show_mannequin", text="Show Mannequin", toggle=True)
        row_vis.prop(scene, "vrct_show_character", text="Show Character", toggle=True)
        char_box.prop(scene, "vrct_auto_load_character", text="Auto-load rigged on startup")
        char_box.label(text=scene.vrct_character_status or "No character loaded")


_CLASSES = (
    VRCT_OT_BuildMannequin,
    VRCT_OT_ImportCharacter,
    VRCT_OT_ResetPose,
    VRCT_OT_StopReceive,
    VRCT_OT_LiveReceive,
    VRCT_PT_MainPanel,
)


def register() -> None:
    bpy.types.Scene.vrct_udp_port = bpy.props.IntProperty(
        name="UDP Port",
        default=DEFAULT_UDP_PORT,
        min=1024,
        max=65535,
    )
    bpy.types.Scene.vrct_is_running = bpy.props.BoolProperty(
        name="Running",
        default=False,
    )
    bpy.types.Scene.vrct_status_text = bpy.props.StringProperty(
        name="Status",
        default="Idle",
    )
    bpy.types.Scene.vrct_model_path = bpy.props.StringProperty(
        name="Model Path",
        subtype="FILE_PATH",
        default=discover_model_path(),
    )
    bpy.types.Scene.vrct_auto_scale = bpy.props.BoolProperty(
        name="Auto Scale",
        default=True,
    )
    bpy.types.Scene.vrct_target_height_m = bpy.props.FloatProperty(
        name="Target Height (m)",
        default=1.65,
        min=0.4,
        max=3.0,
    )
    bpy.types.Scene.vrct_show_mannequin = bpy.props.BoolProperty(
        name="Show Mannequin",
        default=True,
        update=_on_toggle_mannequin,
    )
    bpy.types.Scene.vrct_show_character = bpy.props.BoolProperty(
        name="Show Character",
        default=True,
        update=_on_toggle_character,
    )
    bpy.types.Scene.vrct_auto_load_character = bpy.props.BoolProperty(
        name="Auto-load rigged on startup",
        default=True,
    )
    bpy.types.Scene.vrct_character_status = bpy.props.StringProperty(
        name="Character Status",
        default="No character loaded",
    )
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    _RUNTIME["stop_requested"] = True
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    for attr in (
        "vrct_udp_port",
        "vrct_is_running",
        "vrct_status_text",
        "vrct_model_path",
        "vrct_auto_scale",
        "vrct_target_height_m",
        "vrct_show_mannequin",
        "vrct_show_character",
        "vrct_auto_load_character",
        "vrct_character_status",
    ):
        if hasattr(bpy.types.Scene, attr):
            delattr(bpy.types.Scene, attr)


def _run_synthetic_armature_bind_test() -> None:
    """Verify Mixamo/Humanoid bone matching and constraint creation on a synthetic armature."""
    arm_data = bpy.data.armatures.new("VRCT_SynthTestArmatureData")
    arm_obj = bpy.data.objects.new("VRCT_SynthTestArmature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones_spec = (
        ("mixamorig:Hips", (0.0, 0.0, 0.90), (0.0, 0.0, 1.05), None),
        ("mixamorig:Spine2", (0.0, 0.0, 1.05), (0.0, 0.0, 1.40), "mixamorig:Hips"),
        ("mixamorig:Head", (0.0, 0.0, 1.45), (0.0, 0.0, 1.65), "mixamorig:Spine2"),
        ("mixamorig:LeftUpLeg", (-0.10, 0.0, 0.90), (-0.10, 0.02, 0.48), "mixamorig:Hips"),
        ("mixamorig:LeftLeg", (-0.10, 0.02, 0.48), (-0.10, 0.0, 0.06), "mixamorig:LeftUpLeg"),
        ("mixamorig:LeftFoot", (-0.10, 0.0, 0.06), (-0.10, 0.16, 0.0), "mixamorig:LeftLeg"),
        ("mixamorig:RightUpLeg", (0.10, 0.0, 0.90), (0.10, 0.02, 0.48), "mixamorig:Hips"),
        ("mixamorig:RightLeg", (0.10, 0.02, 0.48), (0.10, 0.0, 0.06), "mixamorig:RightUpLeg"),
        ("mixamorig:RightFoot", (0.10, 0.0, 0.06), (0.10, 0.16, 0.0), "mixamorig:RightLeg"),
        ("mixamorig:LeftArm", (-0.18, 0.0, 1.40), (-0.42, 0.02, 1.24), "mixamorig:Spine2"),
        ("mixamorig:LeftForeArm", (-0.42, 0.02, 1.24), (-0.64, 0.05, 1.08), "mixamorig:LeftArm"),
        ("mixamorig:RightArm", (0.18, 0.0, 1.40), (0.42, 0.02, 1.24), "mixamorig:Spine2"),
        ("mixamorig:RightForeArm", (0.42, 0.02, 1.24), (0.64, 0.05, 1.08), "mixamorig:RightArm"),
    )
    eb = arm_data.edit_bones
    created: dict[str, Any] = {}
    for bname, head, tail, parent_name in bones_spec:
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent_name:
            b.parent = created[parent_name]
        created[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    bind_res = bind_armature_to_targets(arm_obj)
    expected_slots = {
        "hips", "chest", "head",
        "left_upper_leg", "left_lower_leg", "left_foot",
        "right_upper_leg", "right_lower_leg", "right_foot",
        "left_upper_arm", "left_lower_arm",
        "right_upper_arm", "right_lower_arm",
    }
    assert expected_slots.issubset(bind_res["mapped_bones"].keys()), f"Missing slots: {bind_res}"
    assert bind_res["constraints"] == 12, f"Expected 12 constraints, got {bind_res['constraints']}"
    print(f"[test-import] Synthetic Mixamo bind OK: {bind_res['constraints']} constraints, {len(bind_res['mapped_bones'])} bones")

    bpy.data.objects.remove(arm_obj, do_unlink=True)
    bpy.data.armatures.remove(arm_data)
    _clear_bind_offsets()


def run_test_import(model_override: str | None = None) -> None:
    """Headless Blender smoke test entrypoint (-- --test-import [--model <path>])."""
    try:
        unregister()
    except Exception:
        pass
    register()
    build_mannequin()

    shibahu_dir = DEFAULT_MODELS_DIR / "shibahu"
    model_path = model_override or discover_model_path(shibahu_dir if shibahu_dir.is_dir() else None) or discover_model_path()
    assert model_path, f"No model found in {DEFAULT_MODELS_DIR}"
    res = import_and_bind_character(model_path, auto_scale=True, target_height_m=1.65)
    print(f"[test-import] Imported: {json.dumps(res, ensure_ascii=True)}")
    assert abs(res["min_z"]) < 1e-3, f"Expected feet near Z=0, got min_z={res['min_z']}"
    if not res["rigged"]:
        assert abs(res["height_m"] - 1.65) < 1e-2, f"Expected scaled height ~1.65m, got {res['height_m']}"
        assert res["constraints"] == 0, "Static unrigged mesh must not have fake constraints"
    else:
        assert 0.5 < res["height_m"] < 2.5, f"Unexpected scaled character height {res['height_m']}"
        arm_obj = bpy.data.objects[res["armature"]]
        arm_span = _get_armature_leg_span_m(arm_obj)
        ref_span = _get_reference_leg_span_m(fallback=1.65 * 0.45)
        assert arm_span is not None and abs(arm_span - ref_span) < 1e-3, f"Expected leg span ~{ref_span:.4f}, got {arm_span}"
        assert res["constraints"] > 0, f"Expected constraints > 0 for rigged model, got {res}"
        for bname in res["mapped_bones"].values():
            assert not _is_helper_bone(bname), f"Helper *Sub bone must not be bound: {bname}"
        assert res["max_pos_delta_mm"] < 2.0, f"Rest pos delta too large: {res['max_pos_delta_mm']} mm"
        assert res["max_rot_delta_deg"] < 2.0, f"Rest rot delta too large: {res['max_rot_delta_deg']} deg"

        # Verify LeftWrist / RightWrist exist and all 4 arm bones track an arm-down joints packet (3pt style)
        for req_emp in ("LeftElbow", "RightElbow", "LeftWrist", "RightWrist"):
            assert bpy.data.objects.get(req_emp) is not None, f"Missing target empty: {req_emp}"

        arm_obj = bpy.data.objects[res["armature"]]
        for slot in ("left_upper_arm", "right_upper_arm", "left_lower_arm", "right_lower_arm"):
            bname = res["mapped_bones"][slot]
            c_types = [c.type for c in arm_obj.pose.bones[bname].constraints]
            assert "DAMPED_TRACK" in c_types, f"Expected DAMPED_TRACK on {bname}, got {c_types}"

        arm_down_packet = {
            "joints": {
                **{k: list(v) for k, v in REST_JOINTS.items()},
                "left_elbow": [-0.22, 0.04, 1.00],
                "right_elbow": [0.22, 0.04, 1.00],
                "left_wrist": [-0.24, 0.16, 0.78],
                "right_wrist": [0.24, 0.16, 0.78],
            },
            "trackers": {
                k: {"p": list(pos), "q": list(quat), "v": 1}
                for k, (pos, quat) in REST_TRACKERS.items()
                if k not in ("left_elbow", "right_elbow", "left_wrist", "right_wrist")
            },
        }
        apply_packet(arm_down_packet)
        bpy.context.view_layer.update()
        mw = arm_obj.matrix_world
        for slot, tgt_name in (
            ("left_upper_arm", "LeftElbow"),
            ("right_upper_arm", "RightElbow"),
            ("left_lower_arm", "LeftWrist"),
            ("right_lower_arm", "RightWrist"),
        ):
            pb = arm_obj.pose.bones[res["mapped_bones"][slot]]
            b_head = mw @ pb.head
            b_tail = mw @ pb.tail
            t_pos = bpy.data.objects[tgt_name].matrix_world.translation
            bone_dir = (b_tail - b_head).normalized()
            tgt_dir = (t_pos - b_head).normalized()
            err_deg = math.degrees(bone_dir.angle(tgt_dir))
            assert err_deg < 5.0, f"Arm bone {pb.name} missed {tgt_name} by {err_deg:.2f} deg"
        print("[test-import] Arm-down joint tracking OK (all 4 arm bones < 5 deg)")
        reset_pose()

        # Real standing frame check from stage2_out/live_raw_30s.npz (extracted via workspace python)
        if DEFAULT_REPLAY_NPZ_PATH.is_file() and DEFAULT_ALIGNMENT_PATH.is_file():
            import subprocess
            repo_root = Path(__file__).resolve().parent.parent
            extract_code = (
                "import json, math, numpy as np\n"
                "from tracker_stage2.alignment import WorldAlignment\n"
                "from tracker_stage2.blender_sender import BlenderUDPSender\n"
                "from tracker_stage2.filtering import SkeletonFilter\n"
                "from tracker_stage2.replay import RawStreamReplayer\n"
                "from tracker_stage2.rig import VRChatRigSynthesizer\n"
                "def bend(h, k, a):\n"
                "    v1 = np.asarray(h) - np.asarray(k); v2 = np.asarray(a) - np.asarray(k)\n"
                "    c = float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9), -1.0, 1.0))\n"
                "    return 180.0 - math.degrees(math.acos(c))\n"
                "rep = RawStreamReplayer('stage2_out/live_raw_30s.npz')\n"
                "al, _ = WorldAlignment.load('tpose_alignment.json')\n"
                "flt = SkeletonFilter(preset='balanced', bone_lengths_m=al.bone_lengths_m)\n"
                "rig = VRChatRigSynthesizer(preset='balanced')\n"
                "snd = BlenderUDPSender()\n"
                "best = None\n"
                "for idx, fr in enumerate(rep):\n"
                "    if idx >= 90: break\n"
                "    u = al.cv_to_unity(fr.points_3d_cv_mm)\n"
                "    f = flt.update(u, fr.valid, fr.ts)\n"
                "    poses = rig.synthesize(f.points_3d_m, f.valid, fr.ts, profile='8pt', include_head=True)\n"
                "    pkt = snd.build_packet(fr.ts, f.points_3d_m, f.valid, poses, frame_id=idx)\n"
                "    j, t = pkt['joints'], pkt['trackers']\n"
                "    if idx >= 15 and all(k in t for k in ('waist','left_foot','right_foot')) and all(k in j for k in ('left_hip','left_knee','left_ankle','right_hip','right_knee','right_ankle')):\n"
                "        lb = bend(j['left_hip'], j['left_knee'], j['left_ankle'])\n"
                "        rb = bend(j['right_hip'], j['right_knee'], j['right_ankle'])\n"
                "        if best is None or (lb+rb) < best[0]:\n"
                "            best = (lb+rb, idx, lb, rb, pkt)\n"
                "snd.close()\n"
                "print(json.dumps({'idx': best[1], 'lb': best[2], 'rb': best[3], 'pkt': best[4]}))\n"
            )
            raw_json = subprocess.check_output(
                ["python", "-c", extract_code],
                cwd=str(repo_root),
                text=True,
            )
            extracted = json.loads(raw_json.strip().splitlines()[-1])
            best_idx = int(extracted["idx"])
            best_bends = (float(extracted["lb"]), float(extracted["rb"]))
            best_pkt = extracted["pkt"]

            apply_packet(best_pkt)
            bpy.context.view_layer.update()
            wz_in = best_pkt["trackers"]["waist"]["p"][2]
            lfz_in = best_pkt["trackers"]["left_foot"]["p"][2]
            rfz_in = best_pkt["trackers"]["right_foot"]["p"][2]
            span_in = wz_in - 0.5 * (lfz_in + rfz_in)

            hips_z = float((mw @ arm_obj.pose.bones[res["mapped_bones"]["hips"]].head).z)
            lfoot_z = float((mw @ arm_obj.pose.bones[res["mapped_bones"]["left_foot"]].head).z)

            def _arm_bend_deg(up_slot: str, lo_slot: str) -> float:
                up_pb = arm_obj.pose.bones[res["mapped_bones"][up_slot]]
                lo_pb = arm_obj.pose.bones[res["mapped_bones"][lo_slot]]
                ph = mw @ up_pb.head
                pk = mw @ lo_pb.head
                pa = mw @ lo_pb.tail
                return 180.0 - math.degrees((ph - pk).normalized().angle((pa - pk).normalized()))

            shib_lb = _arm_bend_deg("left_upper_leg", "left_lower_leg")
            shib_rb = _arm_bend_deg("right_upper_leg", "right_lower_leg")
            print(
                f"[test-import] Live standing frame #{best_idx}: "
                f"in_waist_z={wz_in:.4f}, in_lfoot_z={lfz_in:.4f}, in_rfoot_z={rfz_in:.4f}, in_leg_span={span_in:.4f} | "
                f"mannequin_bend=(L={best_bends[0]:.2f}deg, R={best_bends[1]:.2f}deg) | "
                f"char_hips_z={hips_z:.4f}, char_lfoot_z={lfoot_z:.4f}, "
                f"char_bend=(L={shib_lb:.2f}deg, R={shib_rb:.2f}deg)"
            )
            assert abs(shib_lb - best_bends[0]) <= 10.0, f"Left knee crouch mismatch: {shib_lb:.2f} vs {best_bends[0]:.2f}"
            assert abs(shib_rb - best_bends[1]) <= 10.0, f"Right knee crouch mismatch: {shib_rb:.2f} vs {best_bends[1]:.2f}"
            reset_pose()

    _run_synthetic_armature_bind_test()
    print("[test-import] ALL CHECKS PASSED")


if __name__ == "__main__":
    cli_args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--test-import" in cli_args:
        model_arg = None
        if "--model" in cli_args:
            idx = cli_args.index("--model")
            if idx + 1 < len(cli_args):
                model_arg = cli_args[idx + 1]
        run_test_import(model_override=model_arg)
    else:
        try:
            unregister()
        except Exception:
            pass
        register()
        build_mannequin()
        scene = bpy.context.scene
        if scene is not None and scene.vrct_auto_load_character:
            candidate = discover_model_path()
            if candidate and glb_has_skins(Path(candidate)):
                res = import_and_bind_character(
                    candidate,
                    auto_scale=bool(scene.vrct_auto_scale),
                    target_height_m=float(scene.vrct_target_height_m),
                )
                scene.vrct_character_status = res["status"]
