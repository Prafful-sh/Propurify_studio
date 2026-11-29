"""
Blender 4.5 (EEVEE Next) 3D Molecular & Hardware Cutaway Animation Generator
============================================================================
Renders a slow, lecture-paced 80.0-second 6-act GFP purification walkthrough
at 1280x720, 24 fps (1,920 frames) in a dark obsidian engineering studio with
burnt-copper CAD cutaways, brushed steel FPLC hardware, glowing emerald GFP,
shallow Depth of Field, subtle Fog-Glow bloom, and procedural dark grid deck:

  Act 1 (frames    1.. 264, 11.0 s): Overexpression in E. coli
  Act 2 (frames  265.. 576, 13.0 s): Ultrasonic Lysis & Centrifuge Clarification
  Act 3 (frames  577.. 912, 14.0 s): Ni-NTA Affinity Capture (IMAC)
  Act 4 (frames  913..1296, 16.0 s): TEV Tag Cleavage & Q-Sepharose Anion Exchange
  Act 5 (frames 1297..1728, 18.0 s): Size-Exclusion Chromatography (Superdex 75 • GFP)
  Act 6 (frames 1729..1920,  8.0 s): Pure Monodisperse GFP Collection Vial

Outputs rendered PNG frames + exact right-half 2D screen-space label anchor
coordinates (`anchors.json`) for Pillow dark-glass HUD compositing.
"""

import argparse
import json
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view


TOTAL_FRAMES = 1920  # 80.0 seconds @ 24 fps
ACT_RANGES = {
    1: (1, 264),
    2: (265, 576),
    3: (577, 912),
    4: (913, 1296),
    5: (1297, 1728),
    6: (1729, 1920),
}

# Hero column/assembly center on right side of frame (pixels x ~ 620..1200)
HERO_X = 1.45
CAM_TARGET_X = -0.30


def hex_to_linear(hex_color: str, alpha: float = 1.0):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (_lin(r), _lin(g), _lin(b), alpha)


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def set_smooth(mesh) -> None:
    n = len(mesh.polygons)
    if n > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * n)


def make_material(
    name: str,
    hex_color: str,
    roughness: float = 0.28,
    metallic: float = 0.0,
    alpha: float = 1.0,
    subsurface: float = 0.0,
    coat: float = 0.0,
    emission_hex: str = None,
    emission_strength: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.46,
    blended: bool = False,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED" if blended else "DITHERED"
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = hex_to_linear(hex_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Alpha"].default_value = alpha
    bsdf.inputs["IOR"].default_value = ior
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.08
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if emission_hex and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = hex_to_linear(emission_hex, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_grid_floor_material():
    """Procedural satin porcelain-sage lab deck with subtle etched architectural gridlines."""
    mat = bpy.data.materials.new(name="PorcelainSageGridFloor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.05
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    wx = nt.nodes.new("ShaderNodeTexWave")
    wx.wave_type = "BANDS"
    wx.bands_direction = "X"
    wx.wave_profile = "SAW"
    wx.inputs["Scale"].default_value = 1.65
    wx.inputs["Distortion"].default_value = 0.0
    wx.inputs["Detail"].default_value = 0.0
    nt.links.new(tc.outputs["Object"], wx.inputs["Vector"])

    wy = nt.nodes.new("ShaderNodeTexWave")
    wy.wave_type = "BANDS"
    wy.bands_direction = "Y"
    wy.wave_profile = "SAW"
    wy.inputs["Scale"].default_value = 1.65
    wy.inputs["Distortion"].default_value = 0.0
    wy.inputs["Detail"].default_value = 0.0
    nt.links.new(tc.outputs["Object"], wy.inputs["Vector"])

    gx = nt.nodes.new("ShaderNodeMath")
    gx.operation = "GREATER_THAN"
    gx.inputs[1].default_value = 0.955
    nt.links.new(wx.outputs["Fac"], gx.inputs[0])

    gy = nt.nodes.new("ShaderNodeMath")
    gy.operation = "GREATER_THAN"
    gy.inputs[1].default_value = 0.955
    nt.links.new(wy.outputs["Fac"], gy.inputs[0])

    gmax = nt.nodes.new("ShaderNodeMath")
    gmax.operation = "MAXIMUM"
    nt.links.new(gx.outputs["Value"], gmax.inputs[0])
    nt.links.new(gy.outputs["Value"], gmax.inputs[1])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = hex_to_linear("#ECF2F1", 1.0)
    mix.inputs[7].default_value = hex_to_linear("#C8D8D4", 1.0)
    nt.links.new(gmax.outputs["Value"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_mesh_object(name: str, bm: bmesh.types.BMesh, material, collection, smooth: bool = True):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    if material is not None:
        obj.data.materials.append(material)
    collection.objects.link(obj)
    return obj


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_studio_scene(samples: int = 5):
    clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    if hasattr(scene.eevee, "taa_samples"):
        scene.eevee.taa_samples = samples
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False

    # Color management for bright architectural studio contrast
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    # Subtle Fog-Glow bloom in Blender 4.5 Compositor (high threshold so bright studio stays crisp)
    scene.use_nodes = True
    c_tree = scene.node_tree
    c_tree.nodes.clear()
    rl = c_tree.nodes.new("CompositorNodeRLayers")
    glare = c_tree.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    for sock_name, val in (("Threshold", 1.65), ("Strength", 0.16), ("Size", 0.55)):
        if sock_name in glare.inputs:
            glare.inputs[sock_name].default_value = val
    comp = c_tree.nodes.new("CompositorNodeComposite")
    c_tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
    c_tree.links.new(glare.outputs["Image"], comp.inputs["Image"])

    # Clean alabaster-sage architectural studio sky
    world = bpy.data.worlds.new("BotanicalLabWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = hex_to_linear("#E8F0EE", 1.0)
        bg.inputs["Strength"].default_value = 0.85

    # Procedural satin porcelain-sage lab deck
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(studio_col)

    floor_mat = make_grid_floor_material()
    bm_fl = bmesh.new()
    bmesh.ops.create_grid(bm_fl, x_segments=8, y_segments=8, size=24.0)
    fl = create_mesh_object("LabBenchFloor", bm_fl, floor_mat, studio_col, smooth=False)
    fl.location = (0.0, 2.0, -2.42)

    # Daylight Studio Lighting + Sky-Teal Rim + Subtle GFP Accent Point Light
    def _add_area(name, loc, target_pt, energy, size, hex_c):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = hex_to_linear(hex_c)[:3]
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        direction = Vector(target_pt) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        studio_col.objects.link(lobj)
        return lobj

    _add_area("KeyLight", (-3.8, -5.8, 6.8), (HERO_X, 0.0, 0.0), energy=420.0, size=5.2, hex_c="#FFFFFF")
    _add_area("SkyTealRimLight", (5.4, 3.8, 3.6), (HERO_X, 0.0, 0.0), energy=190.0, size=4.2, hex_c="#BAE6FD")
    _add_area("WarmFillLight", (5.2, -5.2, -0.8), (HERO_X, 0.0, 0.0), energy=95.0, size=5.5, hex_c="#FFFBEB")

    gfp_ldata = bpy.data.lights.new(name="GFPEmitLight", type="POINT")
    gfp_ldata.energy = 0.0
    gfp_ldata.shadow_soft_size = 0.55
    gfp_ldata.color = hex_to_linear("#16C45B")[:3]
    gfp_light = bpy.data.objects.new("GFPEmitLight", gfp_ldata)
    gfp_light.location = (HERO_X, -0.4, 0.0)
    studio_col.objects.link(gfp_light)

    # Camera aiming at CAM_TARGET_X while separate DOF focus tracks hero assembly
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    cam_obj.location = (0.0, -8.5, 0.25)
    studio_col.objects.link(cam_obj)
    scene.camera = cam_obj

    target_empty = bpy.data.objects.new("CameraTarget", None)
    target_empty.location = (CAM_TARGET_X, 0.0, 0.0)
    studio_col.objects.link(target_empty)

    dof_focus = bpy.data.objects.new("DofFocus", None)
    dof_focus.location = (HERO_X, 0.0, 0.0)
    studio_col.objects.link(dof_focus)

    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = dof_focus
    cam_data.dof.aperture_fstop = 4.2

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target_empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # Bespoke ProPurify Botanical-Teal, Champagne-Brass & Satin-Silver materials palette
    mats = {
        "cell_outer": make_material("CellOuter", "#0F766E", roughness=0.22, metallic=0.05, alpha=0.26, coat=0.45, blended=True),
        "cutaway_copper": make_material("CutawayBrass", "#C98A2E", roughness=0.30, metallic=0.65, emission_hex="#C98A2E", emission_strength=0.05),
        "cutaway_shard": make_material("CutawayShard", "#155E75", roughness=0.34, metallic=0.10),
        "plasmid": make_material("PlasmidSky", "#0284C7", roughness=0.20, emission_hex="#38BDF8", emission_strength=1.9),
        "target_core": make_material(
            "GFPBarrel", "#0EA855", roughness=0.16, subsurface=0.16, coat=0.55,
            emission_hex="#16C45B", emission_strength=0.65,
        ),
        "gfp_chrom": make_material("GFPChromophore", "#22FF88", roughness=0.10, emission_hex="#22FF88", emission_strength=2.5),
        "his_tag": make_material("HisTagGold", "#E08E1B", roughness=0.26, metallic=0.35, emission_hex="#F59E0B", emission_strength=0.12),
        "hcp": make_material("HostProtein", "#64748B", roughness=0.48, metallic=0.04),
        "debris": make_material("DebrisPellet", "#3F3B37", roughness=0.86, metallic=0.0),
        "tev": make_material("TEVProtease", "#4F46E5", roughness=0.22, coat=0.45, emission_hex="#4338CA", emission_strength=0.18),
        "glass": make_material("BorosilicateGlass", "#D4F0F7", roughness=0.06, alpha=0.20, coat=0.95, transmission=0.35, ior=1.47, blended=True),
        "steel_jacket": make_material("SatinTealJacket", "#1B3B48", roughness=0.28, metallic=0.55),
        "metal_silver": make_material("BrushedAluminum", "#CBD5E1", roughness=0.24, metallic=0.82),
        "metal_dark": make_material("AnodizedTeal", "#0F4C5C", roughness=0.30, metallic=0.62),
        "orings": make_material("NitrileORing", "#1E293B", roughness=0.62, metallic=0.0),
        "detector_housing": make_material("DetectorBody", "#0F4C5C", roughness=0.28, metallic=0.60),
        "detector_beam": make_material("UVDetectorBeam", "#0EA5E9", roughness=0.10, emission_hex="#0EA5E9", emission_strength=2.4),
        "ni_bead": make_material("NiBead", "#22B8CF", roughness=0.20, alpha=0.58, coat=0.40, blended=True),
        "ni_dot": make_material("NiIonDot", "#0F4C5C", roughness=0.18, metallic=0.72),
        "imidazole": make_material("Imidazole", "#EA580C", roughness=0.22, coat=0.3, emission_hex="#EA580C", emission_strength=0.65),
        "q_bead": make_material("QResinBead", "#3B82F6", roughness=0.22, alpha=0.58, coat=0.38, blended=True),
        "nacl": make_material("SaltIon", "#0284C7", roughness=0.14, coat=0.5, emission_hex="#38BDF8", emission_strength=0.55),
        "sec_bead": make_material("PorousSECBead", "#7C93A6", roughness=0.38, alpha=0.56, coat=0.25, blended=True),
        "sec_agg": make_material("SECAggregate", "#DC2626", roughness=0.26, coat=0.35, emission_hex="#DC2626", emission_strength=0.22),
        "sec_dimer": make_material("SECDimer", "#D97706", roughness=0.24, coat=0.38, emission_hex="#D97706", emission_strength=0.20),
        "gfp_buffer": make_material("GFPLysateGreen", "#10B981", roughness=0.10, alpha=0.28, emission_hex="#10B981", emission_strength=0.45, blended=True),
        "gfp_band": make_material("GFPBandGlow", "#10B981", roughness=0.10, alpha=0.32, emission_hex="#16C45B", emission_strength=0.65, blended=True),
        "pure_buffer": make_material("PureGFPVialGreen", "#10B981", roughness=0.08, alpha=0.30, emission_hex="#10B981", emission_strength=0.50, blended=True),
        "lysis_wave": make_material("LysisWave", "#0284C7", roughness=0.16, alpha=0.58, emission_hex="#38BDF8", emission_strength=2.0, blended=True),
        "led_cyan": make_material("LedTeal", "#0D9488", roughness=0.15, emission_hex="#14B8A6", emission_strength=2.2),
        "led_green": make_material("LedEmerald", "#10B981", roughness=0.15, emission_hex="#10B981", emission_strength=2.2),
        "lab_rack": make_material("BgLabRack", "#DCE5E4", roughness=0.45, metallic=0.18),
        "lab_bottle": make_material("BgBottle", "#C5D6D4", roughness=0.25, alpha=0.45, blended=True),
    }
    return scene, cam_obj, target_empty, dof_focus, gfp_light, mats


def _build_gfp_barrel_mesh(name: str, radius: float = 0.21, length: float = 0.34):
    """Creates a fluted 11-rib emerald GFP beta-barrel + bright internal chromophore core."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    ribs = 11
    rings = 7
    ring_verts = []
    for r_idx in range(rings):
        z = -0.5 * length + (r_idx / (rings - 1)) * length
        t_z = r_idx / (rings - 1)
        bulge = 0.80 + 0.20 * math.sin(t_z * math.pi)
        row = []
        for s_idx in range(ribs * 2):
            ang = 2.0 * math.pi * s_idx / (ribs * 2)
            flute = 1.0 + 0.11 * math.cos(ribs * ang)
            rr = radius * bulge * flute
            row.append(bm.verts.new((rr * math.cos(ang), rr * math.sin(ang), z)))
        ring_verts.append(row)

    for r_idx in range(rings - 1):
        n_v = len(ring_verts[0])
        for s_idx in range(n_v):
            s_next = (s_idx + 1) % n_v
            bm.faces.new((ring_verts[r_idx][s_idx], ring_verts[r_idx][s_next], ring_verts[r_idx + 1][s_next], ring_verts[r_idx + 1][s_idx]))

    top_c = bm.verts.new((0.0, 0.0, 0.54 * length))
    bot_c = bm.verts.new((0.0, 0.0, -0.54 * length))
    n_v = len(ring_verts[0])
    for s_idx in range(n_v):
        s_next = (s_idx + 1) % n_v
        bm.faces.new((ring_verts[0][s_next], ring_verts[0][s_idx], bot_c))
        bm.faces.new((ring_verts[-1][s_idx], ring_verts[-1][s_next], top_c))

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_chromophore_mesh(name: str, radius: float = 0.085):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_his_tag_mesh(name: str):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    for i in range(6):
        cx = 0.24 + i * 0.058
        cy = 0.03 * math.sin(i * 1.1)
        cz = 0.03 * math.cos(i * 0.9)
        m = Matrix.Translation((cx, cy, cz))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.042, matrix=m)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_hcp_mesh(name: str):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.145, matrix=Matrix.Translation((0.08, 0.0, 0.0)))
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.115, matrix=Matrix.Translation((-0.10, 0.05, 0.03)))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_tev_mesh(name: str):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.29, matrix=Matrix.Translation((0.0, 0.0, 0.16)) @ Matrix.Diagonal((1.15, 0.90, 0.72, 1.0)))
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.29, matrix=Matrix.Translation((0.0, 0.0, -0.16)) @ Matrix.Diagonal((1.15, 0.90, 0.72, 1.0)))
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=18, radius1=0.18, radius2=0.18, depth=0.32, matrix=Matrix.Translation((0.20, 0.0, 0.0)))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_porous_sec_bead(name: str, radius: float = 0.34, seed: int = 1):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius)
    rng = random.Random(seed)
    pores = []
    for _ in range(10):
        v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))).normalized()
        pores.append(v)
    for vert in bm.verts:
        n = vert.co.normalized()
        indent = 0.0
        for p in pores:
            d = n.dot(p)
            if d > 0.80:
                indent = max(indent, (d - 0.80) / 0.20)
        vert.co = n * (radius * (1.0 - 0.44 * indent))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_aggregate_mesh(name: str):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    offsets = [
        (0.0, 0.0, 0.0), (0.20, 0.09, 0.05), (-0.19, 0.06, -0.07),
        (0.06, -0.18, 0.08), (-0.08, 0.14, 0.16), (0.12, -0.06, -0.17),
        (-0.14, -0.11, 0.05),
    ]
    for ox, oy, oz in offsets:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.145, matrix=Matrix.Translation((ox, oy, oz)))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_dimer_mesh(name: str):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.155, matrix=Matrix.Translation((-0.12, 0.0, 0.0)))
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.155, matrix=Matrix.Translation((0.12, 0.0, 0.0)))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_ring_mesh(name: str, major_r: float = 0.10, minor_r: float = 0.03):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    segs = 8
    tube_segs = 8
    verts_rings = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        cx, cy = major_r * math.cos(ang), major_r * math.sin(ang)
        ring = []
        for j in range(tube_segs):
            ta = 2.0 * math.pi * j / tube_segs
            vx = (major_r + minor_r * math.cos(ta)) * math.cos(ang)
            vy = (major_r + minor_r * math.cos(ta)) * math.sin(ang)
            vz = minor_r * math.sin(ta)
            ring.append(bm.verts.new((vx, vy, vz)))
        verts_rings.append(ring)
    for i in range(segs):
        i2 = (i + 1) % segs
        for j in range(tube_segs):
            j2 = (j + 1) % tube_segs
            bm.faces.new((verts_rings[i][j], verts_rings[i2][j], verts_rings[i2][j2], verts_rings[i][j2]))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def _build_capsule_cutaway(name: str, radius: float, half_len: float, wall_thick: float = 0.08):
    """Builds a hollow half-cutaway E. coli envelope + burnt-copper cutaway rim strips."""
    bm_shell = bmesh.new()
    bm_rim = bmesh.new()
    u_steps = 28
    # Arc on back/top/bottom leaving front (-Y) open as cutaway window
    v_angles = [math.radians(a) for a in range(-45, 226, 15)]  # 19 points
    # Full profile along capsule U
    prof = []
    for iu in range(u_steps + 1):
        s = iu / u_steps
        x = lerp(-half_len - radius, half_len + radius, s)
        if x < -half_len:
            dx = (x + half_len) / radius
            r = radius * math.sqrt(max(0.0, 1.0 - dx * dx))
        elif x > half_len:
            dx = (x - half_len) / radius
            r = radius * math.sqrt(max(0.0, 1.0 - dx * dx))
        else:
            r = radius
        prof.append((x, max(0.02, r)))

    outer_grid = []
    inner_grid = []
    for x, r in prof:
        o_row, i_row = [], []
        ri = max(0.01, r - wall_thick)
        for va in v_angles:
            ca, sa = math.cos(va), math.sin(va)
            o_row.append(bm_shell.verts.new((x, r * ca, r * sa)))
            i_row.append(bm_shell.verts.new((x, ri * ca, ri * sa)))
        outer_grid.append(o_row)
        inner_grid.append(i_row)

    for iu in range(len(prof) - 1):
        for iv in range(len(v_angles) - 1):
            bm_shell.faces.new((outer_grid[iu][iv], outer_grid[iu + 1][iv], outer_grid[iu + 1][iv + 1], outer_grid[iu][iv + 1]))
            bm_shell.faces.new((inner_grid[iu][iv + 1], inner_grid[iu + 1][iv + 1], inner_grid[iu + 1][iv], inner_grid[iu][iv]))

    # Copper cutaway rim strips along the two sliced seam edges (iv=0 and iv=-1)
    for edge_idx in (0, -1):
        pts_o, pts_i = [], []
        for x, r in prof:
            va = v_angles[edge_idx]
            ca, sa = math.cos(va), math.sin(va)
            ri = max(0.01, r - wall_thick)
            pts_o.append(bm_rim.verts.new((x, r * ca, r * sa)))
            pts_i.append(bm_rim.verts.new((x, ri * ca, ri * sa)))
        for iu in range(len(prof) - 1):
            bm_rim.faces.new((pts_o[iu], pts_o[iu + 1], pts_i[iu + 1], pts_i[iu]))

    return bm_shell, bm_rim


def _build_fplc_column(col, mats, prefix: str, center_x: float, inner_r: float = 1.02, height: float = 3.85):
    """Builds precision cutaway FPLC hardware column + burnt-copper jacket + UV-280 optical detector."""
    # Inner translucent borosilicate glass cylinder
    bm_g = bmesh.new()
    bmesh.ops.create_cone(bm_g, cap_ends=False, cap_tris=False, segments=48, radius1=inner_r, radius2=inner_r, depth=height)
    glass = create_mesh_object(f"{prefix}_Glass", bm_g, mats["glass"], col, smooth=True)
    glass.location = (center_x, 0.0, 0.08)

    # Half-sectioned metallic outer jacket (back arc: angles -35..215 deg) + copper cutaway rim caps
    outer_r = inner_r + 0.09
    mid_r = inner_r + 0.025
    z0, z1 = 0.08 - 0.45 * height, 0.08 + 0.45 * height
    angs = [math.radians(a) for a in range(-30, 211, 15)]

    bm_jk = bmesh.new()
    v_bo, v_to, v_bi, v_ti = [], [], [], []
    for a in angs:
        ca, sa = math.cos(a), math.sin(a)
        v_bo.append(bm_jk.verts.new((center_x + outer_r * ca, outer_r * sa, z0)))
        v_to.append(bm_jk.verts.new((center_x + outer_r * ca, outer_r * sa, z1)))
        v_bi.append(bm_jk.verts.new((center_x + mid_r * ca, mid_r * sa, z0)))
        v_ti.append(bm_jk.verts.new((center_x + mid_r * ca, mid_r * sa, z1)))
    for i in range(len(angs) - 1):
        bm_jk.faces.new((v_bo[i], v_bo[i + 1], v_to[i + 1], v_to[i]))
        bm_jk.faces.new((v_bi[i + 1], v_bi[i], v_ti[i], v_ti[i + 1]))
        bm_jk.faces.new((v_to[i], v_to[i + 1], v_ti[i + 1], v_ti[i]))
        bm_jk.faces.new((v_bi[i], v_bi[i + 1], v_bo[i + 1], v_bo[i]))
    create_mesh_object(f"{prefix}_SteelJacket", bm_jk, mats["steel_jacket"], col, smooth=True)

    # Burnt-copper cutaway wall caps along the two open vertical section planes
    bm_cop = bmesh.new()
    for a in (angs[0], angs[-1]):
        ca, sa = math.cos(a), math.sin(a)
        p0 = bm_cop.verts.new((center_x + mid_r * ca, mid_r * sa, z0))
        p1 = bm_cop.verts.new((center_x + outer_r * ca, outer_r * sa, z0))
        p2 = bm_cop.verts.new((center_x + outer_r * ca, outer_r * sa, z1))
        p3 = bm_cop.verts.new((center_x + mid_r * ca, mid_r * sa, z1))
        bm_cop.faces.new((p0, p1, p2, p3))
    create_mesh_object(f"{prefix}_CopperCutaway", bm_cop, mats["cutaway_copper"], col, smooth=False)

    # Knurled aluminum top/bottom end fittings + nitrile O-rings + PEEK tubing
    for label, z_cap, z_ring, z_port, z_pipe in (
        ("Top", 0.08 + 0.5 * height + 0.08, 0.08 + 0.5 * height - 0.02, 0.08 + 0.5 * height + 0.25, 0.08 + 0.5 * height + 0.48),
        ("Bot", 0.08 - 0.5 * height - 0.08, 0.08 - 0.5 * height + 0.02, 0.08 - 0.5 * height - 0.25, 0.08 - 0.5 * height - 0.34),
    ):
        bm_c = bmesh.new()
        bmesh.ops.create_cone(bm_c, cap_ends=True, cap_tris=False, segments=48, radius1=outer_r + 0.08, radius2=outer_r + 0.08, depth=0.22)
        cap = create_mesh_object(f"{prefix}_{label}Cap", bm_c, mats["metal_silver"], col, smooth=True)
        cap.location = (center_x, 0.0, z_cap)

        bm_o = bmesh.new()
        bmesh.ops.create_cone(bm_o, cap_ends=True, cap_tris=False, segments=48, radius1=inner_r + 0.05, radius2=inner_r + 0.05, depth=0.055)
        orng = create_mesh_object(f"{prefix}_{label}ORing", bm_o, mats["orings"], col, smooth=True)
        orng.location = (center_x, 0.0, z_ring)

        bm_p = bmesh.new()
        bmesh.ops.create_cone(bm_p, cap_ends=True, cap_tris=False, segments=24, radius1=0.14, radius2=0.11, depth=0.18)
        prt = create_mesh_object(f"{prefix}_{label}Port", bm_p, mats["metal_dark"], col, smooth=True)
        prt.location = (center_x, 0.0, z_port)

        bm_t = bmesh.new()
        bmesh.ops.create_cone(bm_t, cap_ends=True, cap_tris=False, segments=16, radius1=0.048, radius2=0.048, depth=0.38)
        tb = create_mesh_object(f"{prefix}_{label}Tube", bm_t, mats["metal_silver"], col, smooth=True)
        tb.location = (center_x, 0.0, z_pipe)

    # UV-280 Optical Detector Cell below outlet fitting
    det_z = 0.08 - 0.5 * height - 0.44
    bm_det = bmesh.new()
    bmesh.ops.create_cube(bm_det, size=1.0, matrix=Matrix.Diagonal((0.76, 0.42, 0.24, 1.0)))
    det = create_mesh_object(f"{prefix}_UVDetector", bm_det, mats["detector_housing"], col, smooth=False)
    det.location = (center_x, 0.0, det_z)

    bm_beam = bmesh.new()
    bmesh.ops.create_cone(bm_beam, cap_ends=True, cap_tris=False, segments=16, radius1=0.045, radius2=0.045, depth=0.80, matrix=Euler((0.0, math.pi / 2, 0.0), "XYZ").to_matrix().to_4x4())
    beam = create_mesh_object(f"{prefix}_UVBeam", bm_beam, mats["detector_beam"], col, smooth=True)
    beam.location = (center_x, -0.18, det_z)
    return glass, beam


def _build_bg_lab_context(scene, mats):
    """Persistent softly blurred FPLC instrument deck behind hero subjects."""
    bg_col = bpy.data.collections.new("BgLabDeck")
    scene.collection.children.link(bg_col)

    # Instrument cabinet cleanly framed behind right-half hero column (soft DOF)
    bm_cab = bmesh.new()
    bmesh.ops.create_cube(bm_cab, size=1.0, matrix=Matrix.Diagonal((2.0, 1.4, 3.1, 1.0)))
    cab = create_mesh_object("Bg_FPLCRack", bm_cab, mats["lab_rack"], bg_col, smooth=False)
    cab.location = (2.85, 4.2, -0.85)

    for idx, (lx, lz, lmat) in enumerate(((2.25, 0.25, "led_cyan"), (2.43, 0.25, "led_green"), (2.61, 0.25, "led_cyan"))):
        bm_l = bmesh.new()
        bmesh.ops.create_cube(bm_l, size=0.09)
        led = create_mesh_object(f"Bg_LED_{idx}", bm_l, mats[lmat], bg_col, smooth=False)
        led.location = (lx, 3.49, lz)

    # Two frosted buffer bottles flanking behind hero column
    for idx, (bx, br, bh) in enumerate(((0.45, 0.44, 1.55), (3.65, 0.40, 1.35))):
        bm_b = bmesh.new()
        bmesh.ops.create_cone(bm_b, cap_ends=True, cap_tris=False, segments=32, radius1=br, radius2=br, depth=bh)
        bot = create_mesh_object(f"Bg_Bottle_{idx}", bm_b, mats["lab_bottle"], bg_col, smooth=True)
        bot.location = (bx, 3.7, -2.40 + 0.5 * bh)

        bm_cap = bmesh.new()
        bmesh.ops.create_cone(bm_cap, cap_ends=True, cap_tris=False, segments=28, radius1=br * 0.52, radius2=br * 0.52, depth=0.22)
        bcap = create_mesh_object(f"Bg_BottleCap_{idx}", bm_cap, mats["metal_silver"], bg_col, smooth=True)
        bcap.location = (bx, 3.7, -2.40 + bh + 0.11)
    return bg_col


def build_all_acts(scene, mats):
    """Builds all 6 molecular + CAD hardware acts up front cleanly."""
    acts = {}
    _build_bg_lab_context(scene, mats)

    meshes = {
        "gfp_barrel": _build_gfp_barrel_mesh("SharedGFPBarrel"),
        "gfp_chrom": _build_chromophore_mesh("SharedGFPChrom"),
        "his_tag": _build_his_tag_mesh("SharedHisTag"),
        "hcp": _build_hcp_mesh("SharedHCP"),
        "tev": _build_tev_mesh("SharedTEV"),
        "sec_agg": _build_aggregate_mesh("SharedSECAgg"),
        "sec_dimer": _build_dimer_mesh("SharedSECDimer"),
        "imid": _build_ring_mesh("SharedImidazole"),
        "sec_beads": [_build_porous_sec_bead(f"SharedSECBead_{k}", seed=300 + k) for k in range(6)],
    }

    def _inst(col, name: str, mesh_key: str, mat_key: str, loc=(0, 0, 0), scale=1.0, rot=(0, 0, 0)):
        obj = bpy.data.objects.new(name, meshes[mesh_key])
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        obj.location = loc
        obj.scale = (scale, scale, scale)
        obj.rotation_euler = Euler(rot, "XYZ")
        col.objects.link(obj)
        return obj

    def _spawn_gfp_unit(col, name: str, loc=(0, 0, 0), scale=1.0, with_tag: bool = False):
        """Creates glowing emerald GFP barrel + internal chromophore core (+ optional 6xHis tag)."""
        root = bpy.data.objects.new(name + "_Root", None)
        root.location = loc
        root.scale = (scale, scale, scale)
        col.objects.link(root)

        barrel = bpy.data.objects.new(name + "_Barrel", meshes["gfp_barrel"])
        if len(barrel.data.materials) == 0:
            barrel.data.materials.append(mats["target_core"])
        barrel.parent = root
        col.objects.link(barrel)

        chrom = bpy.data.objects.new(name + "_Chrom", meshes["gfp_chrom"])
        if len(chrom.data.materials) == 0:
            chrom.data.materials.append(mats["gfp_chrom"])
        chrom.parent = root
        col.objects.link(chrom)

        if with_tag:
            tag = bpy.data.objects.new(name + "_Tag", meshes["his_tag"])
            if len(tag.data.materials) == 0:
                tag.data.materials.append(mats["his_tag"])
            tag.parent = root
            col.objects.link(tag)
        return root

    # Ensure shared base meshes hold expected single-material slots
    meshes["gfp_barrel"].materials.append(mats["target_core"])
    meshes["gfp_chrom"].materials.append(mats["gfp_chrom"])
    meshes["his_tag"].materials.append(mats["his_tag"])
    meshes["hcp"].materials.append(mats["hcp"])
    meshes["tev"].materials.append(mats["tev"])
    meshes["sec_agg"].materials.append(mats["sec_agg"])
    meshes["sec_dimer"].materials.append(mats["sec_dimer"])
    meshes["imid"].materials.append(mats["imidazole"])

    # ------------------------------------------------------------------
    # ACT 1: Overexpression in E. coli cutaway capsule on right (HERO_X)
    # ------------------------------------------------------------------
    c1 = bpy.data.collections.new("Act1_Overexpression")
    scene.collection.children.link(c1)

    bm_sh, bm_rm = _build_capsule_cutaway("Act1_Cell", radius=1.22, half_len=1.05, wall_thick=0.075)
    c1_shell = create_mesh_object("Act1_CellShell", bm_sh, mats["cell_outer"], c1, smooth=True)
    c1_shell.location = (HERO_X, 0.0, 0.0)
    c1_rim = create_mesh_object("Act1_CellCopperRim", bm_rm, mats["cutaway_copper"], c1, smooth=False)
    c1_rim.location = (HERO_X, 0.0, 0.0)

    bm_pl = bmesh.new()
    segs_p = 36
    pr_maj, pr_min = 0.42, 0.055
    vr_p = []
    for i in range(segs_p):
        a = 2.0 * math.pi * i / segs_p
        ring = []
        for j in range(10):
            ta = 2.0 * math.pi * j / 10
            ring.append(bm_pl.verts.new((
                (pr_maj + pr_min * math.cos(ta)) * math.cos(a),
                (pr_maj + pr_min * math.cos(ta)) * math.sin(a),
                pr_min * math.sin(ta) + 0.05 * math.sin(2.0 * a),
            )))
        vr_p.append(ring)
    for i in range(segs_p):
        i2 = (i + 1) % segs_p
        for j in range(10):
            j2 = (j + 1) % 10
            bm_pl.faces.new((vr_p[i][j], vr_p[i2][j], vr_p[i2][j2], vr_p[i][j2]))
    pl_obj = create_mesh_object("Act1_Plasmid", bm_pl, mats["plasmid"], c1, smooth=True)
    pl_obj.location = (HERO_X - 0.85, -0.05, 0.25)
    pl_obj.rotation_euler = Euler((0.68, 0.22, 0.25), "XYZ")

    rng1 = random.Random(101)
    act1_hcps = []
    for idx in range(16):
        rx = rng1.uniform(-1.15, 1.30)
        theta = rng1.uniform(0, 6.28)
        rr = rng1.uniform(0.20, 0.76)
        base = Vector((HERO_X + rx, rr * math.cos(theta), rr * math.sin(theta)))
        ho = _inst(c1, f"Act1_HCP_{idx}", "hcp", "hcp", loc=base, scale=0.88)
        act1_hcps.append({"obj": ho, "base": base, "phase": rng1.uniform(0, 6.28)})

    act1_targets = []
    for idx in range(18):
        dest = Vector((
            HERO_X + rng1.uniform(-0.30, 1.35),
            rng1.uniform(-0.56, 0.48),
            rng1.uniform(-0.56, 0.56),
        ))
        src = Vector((HERO_X - 0.80, rng1.uniform(-0.15, 0.15), 0.22 + rng1.uniform(-0.14, 0.14)))
        tg = _spawn_gfp_unit(c1, f"Act1_Target_{idx}", loc=src, scale=0.88, with_tag=True)
        act1_targets.append({
            "obj": tg, "src": src, "dest": dest,
            "appear_t": 0.06 + idx * 0.038,
            "rot_base": Vector((rng1.uniform(0, 3), rng1.uniform(0, 3), rng1.uniform(0, 3))),
        })

    acts[1] = {"col": c1, "plasmid": pl_obj, "hcps": act1_hcps, "targets": act1_targets}

    # ------------------------------------------------------------------
    # ACT 2: Ultrasonic Probe Lysis (2A) -> Cutaway Centrifuge Tube (2B)
    # ------------------------------------------------------------------
    c2 = bpy.data.collections.new("Act2_LysisCentrifuge")
    scene.collection.children.link(c2)
    rng2 = random.Random(202)

    # Sonicator probe horn descending into lysis cluster
    bm_probe = bmesh.new()
    bmesh.ops.create_cone(bm_probe, cap_ends=True, cap_tris=False, segments=32, radius1=0.14, radius2=0.34, depth=1.65)
    probe = create_mesh_object("Act2_SonicProbe", bm_probe, mats["metal_silver"], c2, smooth=True)
    probe.location = (HERO_X, 0.0, 2.30)

    act2_shards = []
    for idx in range(22):
        ang = rng2.uniform(0, 6.28)
        xx = rng2.uniform(-1.25, 1.25)
        rr = 1.10
        base = Vector((HERO_X + xx, rr * math.cos(ang), rr * math.sin(ang)))
        bm_s = bmesh.new()
        bmesh.ops.create_cube(bm_s, size=0.36, matrix=Matrix.Diagonal((1.4, 0.22, 0.9, 1.0)))
        so = create_mesh_object(f"Act2_Shard_{idx}", bm_s, mats["cutaway_shard"], c2, smooth=False)
        so.location = base
        direction = (base - Vector((HERO_X, 0.0, 0.0))).normalized() + Vector((rng2.uniform(-0.2, 0.2), 0, rng2.uniform(-0.2, 0.2)))
        act2_shards.append({"obj": so, "base": base, "dir": direction.normalized(), "rot": Vector((rng2.uniform(-2, 2), rng2.uniform(-2, 2), rng2.uniform(-2, 2)))})

    act2_waves = []
    for k in range(3):
        bm_w = bmesh.new()
        segs_w = 32
        vr_w = []
        for i in range(segs_w):
            a = 2.0 * math.pi * i / segs_w
            ring = []
            for j in range(8):
                ta = 2.0 * math.pi * j / 8
                ring.append(bm_w.verts.new(((0.62 + 0.03 * math.cos(ta)) * math.cos(a), 0.03 * math.sin(ta), (0.62 + 0.03 * math.cos(ta)) * math.sin(a))))
            vr_w.append(ring)
        for i in range(segs_w):
            i2 = (i + 1) % segs_w
            for j in range(8):
                j2 = (j + 1) % 8
                bm_w.faces.new((vr_w[i][j], vr_w[i2][j], vr_w[i2][j2], vr_w[i][j2]))
        wo = create_mesh_object(f"Act2_Wave_{k}", bm_w, mats["lysis_wave"], c2, smooth=True)
        wo.location = (HERO_X, -0.05, 0.20)
        act2_waves.append(wo)

    # Centrifuge tube + cutaway gunmetal rotor sleeve with burnt-copper cutaway rim
    bm_tube = bmesh.new()
    bmesh.ops.create_cone(bm_tube, cap_ends=False, cap_tris=False, segments=48, radius1=1.02, radius2=1.02, depth=2.30, matrix=Matrix.Translation((0, 0, 0.62)))
    bmesh.ops.create_cone(bm_tube, cap_ends=True, cap_tris=False, segments=48, radius1=0.14, radius2=1.02, depth=1.35, matrix=Matrix.Translation((0, 0, -1.20)))
    tube_obj = create_mesh_object("Act2_CentrifugeTube", bm_tube, mats["glass"], c2, smooth=True)
    tube_obj.location = (HERO_X, 0.0, 0.0)

    bm_rotor = bmesh.new()
    angs_r = [math.radians(a) for a in range(-25, 206, 15)]
    r_in, r_out, zr0, zr1 = 1.04, 1.18, -0.45, 1.55
    vr_bo, vr_to, vr_bi, vr_ti = [], [], [], []
    for a in angs_r:
        ca, sa = math.cos(a), math.sin(a)
        vr_bo.append(bm_rotor.verts.new((HERO_X + r_out * ca, r_out * sa, zr0)))
        vr_to.append(bm_rotor.verts.new((HERO_X + r_out * ca, r_out * sa, zr1)))
        vr_bi.append(bm_rotor.verts.new((HERO_X + r_in * ca, r_in * sa, zr0)))
        vr_ti.append(bm_rotor.verts.new((HERO_X + r_in * ca, r_in * sa, zr1)))
    for i in range(len(angs_r) - 1):
        bm_rotor.faces.new((vr_bo[i], vr_bo[i + 1], vr_to[i + 1], vr_to[i]))
        bm_rotor.faces.new((vr_bi[i + 1], vr_bi[i], vr_ti[i], vr_ti[i + 1]))
        bm_rotor.faces.new((vr_to[i], vr_to[i + 1], vr_ti[i + 1], vr_ti[i]))
        bm_rotor.faces.new((vr_bi[i], vr_bi[i + 1], vr_bo[i + 1], vr_bo[i]))
    rotor_obj = create_mesh_object("Act2_RotorSleeve", bm_rotor, mats["steel_jacket"], c2, smooth=True)

    bm_rcop = bmesh.new()
    for a in (angs_r[0], angs_r[-1]):
        ca, sa = math.cos(a), math.sin(a)
        bm_rcop.faces.new((
            bm_rcop.verts.new((HERO_X + r_in * ca, r_in * sa, zr0)),
            bm_rcop.verts.new((HERO_X + r_out * ca, r_out * sa, zr0)),
            bm_rcop.verts.new((HERO_X + r_out * ca, r_out * sa, zr1)),
            bm_rcop.verts.new((HERO_X + r_in * ca, r_in * sa, zr1)),
        ))
    rcop_obj = create_mesh_object("Act2_RotorCopperRim", bm_rcop, mats["cutaway_copper"], c2, smooth=False)

    bm_sup = bmesh.new()
    bmesh.ops.create_cone(bm_sup, cap_ends=True, cap_tris=False, segments=48, radius1=0.96, radius2=0.96, depth=1.95)
    sup_obj = create_mesh_object("Act2_Supernatant", bm_sup, mats["gfp_buffer"], c2, smooth=True)
    sup_obj.location = (HERO_X, 0.0, 0.48)

    bm_pel = bmesh.new()
    bmesh.ops.create_cone(bm_pel, cap_ends=True, cap_tris=False, segments=36, radius1=0.14, radius2=0.48, depth=0.60)
    pel_mound = create_mesh_object("Act2_PelletMound", bm_pel, mats["debris"], c2, smooth=True)
    pel_mound.location = (HERO_X, 0.0, -1.52)

    act2_targets, act2_hcps, act2_debris = [], [], []
    for idx in range(16):
        l_pos = Vector((HERO_X + rng2.uniform(-1.25, 1.25), rng2.uniform(-0.75, 0.65), rng2.uniform(-0.65, 0.85)))
        c_pos = Vector((HERO_X + rng2.uniform(-0.68, 0.68), rng2.uniform(-0.55, 0.55), rng2.uniform(-0.20, 1.15)))
        tg = _spawn_gfp_unit(c2, f"Act2_Target_{idx}", loc=l_pos, scale=0.84, with_tag=True)
        act2_targets.append({"obj": tg, "lysis": l_pos, "cent": c_pos, "phase": rng2.uniform(0, 6.28)})

    for idx in range(14):
        l_pos = Vector((HERO_X + rng2.uniform(-1.35, 1.35), rng2.uniform(-0.70, 0.65), rng2.uniform(-0.75, 0.80)))
        c_pos = Vector((HERO_X + rng2.uniform(-0.65, 0.65), rng2.uniform(-0.55, 0.55), rng2.uniform(-0.25, 1.10)))
        ho = _inst(c2, f"Act2_HCP_{idx}", "hcp", "hcp", loc=l_pos, scale=0.84)
        act2_hcps.append({"obj": ho, "lysis": l_pos, "cent": c_pos})

    for idx in range(18):
        l_pos = Vector((HERO_X + rng2.uniform(-1.25, 1.25), rng2.uniform(-0.55, 0.55), rng2.uniform(-0.70, 0.65)))
        p_pos = Vector((HERO_X + rng2.uniform(-0.26, 0.26), rng2.uniform(-0.22, 0.22), rng2.uniform(-1.62, -1.16)))
        bm_d = bmesh.new()
        bmesh.ops.create_icosphere(bm_d, subdivisions=1, radius=0.145, matrix=Matrix.Diagonal((1.4, 0.7, 1.0, 1.0)))
        do = create_mesh_object(f"Act2_Debris_{idx}", bm_d, mats["debris"], c2, smooth=False)
        do.location = l_pos
        act2_debris.append({"obj": do, "lysis": l_pos, "pellet": p_pos})

    acts[2] = {
        "col": c2, "probe": probe, "shards": act2_shards, "waves": act2_waves,
        "tube": tube_obj, "rotor": rotor_obj, "rcop": rcop_obj,
        "supernatant": sup_obj, "pellet_mound": pel_mound,
        "targets": act2_targets, "hcps": act2_hcps, "debris": act2_debris,
    }

    # ------------------------------------------------------------------
    # ACT 3: Ni-NTA Affinity Capture Cutaway FPLC Column (HERO_X)
    # ------------------------------------------------------------------
    c3 = bpy.data.collections.new("Act3_IMAC")
    scene.collection.children.link(c3)
    rng3 = random.Random(303)
    _, beam3 = _build_fplc_column(c3, mats, "Act3", center_x=HERO_X)

    ni_bead_centers = [
        (HERO_X - 0.44, -0.10, 1.05), (HERO_X + 0.44, 0.08, 1.00),
        (HERO_X - 0.02, 0.14, 0.50), (HERO_X - 0.46, 0.12, -0.05), (HERO_X + 0.46, -0.08, -0.10),
        (HERO_X + 0.02, -0.14, -0.58), (HERO_X - 0.42, -0.06, -1.08), (HERO_X + 0.42, 0.10, -1.12),
    ]
    ni_dock_sites = []
    for k, (bx, by, bz) in enumerate(ni_bead_centers):
        bm_b = bmesh.new()
        bmesh.ops.create_icosphere(bm_b, subdivisions=3, radius=0.36)
        bd = create_mesh_object(f"Act3_NiBead_{k}", bm_b, mats["ni_bead"], c3, smooth=True)
        bd.location = (bx, by, bz)
        for ox, oy, oz in ((0.35, -0.12, 0.08), (-0.35, -0.10, -0.06), (0.04, -0.34, 0.16)):
            bm_nd = bmesh.new()
            bmesh.ops.create_icosphere(bm_nd, subdivisions=2, radius=0.072)
            nd = create_mesh_object(f"Act3_NiDot_{k}_{ox:.1f}", bm_nd, mats["ni_dot"], c3, smooth=True)
            nd.location = (bx + ox, by + oy, bz + oz)
            ni_dock_sites.append(Vector((bx + ox * 1.38, by + oy * 1.38 - 0.12, bz + oz * 1.15)))

    act3_targets = []
    for idx in range(14):
        dock = ni_dock_sites[idx % len(ni_dock_sites)]
        start = Vector((dock.x + rng3.uniform(-0.18, 0.18), -0.25, 2.05))
        end = Vector((dock.x + rng3.uniform(-0.15, 0.15), -0.20, -2.55))
        tg = _spawn_gfp_unit(c3, f"Act3_Target_{idx}", loc=start, scale=0.78, with_tag=True)
        act3_targets.append({"obj": tg, "start": start, "dock": dock, "end": end, "delay": (idx % 7) * 0.038})

    act3_hcps = []
    for idx in range(14):
        ho = _inst(c3, f"Act3_HCP_{idx}", "hcp", "hcp", loc=(HERO_X, 0.0, 2.2), scale=0.78)
        act3_hcps.append({"obj": ho, "x": HERO_X + rng3.uniform(-0.62, 0.62), "y": rng3.uniform(-0.40, 0.25), "delay": idx * 0.045})

    act3_imid = []
    for idx in range(14):
        dock = ni_dock_sites[idx % len(ni_dock_sites)]
        start = Vector((dock.x + rng3.uniform(-0.22, 0.22), -0.25, 2.15))
        io = _inst(c3, f"Act3_Imid_{idx}", "imid", "imidazole", loc=start, scale=0.95)
        act3_imid.append({"obj": io, "start": start, "dock": dock, "delay": (idx % 6) * 0.040})

    acts[3] = {"col": c3, "targets": act3_targets, "hcps": act3_hcps, "imid": act3_imid, "beam": beam3}

    # ------------------------------------------------------------------
    # ACT 4: TEV Cleavage Macro (4A) -> (+) Q Anion-Exchange Column (4B)
    # ------------------------------------------------------------------
    c4 = bpy.data.collections.new("Act4_TEV_Q_AEX")
    scene.collection.children.link(c4)
    rng4 = random.Random(404)

    c4a_pairs = []
    pair_bases = [
        (HERO_X - 1.10, 0.10, 0.90), (HERO_X + 0.15, -0.08, 0.96), (HERO_X + 1.35, 0.08, 0.80),
        (HERO_X - 0.80, -0.08, -0.82), (HERO_X + 0.45, 0.10, -0.92), (HERO_X + 1.48, -0.06, -0.74),
    ]
    for idx, base in enumerate(pair_bases):
        core = _spawn_gfp_unit(c4, f"Act4A_Core_{idx}", loc=base, scale=1.08, with_tag=False)
        tag = _inst(c4, f"Act4A_Tag_{idx}", "his_tag", "his_tag", loc=base, scale=1.08)
        tev = _inst(c4, f"Act4A_TEV_{idx}", "tev", "tev", loc=(base[0] + 0.85, base[1] - 0.25, base[2] + 0.22), scale=0.94)
        c4a_pairs.append({"core": core, "tag": tag, "tev": tev, "base": Vector(base), "delay": idx * 0.045})

    c4b_col = bpy.data.collections.new("Act4B_Q_AEX")
    c4.children.link(c4b_col)
    _, beam4 = _build_fplc_column(c4b_col, mats, "Act4B", center_x=HERO_X)
    q_centers = [
        (HERO_X - 0.44, -0.06, 1.02), (HERO_X + 0.44, 0.08, 0.98), (HERO_X, 0.12, 0.48),
        (HERO_X - 0.46, 0.08, -0.05), (HERO_X + 0.46, -0.08, -0.10), (HERO_X, -0.10, -0.60),
        (HERO_X - 0.42, -0.06, -1.08), (HERO_X + 0.42, 0.10, -1.12),
    ]
    q_docks = []
    for k, (bx, by, bz) in enumerate(q_centers):
        bm_q = bmesh.new()
        bmesh.ops.create_icosphere(bm_q, subdivisions=3, radius=0.35)
        qo = create_mesh_object(f"Act4B_QBead_{k}", bm_q, mats["q_bead"], c4b_col, smooth=True)
        qo.location = (bx, by, bz)
        q_docks.append(Vector((bx + 0.28, by - 0.24, bz + 0.10)))
        q_docks.append(Vector((bx - 0.28, by - 0.22, bz - 0.10)))

    c4b_targets = []
    for idx in range(14):
        dock = q_docks[idx % len(q_docks)]
        start = Vector((dock.x + rng4.uniform(-0.15, 0.15), -0.22, 2.05))
        end = Vector((dock.x + rng4.uniform(-0.14, 0.14), -0.18, -2.55))
        tg = _spawn_gfp_unit(c4b_col, f"Act4B_Core_{idx}", loc=start, scale=0.80, with_tag=False)
        c4b_targets.append({"obj": tg, "start": start, "dock": dock, "end": end})

    c4b_salts = []
    for idx in range(26):
        bm_na = bmesh.new()
        bmesh.ops.create_cube(bm_na, size=0.115)
        so = create_mesh_object(f"Act4B_Salt_{idx}", bm_na, mats["nacl"], c4b_col, smooth=False)
        c4b_salts.append({
            "obj": so, "x": HERO_X + rng4.uniform(-0.74, 0.74), "y": rng4.uniform(-0.45, 0.15),
            "z0": 2.0 + rng4.uniform(0.0, 0.7), "z1": -2.4 - rng4.uniform(0.0, 0.5),
            "phase": rng4.uniform(0, 6.28),
        })

    acts[4] = {"col": c4, "c4a_pairs": c4a_pairs, "c4b_col": c4b_col, "c4b_targets": c4b_targets, "c4b_salts": c4b_salts, "beam": beam4}

    # ------------------------------------------------------------------
    # ACT 5: Size-Exclusion Chromatography (Superdex 75 • GFP Showpiece)
    # ------------------------------------------------------------------
    c5 = bpy.data.collections.new("Act5_SEC_GFP")
    scene.collection.children.link(c5)
    rng5 = random.Random(505)
    _, beam5 = _build_fplc_column(c5, mats, "Act5", center_x=HERO_X)

    sec_bead_locs = [
        (HERO_X - 0.50, 0.04, 1.15), (HERO_X + 0.50, -0.06, 1.10),
        (HERO_X + 0.02, 0.08, 0.65), (HERO_X - 0.52, -0.08, 0.15),
        (HERO_X + 0.52, 0.06, 0.08), (HERO_X - 0.02, -0.05, -0.45),
        (HERO_X - 0.48, 0.05, -1.00), (HERO_X + 0.48, -0.05, -1.05),
    ]
    for k, loc in enumerate(sec_bead_locs):
        bo = bpy.data.objects.new(f"Act5_SECBead_{k}", meshes["sec_beads"][k % len(meshes["sec_beads"])])
        if len(bo.data.materials) == 0:
            bo.data.materials.append(mats["sec_bead"])
        bo.location = loc
        bo.rotation_euler = Euler((k * 0.8, k * 1.1, k * 0.5), "XYZ")
        c5.objects.link(bo)
    for mb in meshes["sec_beads"]:
        mb.materials.append(mats["sec_bead"])

    bm_gfp_band = bmesh.new()
    bmesh.ops.create_cone(bm_gfp_band, cap_ends=True, cap_tris=False, segments=44, radius1=0.95, radius2=0.95, depth=0.58)
    gfp_band_obj = create_mesh_object("Act5_GFPGreenBand", bm_gfp_band, mats["gfp_band"], c5, smooth=True)
    gfp_band_obj.location = (HERO_X, 0.0, 1.25)

    act5_aggs = [
        {"obj": _inst(c5, f"Act5_Agg_{i}", "sec_agg", "sec_agg", loc=(HERO_X, -0.35, 2.0), scale=0.88),
         "dx": rng5.uniform(-0.34, 0.34), "delay": i * 0.026}
        for i in range(6)
    ]
    act5_dimers = [
        {"obj": _inst(c5, f"Act5_Dimer_{i}", "sec_dimer", "sec_dimer", loc=(HERO_X, -0.15, 2.0), scale=0.84),
         "dx": rng5.uniform(-0.46, 0.46), "dy": rng5.uniform(-0.18, 0.14), "delay": i * 0.024}
        for i in range(8)
    ]
    act5_monomers = [
        {"obj": _spawn_gfp_unit(c5, f"Act5_Mono_{i}", loc=(HERO_X, 0.0, 2.0), scale=0.80, with_tag=False),
         "phase": rng5.uniform(0, 6.28), "delay": i * 0.018}
        for i in range(14)
    ]

    acts[5] = {
        "col": c5, "col_x": HERO_X, "gfp_band": gfp_band_obj, "beam": beam5,
        "aggs": act5_aggs, "dimers": act5_dimers, "monomers": act5_monomers,
    }

    # ------------------------------------------------------------------
    # ACT 6: Precision Pure Monodisperse GFP Stock Vial (HERO_X)
    # ------------------------------------------------------------------
    c6 = bpy.data.collections.new("Act6_PureGFPVial")
    scene.collection.children.link(c6)
    rng6 = random.Random(606)

    bm_vial = bmesh.new()
    bmesh.ops.create_cone(bm_vial, cap_ends=False, cap_tris=False, segments=52, radius1=1.06, radius2=1.06, depth=2.65)
    vo = create_mesh_object("Act6_VialGlass", bm_vial, mats["glass"], c6, smooth=True)
    vo.location = (HERO_X, 0.0, -0.05)

    bm_vbot = bmesh.new()
    bmesh.ops.create_cone(bm_vbot, cap_ends=True, cap_tris=False, segments=52, radius1=1.06, radius2=1.06, depth=0.14)
    vb = create_mesh_object("Act6_VialBase", bm_vbot, mats["metal_silver"], c6, smooth=True)
    vb.location = (HERO_X, 0.0, -1.42)

    bm_liq = bmesh.new()
    bmesh.ops.create_cone(bm_liq, cap_ends=True, cap_tris=False, segments=48, radius1=0.98, radius2=0.98, depth=1.78)
    vl = create_mesh_object("Act6_PureLiquid", bm_liq, mats["pure_buffer"], c6, smooth=True)
    vl.location = (HERO_X, 0.0, -0.45)

    bm_vcap = bmesh.new()
    bmesh.ops.create_cone(bm_vcap, cap_ends=True, cap_tris=False, segments=48, radius1=0.78, radius2=0.78, depth=0.26)
    vc = create_mesh_object("Act6_VialCrimpCap", bm_vcap, mats["metal_silver"], c6, smooth=True)
    vc.location = (HERO_X, 0.0, 1.38)

    bm_vor = bmesh.new()
    bmesh.ops.create_cone(bm_vor, cap_ends=True, cap_tris=False, segments=48, radius1=0.74, radius2=0.74, depth=0.06)
    vor = create_mesh_object("Act6_VialCollar", bm_vor, mats["orings"], c6, smooth=True)
    vor.location = (HERO_X, 0.0, 1.24)

    act6_monomers = []
    for idx in range(20):
        ang = rng6.uniform(0, 6.28)
        rr = rng6.uniform(0.14, 0.72)
        base = Vector((HERO_X + rr * math.cos(ang), rr * math.sin(ang), rng6.uniform(-1.12, 0.22)))
        mo = _spawn_gfp_unit(c6, f"Act6_Pure_{idx}", loc=base, scale=0.88, with_tag=False)
        act6_monomers.append({"obj": mo, "base": base, "phase": rng6.uniform(0, 6.28)})

    acts[6] = {"col": c6, "monomers": act6_monomers, "vial_x": HERO_X}
    return acts


def _set_col_visible(col, visible: bool) -> None:
    col.hide_render = not visible
    col.hide_viewport = not visible


def _project_anchor(scene, cam_obj, pt_world: Vector):
    co = world_to_camera_view(scene, cam_obj, pt_world)
    if co.z <= 0.0:
        return None
    px = int(round(co.x * scene.render.resolution_x))
    py = int(round((1.0 - co.y) * scene.render.resolution_y))
    if px < 530 or px > 1255 or py < 30 or py > 690:
        return None
    return [px, py]


def _set_uv_beam_energy(mats, strength: float):
    bsdf = mats["detector_beam"].node_tree.nodes.get("Principled BSDF")
    if bsdf and "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = strength


def update_scene_for_frame(frame: int, scene, cam_obj, target_empty, dof_focus, gfp_light, mats, acts):
    """Deterministically positions cameras, DOF focus, GFP glow, and animated assemblies."""
    act_id = 6
    for aid, (f0, f1) in ACT_RANGES.items():
        if f0 <= frame <= f1:
            act_id = aid
            break

    f0, f1 = ACT_RANGES[act_id]
    t = (frame - f0) / max(1, (f1 - f0))

    for aid, adata in acts.items():
        _set_col_visible(adata["col"], aid == act_id)

    dof_focus.location = (HERO_X, 0.0, 0.0)
    gfp_light.data.energy = 0.0
    _set_uv_beam_energy(mats, 1.8)
    anchors = {}

    if act_id == 1:
        az = math.radians(-10.0 + 20.0 * ease_in_out(t))
        cam_obj.location = (-0.25 + 4.4 * math.sin(az), -7.6 * math.cos(az), 0.72 + 0.14 * math.sin(t * math.pi))
        target_empty.location = (CAM_TARGET_X, 0.0, -0.02)

        gfp_light.location = (HERO_X + 0.35, -0.45, 0.05)
        gfp_light.data.energy = 18.0 * ease_in_out(min(1.0, t / 0.75))

        pl = acts[1]["plasmid"]
        pl.rotation_euler = Euler((0.68, 0.22 + 0.30 * t, 0.25 + 1.2 * t), "XYZ")
        for h in acts[1]["hcps"]:
            ph = h["phase"] + t * 3.8
            h["obj"].location = h["base"] + Vector((0.05 * math.sin(ph), 0.04 * math.cos(ph), 0.04 * math.sin(ph * 1.2)))
            h["obj"].rotation_euler = Euler((ph * 0.18, ph * 0.25, 0.0), "XYZ")

        t_synth = min(1.0, t / 0.84)
        for tg in acts[1]["targets"]:
            if t_synth < tg["appear_t"]:
                tg["obj"].hide_render = True
            else:
                tg["obj"].hide_render = False
                u = ease_out(min(1.0, (t_synth - tg["appear_t"]) / 0.26))
                drift = Vector((0.03 * math.sin(t * 4.5 + tg["rot_base"].x), 0.03 * math.cos(t * 4.0), 0.03 * math.sin(t * 4.2)))
                tg["obj"].location = tg["src"].lerp(tg["dest"], u) + drift
                sc = 0.28 + 0.60 * min(1.0, u * 1.35)
                tg["obj"].scale = (sc, sc, sc)
                tg["obj"].rotation_euler = Euler((tg["rot_base"].x + t * 0.9, tg["rot_base"].y + t * 0.7, tg["rot_base"].z), "XYZ")

        bpy.context.view_layer.update()
        tgt_anchor = None
        for tg in reversed(acts[1]["targets"]):
            if not tg["obj"].hide_render:
                tgt_anchor = _project_anchor(scene, cam_obj, tg["obj"].location)
                if tgt_anchor:
                    break
        anchors = {
            "plasmid": _project_anchor(scene, cam_obj, Vector((HERO_X - 0.85, -0.35, 0.38))),
            "target": tgt_anchor,
            "hcp": _project_anchor(scene, cam_obj, acts[1]["hcps"][0]["obj"].location),
        }

    elif act_id == 2:
        # 2A (t < 0.46): Ultrasonic probe lysis; 2B (t >= 0.46): Centrifuge clarification
        is_cent = t >= 0.46
        u_lysis = min(1.0, t / 0.38)
        u_cent = max(0.0, (t - 0.46) / 0.54)

        cam_obj.location = (lerp(-0.20, 0.0, ease_in_out(t)), lerp(-8.4, -10.2, ease_in_out(t)), lerp(0.50, 0.18, ease_in_out(t)))
        target_empty.location = (CAM_TARGET_X, 0.0, lerp(0.05, -0.10, ease_in_out(t)))

        acts[2]["probe"].hide_render = is_cent
        if not is_cent:
            probe_z = lerp(2.35, 0.95, ease_out(min(1.0, u_lysis * 1.45)))
            acts[2]["probe"].location = (HERO_X, 0.0, probe_z)

        for s in acts[2]["shards"]:
            s["obj"].hide_render = is_cent
            if not is_cent:
                e_l = ease_out(u_lysis)
                s["obj"].location = s["base"] + s["dir"] * (1.65 * e_l)
                s["obj"].rotation_euler = Euler(s["rot"] * (1.5 * e_l), "XYZ")

        for k, w in enumerate(acts[2]["waves"]):
            w.hide_render = is_cent or (u_lysis > 0.78)
            if not w.hide_render:
                phase_w = (u_lysis * 1.30 - k * 0.16)
                sc_w = max(0.01, 0.30 + phase_w * 2.2)
                w.scale = (sc_w, sc_w, sc_w)

        acts[2]["tube"].hide_render = not is_cent
        acts[2]["rotor"].hide_render = not is_cent
        acts[2]["rcop"].hide_render = not is_cent
        acts[2]["supernatant"].hide_render = not is_cent
        acts[2]["pellet_mound"].hide_render = not is_cent

        gfp_light.location = (HERO_X, -0.5, 0.30)
        gfp_light.data.energy = 24.0 if is_cent else 10.0

        if is_cent:
            pel_sc = max(0.05, min(1.0, u_cent / 0.55))
            acts[2]["pellet_mound"].scale = (pel_sc, pel_sc, pel_sc)

        for tg in acts[2]["targets"]:
            if not is_cent:
                e_l = ease_out(u_lysis)
                tg["obj"].location = tg["lysis"] + (tg["lysis"] - Vector((HERO_X, 0.0, 0.0))) * (0.28 * e_l)
                tg["obj"].rotation_euler = Euler((t * 2.2 + tg["phase"], t * 1.5, 0.0), "XYZ")
            else:
                e_c = ease_in_out(min(1.0, u_cent / 0.74))
                tg["obj"].location = tg["lysis"].lerp(tg["cent"], e_c) + Vector((0, 0, 0.025 * math.sin(u_cent * 4.5 + tg["phase"])))
                tg["obj"].rotation_euler = Euler((u_cent * 1.2 + tg["phase"], u_cent * 0.9, 0.0), "XYZ")

        for h in acts[2]["hcps"]:
            if not is_cent:
                h["obj"].location = h["lysis"] + (h["lysis"] - Vector((HERO_X, 0.0, 0.0))) * (0.24 * ease_out(u_lysis))
            else:
                h["obj"].location = h["lysis"].lerp(h["cent"], ease_in_out(min(1.0, u_cent / 0.74)))

        for d in acts[2]["debris"]:
            if not is_cent:
                d["obj"].location = d["lysis"] + (d["lysis"] - Vector((HERO_X, 0.0, 0.0))) * (0.22 * ease_out(u_lysis))
            else:
                e_pel = ease_in_out(min(1.0, u_cent / 0.72))
                d["obj"].location = d["lysis"].lerp(d["pellet"], e_pel)

        bpy.context.view_layer.update()
        if not is_cent:
            anchors = {
                "lysis_wave": _project_anchor(scene, cam_obj, Vector((HERO_X - 0.15, -0.35, 0.95))),
                "debris": _project_anchor(scene, cam_obj, acts[2]["debris"][0]["obj"].location),
            }
        else:
            anchors = {
                "supernatant": _project_anchor(scene, cam_obj, Vector((HERO_X + 0.45, -0.45, 0.42))),
                "pellet": _project_anchor(scene, cam_obj, Vector((HERO_X + 0.12, -0.25, -1.42))),
            }

    elif act_id == 3:
        # 0.00..0.42 Bind & HCP Wash -> 0.42..0.52 Captured Pause -> 0.52..1.00 Imidazole Elute
        cam_obj.location = (0.22 * math.sin(t * 2.0), -11.0, 0.20 - 0.08 * t)
        target_empty.location = (CAM_TARGET_X, 0.0, -0.08)

        elute_glow = max(0.0, min(1.0, (t - 0.62) / 0.30))
        _set_uv_beam_energy(mats, 2.0 + 4.5 * elute_glow)
        gfp_light.location = (HERO_X, -0.6, lerp(0.4, -1.8, elute_glow))
        gfp_light.data.energy = 16.0

        for tg in acts[3]["targets"]:
            u_bind = ease_in_out(max(0.0, min(1.0, (t - tg["delay"]) / 0.28)))
            if t < 0.54:
                tg["obj"].location = tg["start"].lerp(tg["dock"], u_bind)
                tg["obj"].rotation_euler = Euler((0.0, 0.0, 0.10 * math.sin(t * 5.0)), "XYZ")
            else:
                u_elute = ease_in_out(max(0.0, min(1.0, (t - 0.54 - tg["delay"]) / 0.38)))
                tg["obj"].location = tg["dock"].lerp(tg["end"], u_elute)
                tg["obj"].rotation_euler = Euler((u_elute * 2.0, u_elute * 1.4, 0.0), "XYZ")

        for h in acts[3]["hcps"]:
            uh = max(0.0, min(1.0, (t - h["delay"] * 0.40) / 0.44))
            if uh <= 0.0 or uh >= 1.0:
                h["obj"].hide_render = True
            else:
                h["obj"].hide_render = False
                h["obj"].location = Vector((h["x"] + 0.14 * math.sin(uh * 6.0), h["y"], lerp(1.85, -2.55, uh)))
                h["obj"].rotation_euler = Euler((uh * 3.5, uh * 2.5, 0.0), "XYZ")

        for im in acts[3]["imid"]:
            if t < 0.48:
                im["obj"].hide_render = True
            else:
                im["obj"].hide_render = False
                ui = ease_in_out(max(0.0, min(1.0, (t - 0.48 - im["delay"]) / 0.36)))
                im["obj"].location = im["start"].lerp(im["dock"], ui)
                im["obj"].rotation_euler = Euler((ui * 2.8, ui * 2.0, ui * 3.5), "XYZ")

        bpy.context.view_layer.update()
        ft_loc = Vector((HERO_X + 0.35, -0.25, -1.20))
        for h in acts[3]["hcps"]:
            if not h["obj"].hide_render and -1.55 <= h["obj"].location.z <= 0.40:
                ft_loc = h["obj"].location
                break
        el_loc = Vector((HERO_X + 0.28, -0.25, -1.45))
        for tg in acts[3]["targets"]:
            if -1.95 <= tg["obj"].location.z <= -0.55:
                el_loc = tg["obj"].location
                break
        anchors = {
            "ni_beads": _project_anchor(scene, cam_obj, Vector((HERO_X - 0.44, -0.35, 1.00))),
            "flowthrough": _project_anchor(scene, cam_obj, ft_loc) if t < 0.44 else None,
            "imidazole": _project_anchor(scene, cam_obj, Vector((HERO_X - 0.35, -0.35, 0.85))) if t >= 0.49 else None,
            "eluted_target": _project_anchor(scene, cam_obj, el_loc) if t >= 0.64 else None,
        }

    elif act_id == 4:
        # 4A (t < 0.45): TEV Cleavage Macro; 4B (t >= 0.45): (+) Q AEX Column
        is_cex = t >= 0.45
        u4a = min(1.0, t / 0.45)
        u4b = max(0.0, (t - 0.45) / 0.55)

        for p in acts[4]["c4a_pairs"]:
            p["core"].hide_render = is_cex
            p["tag"].hide_render = is_cex
            p["tev"].hide_render = is_cex
        _set_col_visible(acts[4]["c4b_col"], is_cex)

        if not is_cex:
            cam_obj.location = (0.15 * math.sin(u4a * 1.8), -7.85, 0.22)
            target_empty.location = (CAM_TARGET_X + 0.35, 0.0, 0.05)
            gfp_light.location = (HERO_X + 0.15, -0.8, 0.1)
            gfp_light.data.energy = 24.0

            for p in acts[4]["c4a_pairs"]:
                b = p["base"]
                lu = max(0.0, min(1.0, (u4a - p["delay"]) / 0.62))
                p["core"].location = b + Vector((-0.16 * max(0.0, lu - 0.50), 0.02 * math.sin(u4a * 4.0), 0.0))
                if lu < 0.50:
                    k = ease_in_out(lu / 0.50)
                    p["tev"].location = (b + Vector((0.82, -0.30, 0.22))).lerp(b + Vector((0.20, -0.02, 0.02)), k)
                    p["tag"].location = b
                    p["tag"].rotation_euler = Euler((0, 0, 0), "XYZ")
                else:
                    k = ease_out((lu - 0.50) / 0.50)
                    p["tev"].location = (b + Vector((0.20, -0.02, 0.02))).lerp(b + Vector((0.78, -0.22, 0.28)), k)
                    p["tag"].location = b + Vector((0.50 * k, 0.15 * k, 0.56 * k))
                    p["tag"].rotation_euler = Euler((2.2 * k, 1.5 * k, 3.0 * k), "XYZ")
            bpy.context.view_layer.update()
            anchors = {
                "tev": _project_anchor(scene, cam_obj, acts[4]["c4a_pairs"][1]["tev"].location),
                "cleaved_tag": _project_anchor(scene, cam_obj, acts[4]["c4a_pairs"][1]["tag"].location + Vector((0.20, 0.0, 0.02))),
                "core_protein": _project_anchor(scene, cam_obj, acts[4]["c4a_pairs"][0]["core"].location),
            }
        else:
            cam_obj.location = (0.22 * math.sin(u4b * 1.8), -11.0, 0.18)
            target_empty.location = (CAM_TARGET_X, 0.0, -0.08)
            el4_glow = max(0.0, min(1.0, (u4b - 0.58) / 0.32))
            _set_uv_beam_energy(mats, 2.0 + 4.5 * el4_glow)
            gfp_light.location = (HERO_X, -0.6, lerp(0.5, -1.7, el4_glow))
            gfp_light.data.energy = 16.0

            for idx, tg in enumerate(acts[4]["c4b_targets"]):
                delay = (idx % 5) * 0.026
                if u4b < 0.48:
                    ub = ease_in_out(min(1.0, max(0.0, (u4b - delay) / 0.30)))
                    tg["obj"].location = tg["start"].lerp(tg["dock"], ub)
                else:
                    ue = ease_in_out(min(1.0, max(0.0, (u4b - 0.49 - delay) / 0.40)))
                    tg["obj"].location = tg["dock"].lerp(tg["end"], ue)
                    tg["obj"].rotation_euler = Euler((ue * 1.9, ue * 1.2, 0.0), "XYZ")
            for s in acts[4]["c4b_salts"]:
                if u4b < 0.42:
                    s["obj"].hide_render = True
                else:
                    s["obj"].hide_render = False
                    us = max(0.0, min(1.0, (u4b - 0.42) / 0.54))
                    s["obj"].location = Vector((
                        s["x"] + 0.07 * math.sin(us * 8.0 + s["phase"]),
                        s["y"],
                        lerp(s["z0"], s["z1"], us),
                    ))
                    s["obj"].rotation_euler = Euler((us * 4.5, us * 3.5, 0.0), "XYZ")
            bpy.context.view_layer.update()
            el4_loc = Vector((HERO_X + 0.28, -0.22, -1.30))
            for tg in acts[4]["c4b_targets"]:
                if -1.85 <= tg["obj"].location.z <= -0.55:
                    el4_loc = tg["obj"].location
                    break
            anchors = {
                "sp_resin": _project_anchor(scene, cam_obj, Vector((HERO_X - 0.44, -0.32, 0.96))),
                "nacl": _project_anchor(scene, cam_obj, Vector((HERO_X - 0.35, -0.32, 0.65))) if u4b >= 0.45 else None,
                "eluted_cex": _project_anchor(scene, cam_obj, el4_loc) if u4b >= 0.64 else None,
            }

    elif act_id == 5:
        cam_obj.location = (0.18 * math.sin(t * 1.8), -11.05, 0.18)
        target_empty.location = (CAM_TARGET_X, 0.0, -0.08)
        cx = acts[5]["col_x"]

        # Glowing green GFP monomer solution band slowly partitioning through deep pores
        band_obj = acts[5]["gfp_band"]
        if t < 0.10 or t > 0.94:
            band_obj.hide_render = True
        else:
            band_obj.hide_render = False
            u_band = max(0.0, min(1.0, (t - 0.10) / 0.72))
            band_obj.location = (cx, 0.0, lerp(1.38, -1.48, u_band))
            gfp_light.location = (cx, -0.65, band_obj.location.z)
            gfp_light.data.energy = 26.0

        # UV-280 optical detector pulse synced cleanly to peak crossings (7.8 / 10.1 / 11.7 mL)
        uv_pulse = 1.8 + 2.2 * math.exp(-((t - 0.38) / 0.05) ** 2) + 1.5 * math.exp(-((t - 0.60) / 0.05) ** 2) + 5.5 * math.exp(-((t - 0.84) / 0.07) ** 2)
        _set_uv_beam_energy(mats, uv_pulse)

        # 1) Crimson Aggregates -> bypass pores, exit FIRST (Void 7.8 mL, t ~ 0.06..0.40)
        for ag in acts[5]["aggs"]:
            u = max(0.0, min(1.0, (t - 0.06 - ag["delay"]) / 0.34))
            if u <= 0.0 or u >= 1.0:
                ag["obj"].hide_render = True
            else:
                ag["obj"].hide_render = False
                z = lerp(1.70, -2.30, u)
                x = cx + ag["dx"] * (1.0 - 0.3 * abs(z) / 2.2)
                y = -0.36 + 0.14 * math.sin(u * 4.0)
                ag["obj"].location = (x, y, z)
                ag["obj"].rotation_euler = Euler((u * 1.8, u * 1.3, 0.0), "XYZ")

        # 2) Amber Dimers -> partial pores, exit SECOND (10.1 mL, t ~ 0.14..0.64)
        for dm in acts[5]["dimers"]:
            u = max(0.0, min(1.0, (t - 0.14 - dm["delay"]) / 0.50))
            if u <= 0.0 or u >= 1.0:
                dm["obj"].hide_render = True
            else:
                dm["obj"].hide_render = False
                z = lerp(1.70, -2.30, u)
                x = cx + dm["dx"] + 0.18 * math.sin(u * 7.0)
                y = -0.15 + dm["dy"] + 0.12 * math.cos(u * 5.5)
                dm["obj"].location = (x, y, z)
                dm["obj"].rotation_euler = Euler((u * 3.0, u * 2.2, 0.0), "XYZ")

        # 3) Glowing emerald GFP Monomers -> deep bead pores, exit PURE LAST (11.7 mL, t ~ 0.18..0.88)
        for mn in acts[5]["monomers"]:
            u = max(0.0, min(1.0, (t - 0.18 - mn["delay"]) / 0.70))
            if u <= 0.0 or u >= 1.0:
                mn["obj"].hide_render = True
            else:
                mn["obj"].hide_render = False
                z = lerp(1.70, -2.30, u)
                weave = 0.42 * math.sin(u * 13.0 + mn["phase"]) * (1.0 if -1.55 < z < 1.45 else 0.25)
                x = cx + weave
                y = -0.02 + 0.28 * math.cos(u * 10.5 + mn["phase"]) * (1.0 if -1.55 < z < 1.45 else 0.3)
                mn["obj"].location = (x, y, z)
                mn["obj"].rotation_euler = Euler((u * 5.0, u * 4.0, 0.0), "XYZ")

        bpy.context.view_layer.update()
        agg_anchor = None
        for ag in acts[5]["aggs"]:
            if not ag["obj"].hide_render and -1.85 <= ag["obj"].location.z <= 1.25:
                agg_anchor = _project_anchor(scene, cam_obj, ag["obj"].location)
                break
        dim_anchor = None
        if 0.34 <= t <= 0.62:
            for dm in acts[5]["dimers"]:
                if not dm["obj"].hide_render and -1.75 <= dm["obj"].location.z <= 0.70:
                    dim_anchor = _project_anchor(scene, cam_obj, dm["obj"].location)
                    break
        mon_anchor = None
        if t >= 0.44:
            for mn in acts[5]["monomers"]:
                if not mn["obj"].hide_render and -1.85 <= mn["obj"].location.z <= 0.65:
                    mon_anchor = _project_anchor(scene, cam_obj, mn["obj"].location)
                    break
        anchors = {
            "porous_beads": _project_anchor(scene, cam_obj, Vector((cx + 0.50, -0.25, 1.10))),
            "aggregates": agg_anchor,
            "dimers": dim_anchor,
            "monomers": mon_anchor,
            "uv_detector": _project_anchor(scene, cam_obj, Vector((cx + 0.38, -0.22, -2.28))),
        }

    elif act_id == 6:
        az = math.radians(-8.0 + 16.0 * ease_in_out(t))
        cam_obj.location = (0.60 * math.sin(az), -8.95, 0.22)
        target_empty.location = (CAM_TARGET_X, 0.0, -0.06)

        gfp_light.location = (HERO_X, -0.55, -0.20)
        gfp_light.data.energy = 28.0

        for mn in acts[6]["monomers"]:
            ph = mn["phase"] + t * 5.0
            mn["obj"].location = mn["base"] + Vector((0.06 * math.sin(ph), 0.06 * math.cos(ph), 0.05 * math.sin(ph * 1.4)))
            mn["obj"].rotation_euler = Euler((ph * 0.42, ph * 0.32, ph * 0.22), "XYZ")

        bpy.context.view_layer.update()
        anchors = {
            "pure_vial": _project_anchor(scene, cam_obj, Vector((acts[6]["vial_x"], -0.65, 0.52))),
        }

    return act_id, t, anchors


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=["preview", "full"], default="preview")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--frames", default="")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    scene, cam_obj, target_empty, dof_focus, gfp_light, mats = setup_studio_scene(samples=args.samples)
    acts = build_all_acts(scene, mats)

    if args.frames:
        frame_list = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    elif args.mode == "preview":
        # 2 crisp keyframes per act across 1,920-frame timeline (12 frames total)
        frame_list = [70, 235, 345, 525, 675, 855, 1015, 1230, 1440, 1660, 1800, 1895]
    else:
        frame_list = list(range(1, TOTAL_FRAMES + 1))

    anchors_path = os.path.join(args.out_dir, "anchors.json")
    all_anchors = {}
    if os.path.exists(anchors_path):
        try:
            with open(anchors_path, "r", encoding="utf-8") as fh:
                all_anchors = json.load(fh)
        except Exception:
            all_anchors = {}

    for idx, f in enumerate(frame_list):
        act_id, act_t, anc = update_scene_for_frame(f, scene, cam_obj, target_empty, dof_focus, gfp_light, mats, acts)
        all_anchors[str(f)] = {"act": act_id, "t": round(act_t, 4), "anchors": anc}
        out_png = os.path.join(args.out_dir, f"raw_{f:04d}.png")
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        if idx == 0 or (idx + 1) % 60 == 0 or idx + 1 == len(frame_list):
            print(f"[BLENDER] Rendered {idx + 1}/{len(frame_list)} frames (latest frame {f}, act {act_id})")

    with open(anchors_path, "w", encoding="utf-8") as fh:
        json.dump(all_anchors, fh, indent=2)
    print(f"[BLENDER] Finished {len(frame_list)} frames into {args.out_dir}")


if __name__ == "__main__":
    main()
