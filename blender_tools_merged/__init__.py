"""
Blender All-in-One Tools
Merged from 7 tools:
  1. Freestyle Wireframe & Rest on Ground
  2. UV Mesh Creator
  3. Material from UV Seams
  4. Quick Lattice
  5. Pivot Tools (set origin to selection)
  6. Edge Selection Tools (Edge Ring -> Checker Deselect -> Edge Loops, for
     selecting alternating loops around a tube in one click)
  7. UV Smoothing (smooth shading + sharp edges on UV island borders —
     ported from TexTools, GPL-3.0-or-later)
  8. Poly Source header counters + Check Objects (N-gon/Quad/Tris counters in
     the Top Bar / Viewport / Tool Header with click-to-select, plus a
     Check Objects popover with topology diagnostics and Facet Ratio —
     vendored from ilumetric/Poly_Source, GPL-3.0-or-later; extended here with an
     Interior Faces check, Show Hidden and a configurable polygon limit)
  9. Delete Half & Mirror Selected (xoá một nửa mesh theo trục tính từ pivot,
     và mirror phần đang chọn — không chọn gì thì xử lý cả mesh; có HUD +
     phím tắt Alt+X / Shift+Alt+X trong Edit Mode)
 10. Hole Maker (khoan lỗ + countersink tại các đỉnh đang chọn; ý tưởng từ addon
     Hole Maker của Tiemen Blankert, code viết lại trên bmesh)
 11. Add Thread (tạo ren xoắn ốc từ vùng chọn mặt quad hình trụ; ý tưởng từ
     MACHIN3tools, code viết lại)
 12. Geo checks in Check Objects: T-vertices, concave faces, shading artifacts,
     cylinder segment counts and a one-click Full Scan of every bake-risk check
Sub-panel order is customizable in Add-on Preferences.
Compatible with: Blender 5.1+
"""

bl_info = {
    "name": "All-in-One Tools",
    "author": "All-in-One Tools",
    "version": (1, 18, 1),
    "blender": (5, 1, 0),
    "location": "View3D > Sidebar > All-in-One Tools  |  UV Editor > Sidebar > UV Mesh  |  "
                "Object > Transform menu (Pivot Tools)  |  Edit Mode > Edge menu (Edge Selection Tools)  |  "
                "Edit Mode > Mesh menu (Delete Half / Mirror Selected)",
    "description": "Freestyle wireframe rendering, rest-on-ground, UV mesh creation, "
                   "material-from-UV-seams, quick lattice, pivot origin-to-selection, "
                   "edge ring/checker/loop selection tools, delete-half and mirror-selected "
                   "in one add-on",
    "category": "3D View",
}

import bpy
import bmesh
import numpy as np
import os
import random
import colorsys
from collections import defaultdict
from mathutils import Vector
from bpy.props import (
    BoolProperty, EnumProperty, IntProperty, StringProperty,
    FloatProperty, FloatVectorProperty,
)

from . import ps_mesh_check
from .ps_utils import get_addon_prefs as _ps_get_prefs

from . import delete_half_mirror
from . import hole_maker
from . import thread_maker


# ══════════════════════════════════════════════════════════════════════════════
#  Icon registry (UV Mesh Creator)
# ══════════════════════════════════════════════════════════════════════════════

preview_collections = {}

def _get_icon_id():
    pcoll = preview_collections.get("main")
    if pcoll and "uv_mesh_icon" in pcoll:
        return pcoll["uv_mesh_icon"].icon_id
    return 0


def _get_ps_icon_id(key):
    pcoll = preview_collections.get("main")
    if pcoll and key in pcoll:
        return pcoll[key].icon_id
    return 0


def _get_ps_icon_ids(*keys):
    """Look up several Poly Source icon ids from a single pcoll fetch."""
    pcoll = preview_collections.get("main")
    if not pcoll:
        return (0,) * len(keys)
    return tuple(pcoll[k].icon_id if k in pcoll else 0 for k in keys)


# ══════════════════════════════════════════════════════════════════════════════
#  UV Island utilities  (shared by UV Mesh Creator & Material from Seams)
# ══════════════════════════════════════════════════════════════════════════════

def get_uv_islands_from_bm(bm, uv_layer):
    """
    Return a list of face groups, grouped by UV island.
    Uses 3D face selection (BMLoopUV.select was removed in Blender 4.1+).
    """
    selected_faces = [f for f in bm.faces if f.select]
    if not selected_faces:
        return []

    face_to_id = {f: i for i, f in enumerate(selected_faces)}
    parent = list(range(len(selected_faces)))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Cache each face's full vert -> UV map once instead of rebuilding a
    # filtered subset of it for every (edge, adjacent-face) pair below —
    # a face is typically revisited once per edge (3-4x) as either the
    # source face or a neighbor's adjacent face.
    face_uv_cache = {}

    def face_uvs(face):
        cached = face_uv_cache.get(face)
        if cached is None:
            cached = {loop.vert: loop[uv_layer].uv.copy() for loop in face.loops}
            face_uv_cache[face] = cached
        return cached

    EPS = 1e-6
    for face in selected_faces:
        fi = face_to_id[face]
        f_uvs = face_uvs(face)
        for edge in face.edges:
            for adj_face in edge.link_faces:
                if adj_face is face or adj_face not in face_to_id:
                    continue
                a_uvs = face_uvs(adj_face)
                shared = [v for v in edge.verts if v in f_uvs and v in a_uvs]
                if shared and all(
                    (f_uvs[v] - a_uvs[v]).length < EPS for v in shared
                ):
                    union(fi, face_to_id[adj_face])

    groups = defaultdict(list)
    for face in selected_faces:
        groups[find(face_to_id[face])].append(face)
    return list(groups.values())


def get_uv_islands_from_seams(bm):
    """
    Return a list of islands based on seam edges (used for Material from Seams).
    """
    seam_edges = {e for e in bm.edges if e.seam}
    visited = set()
    islands = []

    for start_face in bm.faces:
        if start_face.index in visited:
            continue
        island = []
        stack = [start_face]
        while stack:
            face = stack.pop()
            if face.index in visited:
                continue
            visited.add(face.index)
            island.append(face)
            for edge in face.edges:
                if edge in seam_edges:
                    continue
                for linked in edge.link_faces:
                    if linked.index not in visited:
                        stack.append(linked)
        if island:
            islands.append(island)
    return islands


def select_outline_edges(bm, uv_layer, faces_by_island):
    """Select the outline edges of a UV island (boundary or UV seam)."""
    for edge in bm.edges:
        edge.select = False

    all_selected = {f for faces in faces_by_island for f in faces}
    EPS = 1e-6

    # Same memoization as get_uv_islands_from_bm: a face's full UV map is
    # rebuilt at most once here, even though it's revisited once per edge.
    face_uv_cache = {}

    def face_uvs(face):
        cached = face_uv_cache.get(face)
        if cached is None:
            cached = {loop.vert: loop[uv_layer].uv.copy() for loop in face.loops}
            face_uv_cache[face] = cached
        return cached

    for edge in bm.edges:
        linked = [f for f in edge.link_faces if f in all_selected]
        if len(linked) == 1:
            edge.select = True
        elif len(linked) == 2:
            f1, f2 = linked
            f1_uvs = face_uvs(f1)
            f2_uvs = face_uvs(f2)
            shared = [v for v in edge.verts if v in f1_uvs and v in f2_uvs]
            if shared and not all(
                (f1_uvs[v] - f2_uvs[v]).length < EPS for v in shared
            ):
                edge.select = True


# ══════════════════════════════════════════════════════════════════════════════
#  [1] FREESTYLE WIREFRAME — Operator
# ══════════════════════════════════════════════════════════════════════════════

class OBJECT_OT_freestyle_wireframe(bpy.types.Operator):
    bl_idname      = "object.freestyle_wireframe"
    bl_label       = "Freestyle Wireframe Render"
    bl_description = "Enable Freestyle wireframe using Edge Mark and mark all edges"
    bl_options     = {'REGISTER', 'UNDO'}

    line_thickness: bpy.props.FloatProperty(
        name="Line Thickness",
        description="Thickness of the wireframe lines",
        default=1.0, min=0.1, max=10.0,
    )
    line_color: bpy.props.FloatVectorProperty(
        name="Line Color",
        description="Color of the wireframe lines",
        subtype='COLOR',
        default=(0.0, 0.0, 0.0),
        min=0.0, max=1.0,
    )
    use_gradient: bpy.props.BoolProperty(
        name="Use Gradient",
        description="Enable a gradient color for the wireframe",
        default=False,
    )
    gradient_color_start: bpy.props.FloatVectorProperty(
        name="Start Color",
        subtype='COLOR',
        default=(0.0, 0.0, 0.0),
        min=0.0, max=1.0,
    )
    gradient_color_end: bpy.props.FloatVectorProperty(
        name="End Color",
        subtype='COLOR',
        default=(1.0, 1.0, 1.0),
        min=0.0, max=1.0,
    )

    def execute(self, context):
        scene = context.scene
        scene.render.use_freestyle = True
        context.view_layer.use_freestyle = True

        fs = context.view_layer.freestyle_settings
        lineset = fs.linesets.new(name="WireframeLineSet") if not fs.linesets else fs.linesets[0]

        lineset.select_silhouette = False
        lineset.select_border     = False
        lineset.select_crease     = False
        lineset.select_edge_mark  = True

        linestyle = lineset.linestyle
        linestyle.thickness   = self.line_thickness
        linestyle.use_chaining = True

        if self.use_gradient:
            while linestyle.color_modifiers:
                linestyle.color_modifiers.remove(linestyle.color_modifiers[0])
            color_mod = linestyle.color_modifiers.new(name="GradientColor", type='ALONG_STROKE')
            color_mod.color_ramp.interpolation = 'LINEAR'
            ramp = color_mod.color_ramp
            ramp.elements[0].color = (*self.gradient_color_start, 1.0)
            ramp.elements[1].color = (*self.gradient_color_end,   1.0)
        else:
            linestyle.color = self.line_color

        # mark_freestyle_edge needs edit mode; do it through bmesh instead so the
        # active object / mode / selection of the user are left untouched.
        for obj in context.selected_objects:
            if obj.type != 'MESH':
                continue
            if obj.mode == 'EDIT':
                bm = bmesh.from_edit_mesh(obj.data)
                layer = bm.edges.layers.freestyle.verify()
                for e in bm.edges:
                    e[layer] = True
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            else:
                for e in obj.data.edges:
                    e.use_freestyle_mark = True
                obj.data.update()

        return {'FINISHED'}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "line_thickness")
        layout.prop(self, "use_gradient")
        if self.use_gradient:
            layout.prop(self, "gradient_color_start")
            layout.prop(self, "gradient_color_end")
        else:
            layout.prop(self, "line_color")


# ══════════════════════════════════════════════════════════════════════════════
#  [2] REST ON GROUND — Operator
# ══════════════════════════════════════════════════════════════════════════════

class OBJECT_OT_rest_on_ground(bpy.types.Operator):
    bl_idname      = "object.rest_on_ground"
    bl_label       = "Rest on Ground"
    bl_description = "Drop the selected object(s) onto the Z = 0 plane"
    bl_options     = {'REGISTER', 'UNDO'}

    def execute(self, context):
        for obj in context.selected_objects:
            if obj.type == 'MESH':
                local_coords = [v.co for v in obj.data.vertices]
                min_z = min(
                    (obj.matrix_world @ v for v in local_coords),
                    key=lambda v: v.z
                ).z
                obj.location.z -= min_z
        return {'FINISHED'}


# ══════════════════════════════════════════════════════════════════════════════
#  [3] UV MESH CREATOR — Core logic & Operator
# ══════════════════════════════════════════════════════════════════════════════

def create_uv_mesh(self, context, obj, sk_create=True, bool_scale=True,
                   delete_unselected=True, restore_selected=False):
    """
    Duplicate obj, flatten its geometry according to the UV layout, and return the new object.
    """
    mode = context.active_object.mode
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')

    mesh_obj      = obj.copy()
    mesh_obj.data = obj.data.copy()
    obj.users_collection[0].objects.link(mesh_obj)
    mesh_obj.select_set(state=True, view_layer=None)
    context.view_layer.objects.active = mesh_obj
    obj_name = mesh_obj.name = obj.name + "_UV_Mesh"

    # Shape keys
    if mesh_obj.data.shape_keys:
        if len(mesh_obj.data.shape_keys.key_blocks) > 1:
            for _ in range(len(mesh_obj.data.shape_keys.key_blocks)):
                context.object.active_shape_key_index = 0
                bpy.ops.object.shape_key_remove(all=False)

    if sk_create:
        mesh_obj.shape_key_add(name="model", from_mix=True)
        mesh_obj.shape_key_add(name="uv",    from_mix=True)
        mesh_obj.active_shape_key_index = 1
        context.active_object.active_shape_key.value = 1

    bpy.ops.object.mode_set(mode='EDIT')

    ts       = context.scene.tool_settings
    sel_mode = ts.uv_select_mode
    pre_sync = ts.use_uv_select_sync

    if pre_sync:
        ts.use_uv_select_sync = False
        bpy.ops.uv.select_all(action='SELECT')

    if mode == 'OBJECT':
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.select_all(action='SELECT')

    bpy.ops.uv.select_split()

    bm       = bmesh.from_edit_mesh(mesh_obj.data)
    uv_layer = bm.loops.layers.uv.verify()

    faces_by_island = get_uv_islands_from_bm(bm, uv_layer)

    if not faces_by_island:
        bpy.data.objects.remove(bpy.data.objects[obj_name], do_unlink=True)
        obj.select_set(state=True, view_layer=None)
        context.view_layer.objects.active = obj
        ts.use_uv_select_sync = pre_sync
        bpy.ops.object.mode_set(mode=mode)
        return ({'CANCELLED'}, None, None) if restore_selected else {'CANCELLED'}

    if delete_unselected:
        if mode != 'OBJECT':
            selected_set = {f for faces in faces_by_island for f in faces}
            delete_faces = [f for f in bm.faces if f not in selected_set]
            if delete_faces:
                bmesh.ops.delete(bm, geom=delete_faces, context='FACES')
    else:
        bpy.ops.mesh.select_all(action='DESELECT')
        sel_loops = {loop for faces in faces_by_island
                         for face  in faces
                         for loop  in face.loops}
        for faces in faces_by_island:
            for face in faces:
                for edge in face.edges:
                    if not set(edge.link_loops).issubset(sel_loops):
                        edge.select_set(True)
        bpy.ops.mesh.edge_split(type='EDGE')
        bmesh.update_edit_mesh(mesh_obj.data)
        bpy.ops.mesh.select_all(action='SELECT')

    ts.use_uv_select_sync = True
    select_outline_edges(bm, uv_layer, faces_by_island)
    bpy.ops.mesh.edge_split(type='EDGE')
    bmesh.update_edit_mesh(mesh_obj.data)

    ts.use_uv_select_sync = False
    bpy.ops.mesh.select_all(action='SELECT')
    if pre_sync:
        bpy.ops.uv.select_all(action='SELECT')

    length_view = 0.0
    length_uv   = 0.0
    if bool_scale:
        for faces in faces_by_island:
            for face in faces:
                length_uv  += (face.loops[0].link_loop_next[uv_layer].uv
                               - face.loops[0][uv_layer].uv).length
                length_view += face.loops[0].edge.calc_length()

    for faces in faces_by_island:
        for face in faces:
            for loop in face.loops:
                uv = loop[uv_layer].uv
                loop.vert.co = (uv.x, uv.y, 0.0)

    if bool_scale:
        scale  = (length_view / length_uv) if (length_uv > 0 and length_view > 0) else 1.0
        scaled = set()
        for faces in faces_by_island:
            for face in faces:
                for loop in face.loops:
                    if loop.vert not in scaled:
                        loop.vert.co *= scale
                        scaled.add(loop.vert)

    ts.use_uv_select_sync = pre_sync

    if restore_selected:
        bpy.ops.mesh.select_all(action='DESELECT')
        for faces in faces_by_island:
            for face in faces:
                face.select = True

    bmesh.update_edit_mesh(mesh_obj.data)

    if mode == 'EDIT' and not restore_selected:
        bpy.ops.uv.select_mode(type='VERTEX')
        ts.uv_select_mode = sel_mode
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.mode_set(mode=mode)
    else:
        bpy.ops.object.mode_set(mode=mode)

    if restore_selected:
        return bm, uv_layer, faces_by_island

    bm.free()
    return {'FINISHED'}


class UVMESH_OT_create(bpy.types.Operator):
    bl_idname      = "uv.uvmesh_create"
    bl_label       = "UV Mesh"
    bl_description = "Create a new mesh from the UV of the active object"
    bl_options     = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (
            obj is not None
            and obj.type == 'MESH'
            and bool(obj.data.uv_layers)
        )

    def execute(self, context):
        result = create_uv_mesh(self, context, context.active_object)
        return result if isinstance(result, set) else {'FINISHED'}


# ══════════════════════════════════════════════════════════════════════════════
#  [4] MATERIAL FROM UV SEAMS — PropertyGroup, Operators, helpers
# ══════════════════════════════════════════════════════════════════════════════

def _make_material(name, color_rgba):
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:   # use_nodes is deprecated (always on) in newer Blender
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color_rgba
        bsdf.inputs["Roughness"].default_value  = 0.5
    return mat


def _pick_color(index, total, mode, fixed_color):
    if mode == 'RANDOM':
        return (random.random(), random.random(), random.random(), 1.0)
    elif mode == 'RAINBOW':
        r, g, b = colorsys.hsv_to_rgb(index / max(total, 1), 0.85, 0.95)
        return (r, g, b, 1.0)
    return (*fixed_color, 1.0)


def _create_materials_from_seams(context, settings):
    obj = context.active_object
    if obj is None or obj.type != 'MESH':
        return -1

    mesh      = obj.data
    prev_mode = obj.mode
    if prev_mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    if settings.clear_existing:
        mesh.materials.clear()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    islands = get_uv_islands_from_seams(bm)

    mat_index_by_mat = {m: idx for idx, m in enumerate(mesh.materials)}

    for i, island in enumerate(islands):
        color    = _pick_color(i, len(islands), settings.color_mode, settings.fixed_color)
        mat_name = f"{settings.base_name}_{i + 1:03d}"

        if mat_name in bpy.data.materials and settings.reuse_existing:
            mat = bpy.data.materials[mat_name]
        else:
            mat = _make_material(mat_name, color)

        if mat in mat_index_by_mat:
            mat_index = mat_index_by_mat[mat]
        else:
            mesh.materials.append(mat)
            mat_index = len(mesh.materials) - 1
            mat_index_by_mat[mat] = mat_index

        for face in island:
            face.material_index = mat_index

    bm.to_mesh(mesh)
    bm.free()

    if prev_mode != 'OBJECT':
        bpy.ops.object.mode_set(mode=prev_mode)

    return len(islands)


class UVSEAM_PG_settings(bpy.types.PropertyGroup):
    base_name: bpy.props.StringProperty(
        name="Base Name", default="Island", maxlen=64,
    )
    color_mode: bpy.props.EnumProperty(
        name="Color Mode",
        items=[
            ('RAINBOW', "Rainbow", "Evenly distributed across the HSV color wheel"),
            ('RANDOM',  "Random",  "Fully random color"),
            ('FIXED',   "Fixed",   "A single fixed color"),
        ],
        default='RAINBOW',
    )
    fixed_color: bpy.props.FloatVectorProperty(
        name="Color", subtype='COLOR', size=3,
        min=0.0, max=1.0, default=(0.2, 0.6, 1.0),
    )
    clear_existing: bpy.props.BoolProperty(
        name="Clear Existing Materials", default=True,
    )
    reuse_existing: bpy.props.BoolProperty(
        name="Reuse Materials with the Same Name", default=False,
    )


class UVSEAM_OT_create_materials(bpy.types.Operator):
    bl_idname      = "uvseam.create_materials"
    bl_label       = "Create Materials"
    bl_description = "Create one material for each UV island separated by seams"
    bl_options     = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        count = _create_materials_from_seams(context, context.scene.uvseam_settings)
        if count < 0:
            self.report({'ERROR'}, "No valid mesh found.")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Created {count} materials for {count} UV islands.")
        return {'FINISHED'}


class UVSEAM_OT_clear_materials(bpy.types.Operator):
    bl_idname      = "uvseam.clear_materials"
    bl_label       = "Clear All Materials"
    bl_description = "Remove all material slots from the active object"
    bl_options     = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj   = context.active_object
        count = len(obj.data.materials)
        obj.data.materials.clear()
        self.report({'INFO'}, f"Removed {count} materials.")
        return {'FINISHED'}


class UVSEAM_OT_mark_seams_from_uv(bpy.types.Operator):
    bl_idname      = "uvseam.mark_seams_from_uv"
    bl_label       = "Mark Seams from UV"
    bl_description = "Automatically mark seams from the current UV map (requires Edit Mode)"
    bl_options     = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode == 'EDIT_MESH'

    def execute(self, context):
        bpy.ops.uv.seams_from_islands()
        self.report({'INFO'}, "Seams marked from UV islands.")
        return {'FINISHED'}


class UVSEAM_OT_preview_islands(bpy.types.Operator):
    bl_idname      = "uvseam.preview_islands"
    bl_label       = "Count Islands"
    bl_description = "Count UV islands based on the current seams (does not create materials)"
    bl_options     = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj       = context.active_object
        prev_mode = obj.mode
        if prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        islands = get_uv_islands_from_seams(bm)
        seams   = sum(1 for e in bm.edges if e.seam)
        bm.free()

        if prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=prev_mode)

        self.report({'INFO'}, f"{len(islands)} UV island(s) | {seams} seam edge(s)")
        return {'FINISHED'}


# ══════════════════════════════════════════════════════════════════════════════
#  [5] QUICK LATTICE — utilities & Operators
# ══════════════════════════════════════════════════════════════════════════════
# NOTE: the original lattice tools depended on an external "itools" helper
# module that was not included with the supplied source files. Its four
# functions (get_bmesh / get_mode / get_selected / set_mode) are reimplemented
# below, prefixed "lattice_", based purely on how they were called in the
# original code. If you have the real itools.py, you can drop it back in and
# swap these calls out.

def lattice_get_bmesh():
    """Return the bmesh of the active object while it is in Edit Mode."""
    obj = bpy.context.active_object
    if obj is None or obj.type != 'MESH':
        return None
    return bmesh.from_edit_mesh(obj.data)


def lattice_get_mode():
    """Return the current selection mode: 'VERT', 'EDGE', 'FACE' (Edit Mode) or 'OBJECT'."""
    if bpy.context.mode != 'EDIT_MESH':
        return 'OBJECT'
    select_mode = bpy.context.scene.tool_settings.mesh_select_mode
    if select_mode[0]:
        return 'VERT'
    elif select_mode[1]:
        return 'EDGE'
    elif select_mode[2]:
        return 'FACE'
    return 'OBJECT'


def lattice_get_selected():
    """Return the selected bmesh elements that match the current selection mode."""
    mode = lattice_get_mode()
    if mode == 'OBJECT':
        return []
    bm = lattice_get_bmesh()
    if bm is None:
        return []
    if mode == 'VERT':
        return [v for v in bm.verts if v.select]
    elif mode == 'EDGE':
        return [e for e in bm.edges if e.select]
    elif mode == 'FACE':
        return [f for f in bm.faces if f.select]
    return []


def lattice_set_mode(mode):
    """Switch between 'OBJECT' and 'EDIT' modes."""
    bpy.ops.object.mode_set(mode=mode)


def set_lattice_resolution(resolution):
    bpy.context.object.data.points_u = resolution
    bpy.context.object.data.points_v = resolution
    bpy.context.object.data.points_w = resolution


class MESH_OT_quick_lattice(bpy.types.Operator):
    bl_idname = "mesh.quick_lattice"
    bl_label = "Quick Lattice"
    bl_description = "Setup a Quick Lattice"
    bl_options = {'REGISTER', 'UNDO'}

    def setup_lattice(self, context, selection):
        if selection != []:
            if context.mode == 'OBJECT':
                verts = selection.data.vertices

            elif context.mode == 'EDIT_MESH':
                # NOTE: bm_local must be kept referenced (even though its
                # value itself is never read) for the rest of this method.
                # Without a live reference to the edit-mesh BMesh wrapper,
                # Blender can garbage-collect/invalidate it, which then
                # causes the BMEdge/BMFace elements fetched below via
                # lattice_get_selected() to raise "ReferenceError: BMesh
                # data ... has been removed" when they're used.
                bm_local = lattice_get_bmesh()  # noqa: F841 (kept alive intentionally)
                mode = lattice_get_mode()

                if mode == 'VERT':
                    verts = lattice_get_selected()

                elif mode == 'EDGE':
                    edges = lattice_get_selected()
                    verts = [edge.verts for edge in edges]
                    verts = [vert for vert_pair in verts for vert in vert_pair]
                    verts = list(set(verts))

                elif mode == 'FACE':
                    faces = lattice_get_selected()
                    verts = [face.verts for face in faces]
                    verts = [vert for vert_pair in verts for vert in vert_pair]
                    verts = list(set(verts))

            vert_indexes = [vert.index for vert in verts]
            vert_positions = [(selection.matrix_world @ vert.co)
                              for vert in verts]

            # Build a vertex group, assign the verts, and update the view layer
            lattice_set_mode('OBJECT')

            # Remove the previous vertex group if one already existed
            vg = selection.vertex_groups.get("lattice_group")
            if vg != None:
                selection.vertex_groups.remove(vg)

            vg = selection.vertex_groups.new(name="lattice_group")
            vg.add(vert_indexes, 1.0, 'ADD')
            bpy.context.view_layer.update()
            rotation = Vector()

            # Calculate positions
            minimum = Vector()
            maximum = Vector()

            for axis in range(3):
                poslist = [pos[axis] for pos in vert_positions]
                maximum[axis] = max(poslist)
                minimum[axis] = min(poslist)

            location = (maximum + minimum) / 2
            dimensions = maximum - minimum

            # Make sure no axis is 0, as that caused a bug where the lattice couldn't be moved.
            for axis in range(3):
                if dimensions[axis] == 0:
                    dimensions[axis] = 0.001

            # Add the Lattice
            bpy.ops.object.add(
                type='LATTICE', enter_editmode=False, location=(0, 0, 0))
            lattice = bpy.context.active_object
            lattice.data.use_outside = True
            lattice.name = selection.name + ".Lattice"
            lattice.data.interpolation_type_u = 'KEY_LINEAR'
            lattice.data.interpolation_type_v = 'KEY_LINEAR'
            lattice.data.interpolation_type_w = 'KEY_LINEAR'
            lattice.location = location
            lattice.scale = dimensions
            lattice.rotation_euler = rotation

            bpy.context.view_layer.objects.active = selection
            mod = selection.modifiers.new(name="Lattice", type='LATTICE')
            mod.object = lattice

            # Assign the new vertex group
            mod.vertex_group = "lattice_group"
            bpy.context.view_layer.objects.active = lattice

            # Deselect the object, select the lattice, make it active, and switch to Edit Mode
            bpy.data.objects[selection.name].select_set(False)
            bpy.data.objects[lattice.name].select_set(True)
            bpy.ops.object.editmode_toggle()

    def apply_lattice(self, context, lattice):
        if context.mode == 'EDIT_MESH':
            bpy.ops.object.editmode_toggle()

        obj_name = lattice.name[:-len(".Lattice")]
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            self.report({'WARNING'},
                        f"Original mesh '{obj_name}' not found (it may have been "
                        f"renamed or deleted) — the lattice was left as-is.")
            return

        bpy.data.objects[lattice.name].select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        if "Lattice" not in obj.modifiers:
            self.report({'WARNING'}, "No 'Lattice' modifier found on the mesh — nothing to apply.")
            return

        # Blender 5.x always uses the modern modifier_apply signature
        # (the pre-2.90 apply_as='DATA' fallback no longer applies here)
        bpy.ops.object.modifier_apply(modifier="Lattice")

        # Remove the vertex group
        vg = obj.vertex_groups.get("lattice_group")
        if vg != None:
            obj.vertex_groups.remove(vg)

        # Remove the lattice object itself, now that it has been applied
        obj.select_set(False)
        bpy.data.objects.remove(lattice)
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')

    def get_lattice(self, context, obj):
        lattice = obj.name + ".Lattice"
        if bpy.data.objects.get(lattice) is None:
            return False
        else:
            bpy.data.objects[obj.name].select_set(False)
            bpy.data.objects[lattice].select_set(True)
            context.view_layer.objects.active = bpy.data.objects[lattice]
            bpy.ops.object.editmode_toggle()
            return True

    @classmethod
    def poll(cls, context):
        mode = lattice_get_mode()
        cond_a = mode in ['VERT', 'EDGE', 'FACE'] and len(
            lattice_get_selected()) > 0
        cond_b = mode == 'OBJECT' and len(context.selected_objects) == 1

        if len(context.selected_objects) > 0:
            cond_c = context.selected_objects[0].type == 'LATTICE'

        else:
            cond_c = False

        return cond_a or cond_b or cond_c

    @classmethod
    def description(cls, context, properties):
        obj = context.active_object
        if obj is not None and obj.name.endswith(".Lattice"):
            return "Apply the Lattice modifier to the original mesh and delete this lattice"
        return "Setup a Quick Lattice"

    def execute(self, context):
        selection = bpy.context.active_object
        if selection.name.endswith(".Lattice"):
            self.apply_lattice(context, selection)
        elif self.get_lattice(context, selection):
            pass  # get_lattice() already switched into the lattice's Edit Mode
        else:
            self.setup_lattice(context, selection)
        return{'FINISHED'}


class MESH_OT_lattice_resolution_2x2x2(bpy.types.Operator):
    bl_idname = "mesh.lattice_resolution_2x2x2"
    bl_label = "Lattice Resolution 2x2x2"
    bl_description = "Set Lattice Resolution to 2x2x2"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        set_lattice_resolution(2)
        return{'FINISHED'}


class MESH_OT_lattice_resolution_3x3x3(bpy.types.Operator):
    bl_idname = "mesh.lattice_resolution_3x3x3"
    bl_label = "Lattice Resolution 3x3x3"
    bl_description = "Set Lattice Resolution to 3x3x3"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        set_lattice_resolution(3)
        return{'FINISHED'}


class MESH_OT_lattice_resolution_4x4x4(bpy.types.Operator):
    bl_idname = "mesh.lattice_resolution_4x4x4"
    bl_label = "Lattice Resolution 4x4x4"
    bl_description = "Set Lattice Resolution to 4x4x4"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        set_lattice_resolution(4)
        return{'FINISHED'}


# ══════════════════════════════════════════════════════════════════════════════
#  [6] PIVOT TOOLS — set the object origin to the current selection
#      (ported from the standalone "Pivot Tools" add-on)
# ══════════════════════════════════════════════════════════════════════════════

class PIVOT_OT_origin_to_selection(bpy.types.Operator):
    bl_idname = "pivot.origin_to_selection"
    bl_label = "Set Origin to Selection"
    bl_description = ("Move the object origin to the selected vertex/edge/face — "
                       "equivalent to Shift+S Cursor to Selected, then "
                       "Object > Set Origin > Origin to 3D Cursor")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.mode == 'EDIT_MESH'
                and context.active_object is not None
                and context.active_object.type == 'MESH')

    def execute(self, context):
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        has_selection = any(v.select for v in bm.verts)
        if not has_selection:
            self.report({'WARNING'}, "Select a vertex, edge, or face first")
            return {'CANCELLED'}

        cursor = context.scene.cursor
        old_cursor = cursor.location.copy()
        try:
            bpy.ops.view3d.snap_cursor_to_selected()
            bpy.ops.object.mode_set(mode='OBJECT')
            # only the active object: origin_set otherwise hits every selected object
            with context.temp_override(selected_editable_objects=[obj], selected_objects=[obj]):
                bpy.ops.object.origin_set(type='ORIGIN_CURSOR', center='MEDIAN')
            bpy.ops.object.mode_set(mode='EDIT')
            cursor.location = old_cursor
        except Exception as exc:
            cursor.location = old_cursor
            if context.mode != 'EDIT_MESH':
                bpy.ops.object.mode_set(mode='EDIT')
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}

        return {'FINISHED'}


def pivot_menu_draw(self, context):
    layout = self.layout
    layout.separator(factor=1.0)
    layout.operator("pivot.origin_to_selection", text="Set Origin to Selection", icon='OBJECT_ORIGIN')


# ══════════════════════════════════════════════════════════════════════════════
#  [7] EDGE SELECTION TOOLS — Edge Ring → Checker Deselect → Edge Loops
# ══════════════════════════════════════════════════════════════════════════════

class TOOLS_PG_edge_select_settings(bpy.types.PropertyGroup):
    """Configurable options for the 'Ring -> Checker -> Loops' command,
    matching Blender's own Edge Ring Select / Checker Deselect / Multi Select
    Edge Loops redo panels."""

    # --- Checker Deselect (mesh.select_nth) ---
    checker_deselected: IntProperty(
        name="Deselected", description="Length of the deselected section",
        default=1, min=0, soft_max=50,
    )
    checker_selected: IntProperty(
        name="Selected", description="Length of the selected section",
        default=1, min=1, soft_max=50,
    )
    checker_offset: IntProperty(
        name="Offset", description="Offset from the starting point",
        default=0, min=0, soft_max=50,
    )

    # --- Edge Ring Select delimit (mesh.edgering_select) ---
    ring_delimit_seam: BoolProperty(name="Seam", default=False)
    ring_delimit_sharp: BoolProperty(name="Sharp", default=False)
    ring_delimit_material: BoolProperty(name="Material", default=False)
    ring_delimit_ngon: BoolProperty(name="N-gons", default=False)

    # --- Multi Select Edge Loops delimit (mesh.select_edge_loop_multi) ---
    loop_delimit_seam: BoolProperty(name="Seam", default=False)
    loop_delimit_sharp: BoolProperty(name="Sharp", default=False)
    loop_delimit_ngon: BoolProperty(name="N-gons", default=False)
    loop_delimit_inner_corners: BoolProperty(name="Inner Corners", default=False)
    loop_delimit_outer_corners: BoolProperty(name="Outer Corners", default=False)


def _edge_select_view3d_override(context):
    """Find a VIEW_3D area + WINDOW region to run the mesh-select operators
    through, so calling them from a sidebar button (whose own region is a
    'UI' region, not the viewport) doesn't fail with a context error."""
    win = context.window
    if win is None or win.screen is None:
        return None
    for area in win.screen.areas:
        if area.type == 'VIEW_3D':
            for region in area.regions:
                if region.type == 'WINDOW':
                    return {"window": win, "area": area, "region": region}
    return None


class MESH_OT_edge_ring_checker_loops(bpy.types.Operator):
    bl_idname = "mesh.edge_ring_checker_loops"
    bl_label = "Edge Ring → Checker → Loops"
    bl_description = (
        "From the selected edge(s): select the Edge Ring, Checker Deselect it "
        "(keep every other edge), then expand each remaining edge into its "
        "full Edge Loop — a quick way to select alternating loops around a tube"
    )
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if not (context.mode == 'EDIT_MESH'
                and context.active_object is not None
                and context.active_object.type == 'MESH'):
            return False
        bm = bmesh.from_edit_mesh(context.active_object.data)
        return any(e.select for e in bm.edges)

    @staticmethod
    def _ring_delimit(settings):
        delimit = set()
        if settings.ring_delimit_seam:
            delimit.add('SEAM')
        if settings.ring_delimit_sharp:
            delimit.add('SHARP')
        if settings.ring_delimit_material:
            delimit.add('MATERIAL')
        if settings.ring_delimit_ngon:
            delimit.add('NGON')
        return delimit

    @staticmethod
    def _loop_delimit(settings):
        delimit = set()
        if settings.loop_delimit_seam:
            delimit.add('SEAM')
        if settings.loop_delimit_sharp:
            delimit.add('SHARP')
        if settings.loop_delimit_ngon:
            delimit.add('NGON')
        if settings.loop_delimit_inner_corners:
            delimit.add('INNER_CORNERS')
        if settings.loop_delimit_outer_corners:
            delimit.add('OUTER_CORNERS')
        return delimit

    @staticmethod
    def _object_index(context, obj):
        objs_in_mode = list(getattr(context, "objects_in_mode", []) or [])
        if obj in objs_in_mode:
            return objs_in_mode.index(obj)
        return 0

    def _ring_select(self, obj_index, edge_index, extend, delimit):
        props = bpy.ops.mesh.edgering_select.get_rna_type().properties
        kwargs = dict(object_index=obj_index, edge_index=edge_index, extend=extend)
        if "delimit" in props:
            kwargs["delimit"] = delimit
        bpy.ops.mesh.edgering_select(**kwargs)

    @staticmethod
    def _find_op(*names):
        for name in names:
            op = getattr(bpy.ops.mesh, name, None)
            if op is not None:
                try:
                    op.get_rna_type()
                    return op
                except (AttributeError, KeyError, RuntimeError):
                    continue
        return None

    def _loop_multi_select(self, delimit):
        # name differs between versions: loop_multi_select (documented) / select_edge_loop_multi
        op = self._find_op("loop_multi_select", "select_edge_loop_multi")
        if op is None:
            raise RuntimeError("Multi Select Loops operator not found in this Blender version")
        props = op.get_rna_type().properties
        if "delimit" in props:
            op(delimit=delimit)
        else:
            op(ring=False) if "ring" in props else op()

    def _run(self, context, obj, settings):
        bm = bmesh.from_edit_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        bm.edges.index_update()
        seed_indices = [e.index for e in bm.edges if e.select]
        if not seed_indices:
            self.report({'WARNING'}, "Select at least one edge first")
            return {'CANCELLED'}

        obj_index = self._object_index(context, obj)
        ring_delimit = self._ring_delimit(settings)
        loop_delimit = self._loop_delimit(settings)

        # 1) Edge Ring Select — grow each initially selected edge into its ring
        for i, edge_index in enumerate(seed_indices):
            self._ring_select(obj_index, edge_index, extend=(i > 0), delimit=ring_delimit)

        # 2) Checker Deselect — keep every other edge of the ring(s)
        bpy.ops.mesh.select_nth(
            nth=settings.checker_deselected,
            skip=settings.checker_selected,
            offset=settings.checker_offset,
        )

        # 3) Multi Select Edge Loops — expand each remaining edge into its full loop
        self._loop_multi_select(loop_delimit)

        return {'FINISHED'}

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.edge_select_tools
        override = _edge_select_view3d_override(context)

        try:
            if override:
                with context.temp_override(**override):
                    result = self._run(context, obj, settings)
            else:
                result = self._run(context, obj, settings)
        except Exception as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}

        return result


def edge_select_menu_draw(self, context):
    layout = self.layout
    layout.separator()
    layout.operator("mesh.edge_ring_checker_loops", text="Ring → Checker → Loops", icon='UV_SYNC_SELECT')


# ══════════════════════════════════════════════════════════════════════════════
#  [8] UV SMOOTHING — smooth shading + sharp edges on UV island borders
#      (ported from TexTools "Sharp edges from Islands", GPL-3.0-or-later)
# ══════════════════════════════════════════════════════════════════════════════

# Same tolerance Blender uses to decide whether two UV corners are connected
UV_CONNECT_LIMIT = 1e-4


def _uv_connected(uv_a, uv_b):
    return (uv_a - uv_b).length < UV_CONNECT_LIMIT


def _uv_edge_is_split(edge, uv_layer):
    """True if the faces sharing this edge disagree on its UVs."""
    def uv_by_vert(loop):
        return {l.vert: l[uv_layer].uv for l in (loop, loop.link_loop_next)}

    loops = edge.link_loops
    if len(loops) < 2:
        return False
    first = uv_by_vert(loops[0])
    for loop in loops[1:]:
        other = uv_by_vert(loop)
        if not all(_uv_connected(first[v], other[v]) for v in edge.verts):
            return True
    return False


def _uv_island_ids(bm, uv_layer):
    """
    Map each face to a UV island id. Like Blender's UV "Select Linked" (which
    TexTools relies on), faces are linked when they share a UV vertex, so
    shells touching at a single point count as one island.
    """
    parent = {f: f for f in bm.faces}

    def find(face):
        while parent[face] is not face:
            parent[face] = parent[parent[face]]
            face = parent[face]
        return face

    for vert in bm.verts:
        pending = list(vert.link_loops)
        while pending:
            base = pending.pop()
            rest = []
            for loop in pending:
                if _uv_connected(base[uv_layer].uv, loop[uv_layer].uv):
                    parent[find(loop.face)] = find(base.face)
                else:
                    rest.append(loop)
            pending = rest

    return {f: find(f) for f in bm.faces}


def _smooth_uv_islands_bm(bm, soft_self_border):
    """
    Shade all visible faces smooth and mark UV island borders as sharp on their
    edges. UV borders and islands are evaluated on the whole mesh, so hiding
    faces does not change the result. Selection is left untouched.
    Returns the number of sharp edges among the processed ones.
    """
    uv_layer = bm.loops.layers.uv.verify()
    faces = [f for f in bm.faces if not f.hide]
    edges = {e for f in faces for e in f.edges}

    for face in faces:
        face.smooth = True
    for edge in edges:
        edge.smooth = not _uv_edge_is_split(edge, uv_layer)

    # An island that has a UV seam to itself (e.g. the side of an unrolled
    # cylinder) does not need a sharp edge there for normal map baking.
    if soft_self_border:
        island_of = _uv_island_ids(bm, uv_layer)
        for edge in edges:
            if len({island_of[f] for f in edge.link_faces}) == 1:
                edge.smooth = True

    return sum(1 for e in edges if not e.smooth)


class UVSMOOTH_OT_from_islands(bpy.types.Operator):
    bl_idname      = "uv.smoothing_from_islands"
    bl_label       = "Sharp Edges from Islands"
    bl_description = "Apply smooth normals and sharp edges to the UV island borders of the mesh"
    bl_options     = {'REGISTER', 'UNDO'}

    soft_self_border: BoolProperty(
        name="Soften Own Border",
        description="Do not sharpen UV borders from an island to itself",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and bool(obj.data.uv_layers)

    def execute(self, context):
        active = context.active_object
        # Same rule as TexTools: the selected meshes, or the active one if none
        if active.mode == 'EDIT':
            pool = [o for o in context.objects_in_mode if o.select_get()]
        else:
            pool = context.selected_objects
        candidates = [o for o in pool if o.type == 'MESH'] or [active]

        # One entry per mesh datablock, so linked duplicates are processed once
        targets = {}
        for obj in candidates:
            if obj.type == 'MESH' and obj.data.uv_layers:
                targets.setdefault(obj.data, obj)

        # Mesh data can only be written safely from Object or Edit Mode
        prev_mode = active.mode
        if prev_mode not in {'OBJECT', 'EDIT'}:
            bpy.ops.object.mode_set(mode='OBJECT')

        sharp_count = 0
        for mesh, obj in targets.items():
            if mesh.is_editmode:
                bm = bmesh.from_edit_mesh(mesh)
                sharp_count += _smooth_uv_islands_bm(bm, self.soft_self_border)
                bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            else:
                bm = bmesh.new()
                bm.from_mesh(mesh)
                sharp_count += _smooth_uv_islands_bm(bm, self.soft_self_border)
                bm.to_mesh(mesh)
                bm.free()
                mesh.update()

            if mesh.has_custom_normals:
                with context.temp_override(object=obj, active_object=obj):
                    bpy.ops.mesh.customdata_custom_splitnormals_clear()

        if prev_mode not in {'OBJECT', 'EDIT'}:
            bpy.ops.object.mode_set(mode=prev_mode)

        self.report({'INFO'}, f"{len(targets)} mesh(es): {sharp_count} sharp edge(s)")
        return {'FINISHED'}


# ══════════════════════════════════════════════════════════════════════════════
#  [9] POLY SOURCE — header polycount counters + Check Objects popover
#      (vendored from ilumetric/Poly_Source, GPL-3.0-or-later)
# ══════════════════════════════════════════════════════════════════════════════

class PS_PG_settings(bpy.types.PropertyGroup):
    """Scene-level settings for the Poly Source header/mesh-check features."""

    def _update_check(self, context):
        ps_mesh_check.UPDATE = True

    show_check: BoolProperty(
        name="Mesh Check",
        description="Enable mesh analysis overlay for selected objects",
        default=False,
    )
    use_modifiers: BoolProperty(
        name="Use Modifiers",
        description="Analyze mesh with applied modifier stack instead of base mesh",
        default=False, update=_update_check,
    )
    xray_for_check: BoolProperty(
        name="X-Ray",
        description="Draw check results on top of all geometry",
        default=False, update=_update_check,
    )
    non_manifold_check: BoolProperty(
        name="Non Manifold",
        description="Highlight edges shared by more or fewer than two faces",
        default=True, update=_update_check,
    )
    v_alone: BoolProperty(
        name="Isolated Vertices",
        description="Highlight isolated vertices with no connected edges",
        default=True, update=_update_check,
    )
    v_bound: BoolProperty(
        name="Boundary",
        description="Highlight vertices on open mesh boundaries",
        default=False, update=_update_check,
    )
    e_pole: BoolProperty(
        name="E-Pole (5)",
        description="Highlight vertices connected to exactly 5 edges (E-poles)",
        default=False, update=_update_check,
    )
    n_pole: BoolProperty(
        name="N-Pole (3)",
        description="Highlight vertices connected to exactly 3 edges (N-poles)",
        default=False, update=_update_check,
    )
    f_pole: BoolProperty(
        name=">5 Pole",
        description="Highlight vertices connected to more than 5 edges (extraordinary poles)",
        default=False, update=_update_check,
    )
    v_inline: BoolProperty(
        name="Inline (2)",
        description="Highlight vertices connected to exactly 2 edges",
        default=False, update=_update_check,
    )
    tris: BoolProperty(
        name="Tris",
        description="Highlight triangular faces (3 vertices)",
        default=False, update=_update_check,
    )
    ngone: BoolProperty(
        name="N-Gon",
        description="Highlight N-gon faces (more than 4 vertices)",
        default=True, update=_update_check,
    )
    elongated_tris: BoolProperty(
        name="Elongated Tris",
        description="Highlight triangles with a high length-to-height aspect ratio",
        default=True, update=_update_check,
    )
    elongated_aspect_ratio: FloatProperty(
        name="Elongated Aspect Ratio",
        description="Minimum aspect ratio threshold to flag a triangle as elongated",
        min=0.0, soft_max=100.0, default=45.0, subtype='FACTOR', update=_update_check,
    )
    custom_count: BoolProperty(
        name="Custom",
        description="Highlight faces with a specific vertex count",
        default=False, update=_update_check,
    )
    custom_count_verts: IntProperty(
        name="Number of Vertices in the Polygon",
        description="Target vertex count per face for custom highlight",
        min=3, default=5, update=_update_check,
    )
    interior_faces: BoolProperty(
        name="Interior Faces",
        description=(
            "Highlight faces with material on both sides: walls left inside a "
            "volume, typically where two shells were joined. They lie inside the "
            "mesh, so turn on Show Hidden or X-Ray to see them"
        ),
        default=False, update=_update_check,
    )
    t_verts: BoolProperty(
        name="T-Vertices",
        description="Highlight vertices that lie on the inside of an edge they are not connected to (cracks in the surface)",
        default=False, update=_update_check,
    )
    concave_faces: BoolProperty(
        name="Concave",
        description="Highlight quads and n-gons with a reflex corner",
        default=False, update=_update_check,
    )
    cylinder_check: BoolProperty(
        name="Cylinders",
        description=(
            "Find full cylinders and highlight those whose segment count is not divisible by four, "
            "or is lower than a smaller cylinder's (segments should grow with the diameter)"
        ),
        default=False, update=_update_check,
    )
    shading_check: BoolProperty(
        name="Shading",
        description=(
            "Highlight edges that cause shading or baking artifacts: smooth edges across a "
            "sharp bend, hard edges that are not UV seams, and flipped normals"
        ),
        default=False, update=_update_check,
    )
    shading_angle: FloatProperty(
        name="Smooth Angle Limit",
        description="Smooth-shaded edges whose faces meet at more than this angle are flagged",
        min=0.0, max=3.141592653589793, default=1.0471975511965976, subtype='ANGLE', update=_update_check,
    )
    show_hidden: BoolProperty(
        name="Show Hidden",
        description=(
            "Also draw the highlights hidden behind the mesh, fainter "
            "(has no effect in X-Ray, where nothing is hidden)"
        ),
        default=False, update=_update_check,
    )
    facet_ratio: BoolProperty(
        name="Facet Ratio",
        description=(
            "Estimate how faceted the mesh becomes in Unreal Engine: shared "
            "vertices are split by hard edges / smooth groups and the "
            "vertex-to-triangle ratio is reported. Text statistics only, "
            "no viewport overlay"
        ),
        default=False, update=_update_check,
    )


class MESH_OT_ps_geo_scan(bpy.types.Operator):
    bl_idname      = "mesh.ps_geo_scan"
    bl_label       = "Full Scan"
    bl_description = (
        "Turn on every geometry check (N-gons, non-manifold, T-vertices, concave faces, "
        "long thin triangles, interior faces, shading artifacts, cylinder segments) for the selected meshes "
        "and report what was found"
    )
    bl_options     = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        s = context.scene.poly_source
        for name in ("v_alone", "non_manifold_check", "ngone", "elongated_tris", "interior_faces",
                     "t_verts", "concave_faces", "shading_check", "cylinder_check", "show_hidden"):
            setattr(s, name, True)
        s.show_check = True
        ps_mesh_check.PS_GGT_check_group.refresh(None, context)
        ps_mesh_check.UPDATE = False

        found = (
            ("N-gons", ps_mesh_check.ngone_count),
            ("non-manifold edges", ps_mesh_check.non_manifold_count),
            ("long thin tris", len(ps_mesh_check.elongated_tris_co) // 6),
            ("isolated verts", ps_mesh_check.v_alone_count),
            ("interior faces", ps_mesh_check.interior_count),
            ("T-vertices", ps_mesh_check.tvert_count),
            ("concave faces", ps_mesh_check.concave_count),
            ("cylinders not divisible by 4", ps_mesh_check.cylinder_div4_count),
            ("cylinders with too few segments", ps_mesh_check.cylinder_density_count),
            ("smooth over sharp angle", ps_mesh_check.shading_smooth_count),
            ("hard edges without UV seam", ps_mesh_check.shading_seam_count),
            ("flipped normals", ps_mesh_check.shading_flipped_count),
        )
        issues = [f"{n} {label}" for label, n in found if n]
        if issues:
            self.report({'WARNING'}, "Scan found: " + ", ".join(issues))
        else:
            self.report({'INFO'}, "Scan passed: no issues found")
        for area in context.window.screen.areas if context.window else ():
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return {'FINISHED'}


class MESH_OT_ps_select_polygons(bpy.types.Operator):
    """Select polygons by number of sides"""
    bl_idname = "mesh.ps_select_polygons"
    bl_label = "Select Polygons"
    bl_description = "Select faces by vertex count and switch to Edit Mode"
    bl_options = {'REGISTER', 'UNDO'}

    polygon_type: EnumProperty(
        name="Type",
        description="Face type to select",
        items=[
            ('NGONS', "N-Gons", "Select polygons with more than 4 sides"),
            ('QUADS', "Quads", "Select polygons with exactly 4 sides"),
            ('TRIS',  "Tris",  "Select polygons with exactly 3 sides"),
        ],
        default='NGONS',
    )

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH'

    def execute(self, context):
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')

        if self.polygon_type == 'NGONS':
            bpy.ops.mesh.select_face_by_sides(number=4, type='GREATER')
        elif self.polygon_type == 'QUADS':
            bpy.ops.mesh.select_face_by_sides(number=4, type='EQUAL')
        elif self.polygon_type == 'TRIS':
            bpy.ops.mesh.select_face_by_sides(number=3, type='EQUAL')

        return {'FINISHED'}


# ─── Polycount cache ──────────────────────────────────────────────────────────
# Headers redraw on every mouse move; counting faces in Python each time lags on
# dense meshes. Counts are cached and recomputed only when the depsgraph reports
# a change (or the selection / mode differs).
_ps_count_version = 0
_ps_count_cache = {"key": None, "value": (0, 0, 0)}


def _ps_bump_count_version(*_args):
    global _ps_count_version
    _ps_count_version += 1


def _ps_count_polys(context, objs):
    """Return (tris, quads, ngons) for ``objs`` (cached)."""
    edit = context.mode == 'EDIT_MESH'
    key = (_ps_count_version, edit, tuple(o.as_pointer() for o in objs if o.type == 'MESH'))
    if _ps_count_cache["key"] == key:
        return _ps_count_cache["value"]

    tris = quad = ngon = 0
    for obj in objs:
        if obj.type != 'MESH':
            continue
        if edit:
            if not getattr(obj.data, 'is_editmode', False):
                continue
            try:
                bm = bmesh.from_edit_mesh(obj.data)
            except ValueError:
                continue
            for face in bm.faces:
                n = len(face.verts)
                if n == 3:
                    tris += 1
                elif n == 4:
                    quad += 1
                else:
                    ngon += 1
        else:
            polys = obj.data.polygons
            count = len(polys)
            if not count:
                continue
            sizes = np.empty(count, dtype=np.int32)
            polys.foreach_get("loop_total", sizes)
            t = int(np.count_nonzero(sizes == 3))
            q = int(np.count_nonzero(sizes == 4))
            tris += t
            quad += q
            ngon += count - t - q

    value = (tris, quad, ngon)
    _ps_count_cache["key"] = key
    _ps_count_cache["value"] = value
    return value


def ps_polygons_count_ui(context, layout):
    """Draw the N-gon / Quad / Tris counters (click a counter to select those faces)."""
    prefs = _ps_get_prefs()
    if not prefs:
        return

    ngon_icon, quad_icon, tris_icon = _get_ps_icon_ids("ps_ngon_icon", "ps_quad_icon", "ps_tris_icon")
    layout.separator(factor=0.2)

    if context.region.alignment != 'RIGHT' and context.object:
        objs = context.selected_objects
        total_vertices, total_objects = 0, 0

        for obj in objs:
            if obj.type != 'MESH':
                continue
            total_vertices += len(obj.data.vertices)
            total_objects += 1
            if total_vertices > prefs.ps_max_verts or total_objects > prefs.ps_max_objs:
                break

        if total_vertices < prefs.ps_max_verts and total_objects < prefs.ps_max_objs:
            _tris, _quad, _ngon = _ps_count_polys(context, objs)

            layout.operator("mesh.ps_select_polygons", text=str(_ngon), icon_value=ngon_icon).polygon_type = 'NGONS'
            layout.operator("mesh.ps_select_polygons", text=str(_quad), icon_value=quad_icon).polygon_type = 'QUADS'
            layout.operator("mesh.ps_select_polygons", text=str(_tris), icon_value=tris_icon).polygon_type = 'TRIS'
        else:
            layout.operator("mesh.ps_select_polygons", text='', icon_value=ngon_icon).polygon_type = 'NGONS'
            layout.operator("mesh.ps_select_polygons", text='', icon_value=quad_icon).polygon_type = 'QUADS'
            layout.operator("mesh.ps_select_polygons", text='', icon_value=tris_icon).polygon_type = 'TRIS'
            box = layout.box()
            box.label(text="Vertex/Obj Excess", icon='ERROR')


def _ps_draw_header_content(self, context, enabled_prop):
    prefs = _ps_get_prefs()
    if not prefs or not getattr(prefs, enabled_prop, False):
        return
    if not context.object or context.object.type != 'MESH':
        return

    settings = context.scene.poly_source
    check_icon = _get_ps_icon_id("ps_check_icon")

    layout = self.layout
    row = layout.row(align=True)
    ps_polygons_count_ui(context, row)
    row.separator(factor=0.2)
    row.prop(settings, "show_check", text="", icon_value=check_icon)
    if settings.show_check:
        row.popover(panel="TOOLS_PT_ps_check", text="")


def ps_header_panel(self, context):
    if context.region.alignment == 'TOP':
        _ps_draw_header_content(self, context, "ps_count_header")


def ps_view_header_left_panel(self, context):
    _ps_draw_header_content(self, context, "ps_count_view_header_l")


def ps_view_header_right_panel(self, context):
    _ps_draw_header_content(self, context, "ps_count_view_header_r")


_ps_original_tool_header_draw = None


def ps_tool_panel(self, context):
    layout = self.layout
    self.draw_tool_settings(context)
    layout.separator_spacer()

    if context.object:
        prefs = _ps_get_prefs()
        if not prefs:
            layout.separator_spacer()
            self.draw_mode_settings(context)
            return
        settings = context.scene.poly_source
        check_icon = _get_ps_icon_id("ps_check_icon")

        if context.object.type == 'MESH' and prefs.ps_count_tool_header:
            row = layout.row(align=True)
            ps_polygons_count_ui(context, row)
            row.separator(factor=0.2)
            row.prop(settings, "show_check", text="", icon_value=check_icon)
            if settings.show_check:
                row.popover(panel="TOOLS_PT_ps_check", text="")

    layout.separator_spacer()
    self.draw_mode_settings(context)


# ─── Check Objects popover ─────────────────────────────────────────────────────
class TOOLS_PT_ps_check(bpy.types.Panel):
    """Mesh check overlay configuration"""
    bl_idname      = "TOOLS_PT_ps_check"
    bl_label       = "Check Objects"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'WINDOW'

    @staticmethod
    def _check_row(layout, settings, prefs, toggle_prop, color_prop):
        row = layout.row(align=True)
        row.prop(settings, toggle_prop, toggle=True)
        sub = row.row(align=True)
        sub.scale_x = 0.3
        sub.enabled = getattr(settings, toggle_prop)
        sub.prop(prefs, color_prop, text="")

    @staticmethod
    def _ratio_stat(layout, label, value, icon='NONE', tip=''):
        split = layout.split(factor=0.5)
        split.label(text=label)
        right = split.row()
        right.label(text=value)
        if icon != 'NONE':
            right.separator_spacer()
            if tip:
                right.operator("wm.ps_facet_info", text='', icon=icon, emboss=False).info_type = tip
            else:
                right.label(text='', icon=icon)

    @staticmethod
    def _section_sep(layout):
        layout.separator(factor=0.7, type='LINE')

    def draw(self, context):
        settings = context.scene.poly_source
        prefs = _ps_get_prefs()
        layout = self.layout
        if prefs is None:
            layout.label(text="Add-on preferences unavailable", icon='ERROR')
            return

        scan = layout.row()
        scan.scale_y = 1.6
        scan.operator("mesh.ps_geo_scan", icon='VIEWZOOM')

        row = layout.row()
        col = row.column()
        col.scale_y = 1.5
        self._check_row(col, settings, prefs, "v_alone", "ps_v_alone_color")
        self._check_row(col, settings, prefs, "v_bound", "ps_bound_col")
        self._check_row(col, settings, prefs, "v_inline", "ps_v_inline_col")
        self._check_row(col, settings, prefs, "n_pole", "ps_n_pole_col")
        self._check_row(col, settings, prefs, "e_pole", "ps_e_pole_col")
        self._check_row(col, settings, prefs, "f_pole", "ps_f_pole_col")

        col = row.column()
        col.scale_y = 1.5
        self._check_row(col, settings, prefs, "tris", "ps_tris_col")
        self._check_row(col, settings, prefs, "ngone", "ps_ngone_col")
        self._check_row(col, settings, prefs, "non_manifold_check", "ps_non_manifold_color")
        self._check_row(col, settings, prefs, "elongated_tris", "ps_elongated_tris_col")
        self._check_row(col, settings, prefs, "custom_count", "ps_custom_col")
        self._check_row(col, settings, prefs, "interior_faces", "ps_interior_col")
        self._check_row(col, settings, prefs, "t_verts", "ps_tvert_col")
        self._check_row(col, settings, prefs, "concave_faces", "ps_concave_col")
        self._check_row(col, settings, prefs, "shading_check", "ps_shading_col")
        self._check_row(col, settings, prefs, "cylinder_check", "ps_cylinder_col")

        ratio_row = col.row(align=True)
        ratio_row.prop(settings, "facet_ratio", toggle=True)
        ratio_pad = ratio_row.row(align=True)
        ratio_pad.scale_x = 0.3
        ratio_pad.label(text="")

        if settings.elongated_tris:
            layout.prop(settings, "elongated_aspect_ratio")
        if settings.custom_count:
            layout.prop(settings, "custom_count_verts")
        if settings.shading_check:
            layout.prop(settings, "shading_angle")

        any_active = any([
            settings.v_alone, settings.v_bound, settings.e_pole,
            settings.n_pole, settings.f_pole, settings.v_inline, settings.tris,
            settings.ngone, settings.non_manifold_check, settings.custom_count,
            settings.interior_faces, settings.t_verts, settings.concave_faces,
            settings.shading_check, settings.cylinder_check,
        ])
        if any_active:
            box = layout.box()
            if settings.v_alone:
                box.label(text="Isolated Vertices: " + str(ps_mesh_check.v_alone_count))
            if settings.v_bound:
                box.label(text="Boundary: " + str(ps_mesh_check.v_bound_count))
            if settings.e_pole:
                box.label(text="E-Pole (5): " + str(ps_mesh_check.e_pole_count))
            if settings.n_pole:
                box.label(text="N-Pole (3): " + str(ps_mesh_check.n_pole_count))
            if settings.f_pole:
                box.label(text=">5 Pole: " + str(ps_mesh_check.f_pole_count))
            if settings.v_inline:
                box.label(text="Inline (2): " + str(ps_mesh_check.v_inline_count))
            if settings.tris:
                box.label(text="Triangles: " + str(len(ps_mesh_check.tris_co) // 3))
            if settings.ngone:
                box.label(text="N-Gons: " + str(ps_mesh_check.ngone_count))
            if settings.non_manifold_check:
                box.label(text="Non-Manifold: " + str(ps_mesh_check.non_manifold_count))
            if settings.elongated_tris:
                box.label(text="Elongated Tris: " + str(len(ps_mesh_check.elongated_tris_co) // 6))
            if settings.custom_count:
                box.label(text="Custom: " + str(ps_mesh_check.custom_faces_count))
            if settings.interior_faces:
                box.label(text="Interior Faces: " + str(ps_mesh_check.interior_count))
            if settings.t_verts:
                box.label(text="T-Vertices: " + str(ps_mesh_check.tvert_count))
            if settings.concave_faces:
                box.label(text="Concave Faces: " + str(ps_mesh_check.concave_count))
            if settings.shading_check:
                box.label(text="Smooth over sharp angle: " + str(ps_mesh_check.shading_smooth_count))
                box.label(text="Hard edge, no UV seam: " + str(ps_mesh_check.shading_seam_count))
                box.label(text="Flipped normals: " + str(ps_mesh_check.shading_flipped_count))
            if settings.cylinder_check:
                box.label(text="Cylinders found: " + str(ps_mesh_check.cylinder_count))
                box.label(text="Segments not divisible by 4: " + str(ps_mesh_check.cylinder_div4_count))
                box.label(text="Fewer segments than a smaller one: " + str(ps_mesh_check.cylinder_density_count))

        if settings.facet_ratio:
            box = layout.box()
            box.label(text="Facet Ratio", icon='MESH_DATA')

            col = box.column(align=True)
            col.scale_y = 0.9

            col.label(text="Blender:")
            self._ratio_stat(col, "Verts", str(ps_mesh_check.ratio_phys_verts))
            self._ratio_stat(col, "Faces", str(ps_mesh_check.ratio_faces))

            self._section_sep(col)
            col.label(text="Unreal (triangulated):")
            self._ratio_stat(col, "Verts", str(ps_mesh_check.ratio_render_verts))
            self._ratio_stat(col, "Triangles", str(ps_mesh_check.ratio_tris))

            self._section_sep(col)

            if ps_mesh_check.ratio_tris > 0:
                vt = ps_mesh_check.ratio_render_verts / ps_mesh_check.ratio_tris
                vt_icon = 'CHECKMARK' if vt < 1.0 else ('INFO' if vt < 2.0 else 'ERROR')
                self._ratio_stat(col, "V/T Ratio", "{:.2f}".format(vt), vt_icon, 'VT')

            if ps_mesh_check.ratio_phys_verts > 0:
                split_val = ps_mesh_check.ratio_render_verts / ps_mesh_check.ratio_phys_verts
                sp_icon = 'CHECKMARK' if split_val < 1.5 else ('INFO' if split_val < 2.0 else 'ERROR')
                self._ratio_stat(col, "Unreal Split", "x{:.2f}".format(split_val), sp_icon, 'SPLIT')

        if settings.interior_faces and not (settings.show_hidden or settings.xray_for_check):
            layout.label(text="Interior faces are hidden: enable Show Hidden or X-Ray", icon='INFO')
        if ps_mesh_check.skipped_objects:
            layout.label(
                text="%d object(s) skipped: over %d polygons" % (
                    ps_mesh_check.skipped_objects, prefs.ps_max_polys),
                icon='ERROR',
            )

        row = layout.row(align=True)
        row.prop(settings, "xray_for_check")
        sub = row.row(align=True)
        sub.active = not settings.xray_for_check
        sub.prop(settings, "show_hidden")
        layout.prop(settings, "use_modifiers")


# ══════════════════════════════════════════════════════════════════════════════
#  PANELS — organized under the "All-in-One Tools" tab in the 3D View sidebar
# ══════════════════════════════════════════════════════════════════════════════

SIDEBAR_CATEGORY = "All-in-One Tools"


# ─── Root panel ────────────────────────────────────────────────────────────────
class TOOLS_PT_main(bpy.types.Panel):
    bl_label      = "All-in-One Tools"
    bl_idname     = "TOOLS_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category   = SIDEBAR_CATEGORY

    def draw(self, context):
        pass  # Header panel — content lives in the sub-panels


# ─── Sub-panel: Wireframe & Ground ────────────────────────────────────────────
class TOOLS_PT_wireframe(bpy.types.Panel):
    bl_label       = "Wireframe Render"
    bl_idname      = "TOOLS_PT_wireframe"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 0

    def draw(self, context):
        layout = self.layout
        col    = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("object.freestyle_wireframe", icon='OUTLINER_OB_GREASEPENCIL')
        col.operator("object.rest_on_ground",      icon='IMPORT')


# ─── Sub-panel: UV Mesh Creator ───────────────────────────────────────────────
class TOOLS_PT_uvmesh(bpy.types.Panel):
    bl_label       = "UV Mesh Creator"
    bl_idname      = "TOOLS_PT_uvmesh"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 1

    def draw(self, context):
        layout  = self.layout
        icon_id = _get_icon_id()
        col     = layout.column(align=True)
        col.scale_y = 1.4

        if icon_id:
            col.operator("uv.uvmesh_create", icon_value=icon_id)
        else:
            col.operator("uv.uvmesh_create", icon='UV_DATA')

        obj = context.active_object
        if not obj or obj.type != 'MESH':
            col.label(text="Select a Mesh Object", icon='INFO')
        elif not obj.data.uv_layers:
            col.label(text="Object has no UV map", icon='ERROR')


# ─── Sub-panel: Material from UV Seams ───────────────────────────────────────
class TOOLS_PT_uvseam(bpy.types.Panel):
    bl_label       = "Material from UV Seams"
    bl_idname      = "TOOLS_PT_uvseam"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 2

    def draw(self, context):
        layout   = self.layout
        settings = context.scene.uvseam_settings
        obj      = context.active_object

        if obj is None or obj.type != 'MESH':
            layout.box().label(text="Select a Mesh Object", icon='INFO')
            return

        mesh = obj.data
        box  = layout.box()
        box.label(text=obj.name, icon='MESH_DATA')
        row = box.row()
        row.label(text=f"Faces: {len(mesh.polygons)}",                        icon='FACE_MAPS')
        row = box.row()
        row.label(text=f"Seams: {sum(1 for e in mesh.edges if e.use_seam)}", icon='MOD_EDGESPLIT')
        row.label(text=f"Mats: {len(mesh.materials)}",                        icon='MATERIAL')

        layout.separator()

        if context.mode == 'EDIT_MESH':
            layout.operator("uvseam.mark_seams_from_uv", icon='UV')
            layout.separator()

        layout.operator("uvseam.preview_islands", icon='HIDE_OFF')
        layout.separator(factor=1.2)

        box = layout.box()
        box.label(text="Settings", icon='PREFERENCES')
        box.prop(settings, "base_name")
        box.prop(settings, "color_mode")
        if settings.color_mode == 'FIXED':
            box.prop(settings, "fixed_color")
        box.separator(factor=0.5)
        box.prop(settings, "clear_existing")
        box.prop(settings, "reuse_existing")

        layout.separator()
        row = layout.row()
        row.scale_y = 1.6
        row.operator("uvseam.create_materials", icon='MATERIAL_DATA')
        layout.operator("uvseam.clear_materials", icon='TRASH')


# ─── Sub-panel: Quick Lattice ─────────────────────────────────────────────────
class TOOLS_PT_lattice(bpy.types.Panel):
    bl_label       = "Quick Lattice"
    bl_idname      = "TOOLS_PT_lattice"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 3

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.scale_y = 1.3
        obj = context.active_object
        if obj is not None and obj.name.endswith(".Lattice"):
            col.operator("mesh.quick_lattice", text="Apply Lattice", icon='CHECKMARK')
        else:
            col.operator("mesh.quick_lattice", text="Quick Lattice", icon='MOD_LATTICE')

        layout.separator()
        layout.label(text="Resolution:")
        row = layout.row(align=True)
        row.operator("mesh.lattice_resolution_2x2x2", text="2x2x2")
        row.operator("mesh.lattice_resolution_3x3x3", text="3x3x3")
        row.operator("mesh.lattice_resolution_4x4x4", text="4x4x4")


# ─── Sub-panel: Pivot Tools ───────────────────────────────────────────────────
class TOOLS_PT_pivot(bpy.types.Panel):
    bl_label       = "Pivot Tools"
    bl_idname      = "TOOLS_PT_pivot"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 4

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("pivot.origin_to_selection", text="Set Origin to Selection", icon='OBJECT_ORIGIN')


# ─── Sub-panel: Edge Selection Tools ───────────────────────────────────────────
class TOOLS_PT_edge_select(bpy.types.Panel):
    bl_label       = "Edge Selection Tools"
    bl_idname      = "TOOLS_PT_edge_select"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 5

    def draw(self, context):
        layout = self.layout
        settings = context.scene.edge_select_tools

        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("mesh.edge_ring_checker_loops", text="Ring → Checker → Loops", icon='UV_SYNC_SELECT')

        layout.separator()
        box = layout.box()
        box.label(text="Checker Deselect", icon='CHECKMARK')
        col = box.column(align=True)
        col.prop(settings, "checker_deselected")
        col.prop(settings, "checker_selected")
        col.prop(settings, "checker_offset")

        box = layout.box()
        box.label(text="Edge Ring Delimit", icon='MOD_LATTICE')
        row = box.row(align=True)
        row.prop(settings, "ring_delimit_seam", toggle=True)
        row.prop(settings, "ring_delimit_sharp", toggle=True)
        row2 = box.row(align=True)
        row2.prop(settings, "ring_delimit_material", toggle=True)
        row2.prop(settings, "ring_delimit_ngon", toggle=True)

        box = layout.box()
        box.label(text="Edge Loops Delimit", icon='MOD_LATTICE')
        row = box.row(align=True)
        row.prop(settings, "loop_delimit_seam", toggle=True)
        row.prop(settings, "loop_delimit_sharp", toggle=True)
        row.prop(settings, "loop_delimit_ngon", toggle=True)
        row2 = box.row(align=True)
        row2.prop(settings, "loop_delimit_inner_corners", toggle=True)
        row2.prop(settings, "loop_delimit_outer_corners", toggle=True)

        layout.separator()
        box = layout.box()
        box.label(text="Select an edge first", icon='DOT')
        box.label(text="Selects alternating loops", icon='DOT')


# ─── Sub-panel: UV Smoothing ───────────────────────────────────────────────────
class TOOLS_PT_uv_smoothing(bpy.types.Panel):
    bl_label       = "UV Smoothing"
    bl_idname      = "TOOLS_PT_uv_smoothing"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 6

    def draw(self, context):
        _draw_uv_smoothing_ui(self.layout, context)


def _draw_uv_smoothing_ui(layout, context):
    col = layout.column(align=True)
    col.scale_y = 1.3
    col.operator("uv.smoothing_from_islands", text="UV Smoothing", icon='MOD_SMOOTH')

    obj = context.active_object
    if not obj or obj.type != 'MESH':
        layout.label(text="Select a Mesh Object", icon='INFO')
    elif not obj.data.uv_layers:
        layout.label(text="Object has no UV map", icon='ERROR')


# ─── Sub-panel: Delete Half & Mirror Selected ──────────────────────────────────
class TOOLS_PT_delete_half(bpy.types.Panel):
    bl_label       = "Delete Half & Mirror"
    bl_idname      = "TOOLS_PT_delete_half"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 7

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        delete_half_mirror.draw_delete_half_ui(self.layout, context)


# ─── Sub-panel: Hole Maker ─────────────────────────────────────────────────────
class TOOLS_PT_hole_maker(bpy.types.Panel):
    bl_label       = "Hole Maker"
    bl_idname      = "TOOLS_PT_hole_maker"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 8

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        hole_maker.draw_hole_maker_ui(self.layout, context)


# ─── Sub-panel: Add Thread ─────────────────────────────────────────────────────
class TOOLS_PT_thread(bpy.types.Panel):
    bl_label       = "Add Thread"
    bl_idname      = "TOOLS_PT_thread"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category    = SIDEBAR_CATEGORY
    bl_parent_id   = "TOOLS_PT_main"
    bl_options     = {'DEFAULT_CLOSED'}
    bl_order       = 9

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        thread_maker.draw_thread_ui(self.layout, context)


# ══════════════════════════════════════════════════════════════════════════════
#  SUB-PANEL ORDER — lets the user reorder the tool sections in the sidebar
# ══════════════════════════════════════════════════════════════════════════════

# key -> (default bl_order, display label, panel class)
SUBPANEL_ORDER_INFO = [
    ("wireframe", "Wireframe Render",        TOOLS_PT_wireframe),
    ("uvmesh",    "UV Mesh Creator",         TOOLS_PT_uvmesh),
    ("uvseam",    "Material from UV Seams",  TOOLS_PT_uvseam),
    ("lattice",   "Quick Lattice",           TOOLS_PT_lattice),
    ("pivot",     "Pivot Tools",             TOOLS_PT_pivot),
    ("edgeselect", "Edge Selection Tools",   TOOLS_PT_edge_select),
    ("uvsmoothing", "UV Smoothing",          TOOLS_PT_uv_smoothing),
    ("deletehalf", "Delete Half & Mirror",   TOOLS_PT_delete_half),
    ("holemaker",  "Hole Maker",             TOOLS_PT_hole_maker),
    ("thread",     "Add Thread",             TOOLS_PT_thread),
]


class TOOLS_PG_panel_order_item(bpy.types.PropertyGroup):
    key: bpy.props.StringProperty()
    label: bpy.props.StringProperty()


class TOOLS_UL_panel_order(bpy.types.UIList):
    bl_idname = "TOOLS_UL_panel_order"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.label, icon='MENU_PANEL')


def _apply_panel_order(prefs):
    """Re-register each tool sub-panel with a bl_order matching its position
    in the preferences list, so the sidebar reflects the user's chosen order."""
    lookup = {key: cls for key, _label, cls in SUBPANEL_ORDER_INFO}
    for index, item in enumerate(prefs.panel_order):
        cls = lookup.get(item.key)
        if cls is None or cls.bl_order == index:
            continue
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
        cls.bl_order = index
        bpy.utils.register_class(cls)

    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class TOOLS_OT_move_panel_order(bpy.types.Operator):
    bl_idname = "tools.move_panel_order"
    bl_label = "Move Panel Order"
    bl_description = "Move the selected tool section up or down in the sidebar"
    bl_options = {'INTERNAL'}

    direction: bpy.props.EnumProperty(items=[('UP', "Up", ""), ('DOWN', "Down", "")])

    def execute(self, context):
        prefs = context.preferences.addons[__name__].preferences
        items = prefs.panel_order
        index = prefs.panel_order_index
        new_index = index - 1 if self.direction == 'UP' else index + 1

        if 0 <= new_index < len(items):
            items.move(index, new_index)
            prefs.panel_order_index = new_index
            _apply_panel_order(prefs)

        return {'FINISHED'}


class TOOLS_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    panel_order: bpy.props.CollectionProperty(type=TOOLS_PG_panel_order_item)
    panel_order_index: bpy.props.IntProperty(default=0)

    # ─── Poly Source: header polycount locations & performance limits ────────
    ps_count_header: BoolProperty(
        name="Polycount: Top Bar",
        description="Display N-gon/Quad/Tris counters in the top bar header",
        default=True,
    )
    ps_count_view_header_l: BoolProperty(
        name="Polycount: Viewport Header Left",
        description="Display N-gon/Quad/Tris counters in the left section of the viewport header",
        default=False,
    )
    ps_count_view_header_r: BoolProperty(
        name="Polycount: Viewport Header Right",
        description="Display N-gon/Quad/Tris counters in the right section of the viewport header",
        default=False,
    )
    ps_count_tool_header: BoolProperty(
        name="Polycount: Tool Header",
        description="Display N-gon/Quad/Tris counters in the tool header (may conflict with other add-ons)",
        default=False,
    )
    ps_max_verts: IntProperty(
        name="Maximum Number of Vertices",
        description="Skip header polycount when total selected vertex count exceeds this limit",
        min=1, soft_max=1_000_000, default=200_000,
    )
    ps_max_objs: IntProperty(
        name="Maximum Number of Selected Objects",
        description="Skip header polycount when the number of selected objects exceeds this limit",
        min=1, soft_max=500, default=50,
    )

    # ─── Poly Source: Check Objects — sizes & colors ──────────────────────────
    ps_max_polys: IntProperty(
        name="Maximum Polygons per Object",
        description=(
            "Check Objects skips a selected mesh with this many polygons or more, "
            "to keep the viewport responsive (the panel says how many were skipped)"
        ),
        min=1000, soft_max=1_000_000, default=150_000,
    )
    ps_hidden_alpha: FloatProperty(
        name="Hidden Opacity",
        description="How much of their opacity the highlights hidden behind the mesh keep (Show Hidden)",
        min=0.0, max=1.0, default=0.3, subtype='FACTOR',
    )
    ps_point_width: FloatProperty(
        name="Point Size", description="Size of highlighted vertex points in the mesh check overlay",
        min=1.0, soft_max=30.0, default=15,
    )
    ps_line_width: FloatProperty(
        name="Edge Width", description="Width of highlighted edge lines in the mesh check overlay",
        min=1.0, soft_max=30.0, default=5,
    )
    ps_v_alone_color: FloatVectorProperty(
        name="Isolated Vertex", subtype='COLOR', default=(1.0, 0.0, 0.0, 0.9), size=4, min=0.0, max=1.0,
    )
    ps_bound_col: FloatVectorProperty(
        name="Boundary", subtype='COLOR', default=(0.0, 0.8, 0.9, 0.9), size=4, min=0.0, max=1.0,
    )
    ps_n_pole_col: FloatVectorProperty(
        name="N-Pole (3 Edges)", subtype='COLOR', default=(1.0, 0.9, 0.0, 0.9), size=4, min=0.0, max=1.0,
    )
    ps_e_pole_col: FloatVectorProperty(
        name="E-Pole (5 Edges)", subtype='COLOR', default=(1.0, 0.5, 0.0, 0.9), size=4, min=0.0, max=1.0,
    )
    ps_f_pole_col: FloatVectorProperty(
        name=">5 Pole", subtype='COLOR', default=(1.0, 0.1, 0.55, 0.9), size=4, min=0.0, max=1.0,
    )
    ps_v_inline_col: FloatVectorProperty(
        name="Inline (2 Edges)", subtype='COLOR', default=(0.0, 1.0, 0.4, 0.9), size=4, min=0.0, max=1.0,
    )
    ps_non_manifold_color: FloatVectorProperty(
        name="Non-Manifold", subtype='COLOR', default=(1.0, 0.0, 0.0, 0.7), size=4, min=0.0, max=1.0,
    )
    ps_elongated_tris_col: FloatVectorProperty(
        name="Elongated Tris", subtype='COLOR', default=(0.55, 0.1, 1.0, 0.7), size=4, min=0.0, max=1.0,
    )
    ps_tris_col: FloatVectorProperty(
        name="Triangles", subtype='COLOR', default=(0.2, 0.55, 1.0, 0.5), size=4, min=0.0, max=1.0,
    )
    ps_ngone_col: FloatVectorProperty(
        name="N-Gons", subtype='COLOR', default=(0.85, 0.2, 0.25, 0.5), size=4, min=0.0, max=1.0,
    )
    ps_custom_col: FloatVectorProperty(
        name="Custom", subtype='COLOR', default=(0.95, 0.65, 0.05, 0.5), size=4, min=0.0, max=1.0,
    )
    ps_interior_col: FloatVectorProperty(
        name="Interior Faces", subtype='COLOR', default=(0.9, 0.1, 0.9, 0.6), size=4, min=0.0, max=1.0,
    )
    ps_tvert_col: FloatVectorProperty(
        name="T-Vertices", subtype='COLOR', default=(1.0, 0.25, 0.0, 1.0), size=4, min=0.0, max=1.0,
    )
    ps_concave_col: FloatVectorProperty(
        name="Concave Faces", subtype='COLOR', default=(0.1, 0.9, 0.7, 0.55), size=4, min=0.0, max=1.0,
    )
    ps_cylinder_col: FloatVectorProperty(
        name="Cylinder Segments", subtype='COLOR', default=(0.2, 0.6, 1.0, 0.6), size=4, min=0.0, max=1.0,
    )
    ps_shading_col: FloatVectorProperty(
        name="Shading Artifacts", subtype='COLOR', default=(1.0, 0.8, 0.0, 0.9), size=4, min=0.0, max=1.0,
    )

    def draw(self, context):
        layout = self.layout

        layout.label(text="Order of the tool sections in View3D > Sidebar > All-in-One Tools:")
        row = layout.row()
        row.template_list(
            "TOOLS_UL_panel_order", "", self, "panel_order", self, "panel_order_index", rows=6,
        )
        col = row.column(align=True)
        col.operator("tools.move_panel_order", text="", icon='TRIA_UP').direction = 'UP'
        col.operator("tools.move_panel_order", text="", icon='TRIA_DOWN').direction = 'DOWN'

        # --- Poly Source: Polycount header locations ---
        box = layout.box()
        box.label(text="Polycount Counters (N-gons / Quads / Tris)", icon='MESH_ICOSPHERE')
        col = box.column(align=True)
        col.prop(self, "ps_count_header")
        col.prop(self, "ps_count_view_header_l")
        col.prop(self, "ps_count_view_header_r")
        col.prop(self, "ps_count_tool_header")
        box.separator(factor=0.5)
        box.label(text="Performance Limits:")
        col = box.column(align=True)
        col.prop(self, "ps_max_verts")
        col.prop(self, "ps_max_objs")

        # --- Poly Source: Check Objects sizes & colors ---
        box = layout.box()
        box.label(text="Check Objects / Facet Ratio", icon='SHADING_WIRE')
        col = box.column(align=True)
        col.prop(self, "ps_point_width")
        col.prop(self, "ps_line_width")
        col.prop(self, "ps_hidden_alpha")
        col.prop(self, "ps_max_polys")

        box.separator(factor=0.5)
        box.label(text="Vertex Colors:")
        col = box.column(align=True)
        col.prop(self, "ps_v_alone_color")
        col.prop(self, "ps_bound_col")
        col.prop(self, "ps_v_inline_col")
        col.prop(self, "ps_n_pole_col")
        col.prop(self, "ps_e_pole_col")
        col.prop(self, "ps_f_pole_col")
        col.prop(self, "ps_tvert_col")

        box.separator(factor=0.5)
        box.label(text="Edge Colors:")
        col = box.column(align=True)
        col.prop(self, "ps_non_manifold_color")
        col.prop(self, "ps_elongated_tris_col")
        col.prop(self, "ps_shading_col")

        box.separator(factor=0.5)
        box.label(text="Face Colors:")
        col = box.column(align=True)
        col.prop(self, "ps_tris_col")
        col.prop(self, "ps_ngone_col")
        col.prop(self, "ps_custom_col")
        col.prop(self, "ps_interior_col")
        col.prop(self, "ps_concave_col")
        col.prop(self, "ps_cylinder_col")


def _init_panel_order():
    prefs = bpy.context.preferences.addons[__name__].preferences
    valid_keys = {key for key, _label, _cls in SUBPANEL_ORDER_INFO}

    # Drop stale entries (e.g. after an add-on update removed a tool)
    for i in reversed(range(len(prefs.panel_order))):
        if prefs.panel_order[i].key not in valid_keys:
            prefs.panel_order.remove(i)

    # Add any missing entries (first install, or a newly added tool)
    existing_keys = {item.key for item in prefs.panel_order}
    for key, label, _cls in SUBPANEL_ORDER_INFO:
        if key not in existing_keys:
            item = prefs.panel_order.add()
            item.key = key
            item.label = label

    _apply_panel_order(prefs)


# ─── UV Editor sidebar — UV Mesh ──────────────────────────────────────────────
class UVMESH_PT_panel_uv(bpy.types.Panel):
    bl_label       = "UV Mesh"
    bl_idname      = "UVMESH_PT_panel_uv"
    bl_space_type  = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category    = "UV Mesh"

    def draw(self, context):
        layout  = self.layout
        icon_id = _get_icon_id()
        col     = layout.column(align=True)
        col.scale_y = 1.4
        if icon_id:
            col.operator("uv.uvmesh_create", icon_value=icon_id)
        else:
            col.operator("uv.uvmesh_create", icon='UV_DATA')
        layout.separator()
        _draw_uv_smoothing_ui(layout, context)


# ══════════════════════════════════════════════════════════════════════════════
#  Register / Unregister
# ══════════════════════════════════════════════════════════════════════════════

classes = [
    # Property groups — must be registered before Operators & Panels
    UVSEAM_PG_settings,
    PS_PG_settings,
    TOOLS_PG_edge_select_settings,

    # Operators — Freestyle & Ground
    OBJECT_OT_freestyle_wireframe,
    OBJECT_OT_rest_on_ground,

    # Operators — UV Mesh Creator
    UVMESH_OT_create,

    # Operators — Material from Seams
    UVSEAM_OT_create_materials,
    UVSEAM_OT_clear_materials,
    UVSEAM_OT_mark_seams_from_uv,
    UVSEAM_OT_preview_islands,

    # Operators — Quick Lattice
    MESH_OT_quick_lattice,
    MESH_OT_lattice_resolution_2x2x2,
    MESH_OT_lattice_resolution_3x3x3,
    MESH_OT_lattice_resolution_4x4x4,

    # Operators — Pivot Tools
    PIVOT_OT_origin_to_selection,

    # Operators — Edge Selection Tools
    MESH_OT_edge_ring_checker_loops,

    # Operators — UV Smoothing
    UVSMOOTH_OT_from_islands,

    # Operators & Gizmos — Poly Source (Polycount counters + Check Objects)
    MESH_OT_ps_select_polygons,
    MESH_OT_ps_geo_scan,
    ps_mesh_check.PS_OT_facet_info,
    ps_mesh_check.PS_GT_check,
    ps_mesh_check.PS_GGT_check_group,

    # Property group & Operators — Delete Half & Mirror Selected
    delete_half_mirror.DELETEHALF_PG_settings,
    delete_half_mirror.MESH_OT_delete_half,
    delete_half_mirror.MESH_OT_mirror_selected,
    delete_half_mirror.MESH_OT_delete_half_hud,
    delete_half_mirror.MESH_OT_mirror_selected_hud,

    # Property group & Operator — Hole Maker
    hole_maker.HOLEMAKER_PG_settings,
    hole_maker.MESH_OT_hole_maker,

    # Property group & Operator — Add Thread
    thread_maker.THREAD_PG_settings,
    thread_maker.MESH_OT_add_thread,

    # Sub-panel order preferences
    TOOLS_PG_panel_order_item,
    TOOLS_UL_panel_order,
    TOOLS_OT_move_panel_order,
    TOOLS_AddonPreferences,

    # Panels
    TOOLS_PT_main,
    TOOLS_PT_wireframe,
    TOOLS_PT_uvmesh,
    TOOLS_PT_uvseam,
    TOOLS_PT_lattice,
    TOOLS_PT_pivot,
    TOOLS_PT_edge_select,
    TOOLS_PT_uv_smoothing,
    TOOLS_PT_delete_half,
    TOOLS_PT_hole_maker,
    TOOLS_PT_thread,
    TOOLS_PT_ps_check,
    UVMESH_PT_panel_uv,
]


def register():
    import bpy.utils.previews

    # Icons — silently skipped if a PNG isn't present
    pcoll     = bpy.utils.previews.new()
    icon_dir  = os.path.join(os.path.dirname(__file__), "icons")

    def _load_icon(key, filename):
        path = os.path.join(icon_dir, filename)
        if os.path.exists(path):
            pcoll.load(key, path, 'IMAGE')

    _load_icon("uv_mesh_icon", "op_meshtex_create.png")
    _load_icon("ps_ngon_icon", "ps_ngon.png")
    _load_icon("ps_quad_icon", "ps_quad.png")
    _load_icon("ps_tris_icon", "ps_tris.png")
    _load_icon("ps_check_icon", "ps_check.png")
    preview_collections["main"] = pcoll

    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.uvseam_settings = bpy.props.PointerProperty(type=UVSEAM_PG_settings)
    bpy.types.Scene.poly_source = bpy.props.PointerProperty(type=PS_PG_settings)
    bpy.types.Scene.edge_select_tools = bpy.props.PointerProperty(type=TOOLS_PG_edge_select_settings)
    bpy.types.Scene.thread_settings = bpy.props.PointerProperty(
        type=thread_maker.THREAD_PG_settings
    )
    bpy.types.Scene.hole_maker_settings = bpy.props.PointerProperty(
        type=hole_maker.HOLEMAKER_PG_settings
    )
    bpy.types.Scene.delete_half_settings = bpy.props.PointerProperty(
        type=delete_half_mirror.DELETEHALF_PG_settings
    )

    # Pivot Tools — add entry to Object > Transform menu
    bpy.types.VIEW3D_MT_transform_object.append(pivot_menu_draw)

    # Delete Half & Mirror Selected — add entries to the Edit Mode Mesh menu
    bpy.types.VIEW3D_MT_edit_mesh.append(delete_half_mirror.delete_half_menu_draw)
    delete_half_mirror.register_keymaps()

    # Edge Selection Tools — add entry to the Edit Mode Edge menu
    bpy.types.VIEW3D_MT_edit_mesh_edges.append(edge_select_menu_draw)

    # Poly Source — header polycount counters + Check Objects popover trigger
    global _ps_original_tool_header_draw
    _ps_original_tool_header_draw = bpy.types.VIEW3D_HT_tool_header.draw
    bpy.types.VIEW3D_HT_tool_header.draw = ps_tool_panel
    bpy.types.TOPBAR_HT_upper_bar.append(ps_header_panel)
    bpy.types.VIEW3D_MT_editor_menus.append(ps_view_header_left_panel)
    bpy.types.VIEW3D_HT_header.append(ps_view_header_right_panel)
    if _ps_bump_count_version not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_ps_bump_count_version)
    if _ps_bump_count_version not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_ps_bump_count_version)

    # Sub-panel order — build the preference list and apply saved/default order
    try:
        _init_panel_order()
    except KeyError:  # e.g. register() run by hand from the Text Editor
        pass


def unregister():
    import bpy.utils.previews

    bpy.types.VIEW3D_MT_transform_object.remove(pivot_menu_draw)
    bpy.types.VIEW3D_MT_edit_mesh_edges.remove(edge_select_menu_draw)
    bpy.types.VIEW3D_MT_edit_mesh.remove(delete_half_mirror.delete_half_menu_draw)
    delete_half_mirror.unregister_keymaps()
    thread_maker.cleanup()

    # Poly Source — restore original tool header draw and remove header hooks
    global _ps_original_tool_header_draw
    if _ps_original_tool_header_draw is not None:
        bpy.types.VIEW3D_HT_tool_header.draw = _ps_original_tool_header_draw
        _ps_original_tool_header_draw = None
    bpy.types.TOPBAR_HT_upper_bar.remove(ps_header_panel)
    bpy.types.VIEW3D_MT_editor_menus.remove(ps_view_header_left_panel)
    bpy.types.VIEW3D_HT_header.remove(ps_view_header_right_panel)
    for _h in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_post):
        if _ps_bump_count_version in _h:
            _h.remove(_ps_bump_count_version)

    if hasattr(bpy.types.Scene, "uvseam_settings"):
        del bpy.types.Scene.uvseam_settings
    if hasattr(bpy.types.Scene, "poly_source"):
        del bpy.types.Scene.poly_source
    if hasattr(bpy.types.Scene, "edge_select_tools"):
        del bpy.types.Scene.edge_select_tools
    if hasattr(bpy.types.Scene, "thread_settings"):
        del bpy.types.Scene.thread_settings
    if hasattr(bpy.types.Scene, "hole_maker_settings"):
        del bpy.types.Scene.hole_maker_settings
    if hasattr(bpy.types.Scene, "delete_half_settings"):
        del bpy.types.Scene.delete_half_settings

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

    for pcoll in preview_collections.values():
        bpy.utils.previews.remove(pcoll)
    preview_collections.clear()


if __name__ == "__main__":
    register()