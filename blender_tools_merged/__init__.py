"""
Blender All-in-One Tools
Merged from 4 tools:
  1. Freestyle Wireframe & Rest on Ground
  2. UV Mesh Creator
  3. Material from UV Seams
  4. Quick Lattice
Compatible with: Blender 5.2+
"""

bl_info = {
    "name": "All-in-One Tools",
    "author": "All-in-One Tools",
    "version": (1, 0, 0),
    "blender": (5, 1, 0),
    "location": "View3D > Sidebar > All-in-One Tools  |  UV Editor > Sidebar > UV Mesh",
    "description": "Freestyle wireframe rendering, rest-on-ground, UV mesh creation, "
                   "material-from-UV-seams, and quick lattice tools in one add-on",
    "category": "3D View",
}

import bpy
import bmesh
import os
import random
import colorsys
from collections import defaultdict
from mathutils import Vector
from bpy.props import BoolProperty, EnumProperty
from bpy_extras.view3d_utils import region_2d_to_vector_3d, region_2d_to_origin_3d


# ══════════════════════════════════════════════════════════════════════════════
#  Icon registry (UV Mesh Creator)
# ══════════════════════════════════════════════════════════════════════════════

preview_collections = {}

def _get_icon_id():
    pcoll = preview_collections.get("main")
    if pcoll and "uv_mesh_icon" in pcoll:
        return pcoll["uv_mesh_icon"].icon_id
    return 0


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

    EPS = 1e-6
    for face in selected_faces:
        fi = face_to_id[face]
        for edge in face.edges:
            for adj_face in edge.link_faces:
                if adj_face not in face_to_id:
                    continue
                ev = set(edge.verts)
                f_uvs = {loop.vert: loop[uv_layer].uv.copy()
                         for loop in face.loops if loop.vert in ev}
                a_uvs = {loop.vert: loop[uv_layer].uv.copy()
                         for loop in adj_face.loops if loop.vert in ev}
                shared = ev & set(f_uvs) & set(a_uvs)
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

    for edge in bm.edges:
        linked = [f for f in edge.link_faces if f in all_selected]
        if len(linked) == 1:
            edge.select = True
        elif len(linked) == 2:
            f1, f2 = linked
            ev = set(edge.verts)
            f1_uvs = {loop.vert: loop[uv_layer].uv.copy()
                      for loop in f1.loops if loop.vert in ev}
            f2_uvs = {loop.vert: loop[uv_layer].uv.copy()
                      for loop in f2.loops if loop.vert in ev}
            shared = ev & set(f1_uvs) & set(f2_uvs)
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
            for mod in linestyle.color_modifiers:
                linestyle.color_modifiers.remove(mod)
            color_mod = linestyle.color_modifiers.new(name="GradientColor", type='ALONG_STROKE')
            color_mod.color_ramp.interpolation = 'LINEAR'
            ramp = color_mod.color_ramp
            ramp.elements[0].color = (*self.gradient_color_start, 1.0)
            ramp.elements[1].color = (*self.gradient_color_end,   1.0)
        else:
            linestyle.color = self.line_color

        for obj in context.selected_objects:
            if obj.type == 'MESH':
                context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode='EDIT')
                bpy.ops.mesh.select_all(action='SELECT')
                bpy.ops.mesh.mark_freestyle_edge(clear=False)
                bpy.ops.object.mode_set(mode='OBJECT')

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

    for i, island in enumerate(islands):
        color    = _pick_color(i, len(islands), settings.color_mode, settings.fixed_color)
        mat_name = f"{settings.base_name}_{i + 1:03d}"

        if mat_name in bpy.data.materials and settings.reuse_existing:
            mat = bpy.data.materials[mat_name]
        else:
            mat = _make_material(mat_name, color)

        mat_slots = list(mesh.materials)
        if mat not in mat_slots:
            mesh.materials.append(mat)
            mat_index = len(mesh.materials) - 1
        else:
            mat_index = mat_slots.index(mat)

        if mat_index < 0:
            continue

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

    mouseX = 0.0
    initial_pos_x = 0.0
    sym_count = 0.0
    sym_axis = 0
    initial_sym_axis = 0
    initial_sym_count = 0
    offset_obj = "Empty"
    selection = "Empty"
    senitivity = 0.01
    modkey = 0

    def setup_lattice(self, context, selection):
        if selection != []:
            if context.mode == 'OBJECT':
                verts = selection.data.vertices
                vert_positions = [
                    vert.co @ selection.matrix_world for vert in verts]
                rotation = bpy.data.objects[selection.name].rotation_euler

            elif context.mode == 'EDIT_MESH':
                bm_local = lattice_get_bmesh()
                minimum = Vector()
                maximum = Vector()
                mode = lattice_get_mode()
                selectionMode = (
                    tuple(bpy.context.scene.tool_settings.mesh_select_mode))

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
        obj = bpy.data.objects[lattice.name[:-8]]
        bpy.data.objects[lattice.name].select_set(False)
        bpy.data.objects[obj.name].select_set(True)
        bpy.context.view_layer.objects.active = obj

        # Blender 5.x always uses the modern modifier_apply signature
        # (the pre-2.90 apply_as='DATA' fallback no longer applies here)
        bpy.ops.object.modifier_apply(modifier="Lattice")

        # Remove the vertex group
        vg = obj.vertex_groups.get("lattice_group")
        if vg != None:
            obj.vertex_groups.remove(vg)

        # Remove the lattice
        bpy.data.objects[obj.name].select_set(False)
        bpy.data.objects.remove(bpy.data.objects[lattice.name])
        bpy.data.objects[obj.name].select_set(True)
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

    def execute(self, context):
        selection = bpy.context.active_object
        if selection.name.endswith(".Lattice"):
            self.apply_lattice(context, selection)
        elif self.get_lattice(context, selection):
            lattice = bpy.context.active_object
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

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("mesh.quick_lattice", icon='MOD_LATTICE')

        layout.separator()
        layout.label(text="Resolution:")
        row = layout.row(align=True)
        row.operator("mesh.lattice_resolution_2x2x2", text="2x2x2")
        row.operator("mesh.lattice_resolution_3x3x3", text="3x3x3")
        row.operator("mesh.lattice_resolution_4x4x4", text="4x4x4")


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


# ══════════════════════════════════════════════════════════════════════════════
#  Register / Unregister
# ══════════════════════════════════════════════════════════════════════════════

classes = [
    # Property groups — must be registered before Operators & Panels
    UVSEAM_PG_settings,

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

    # Panels
    TOOLS_PT_main,
    TOOLS_PT_wireframe,
    TOOLS_PT_uvmesh,
    TOOLS_PT_uvseam,
    TOOLS_PT_lattice,
    UVMESH_PT_panel_uv,
]


def register():
    import bpy.utils.previews

    # Icon for UV Mesh Creator — silently skipped if the PNG isn't present
    pcoll     = bpy.utils.previews.new()
    icon_dir  = os.path.join(os.path.dirname(__file__), "icons")
    icon_path = os.path.join(icon_dir, "op_meshtex_create.png")
    if os.path.exists(icon_path):
        pcoll.load("uv_mesh_icon", icon_path, 'IMAGE')
    preview_collections["main"] = pcoll

    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.uvseam_settings = bpy.props.PointerProperty(type=UVSEAM_PG_settings)


def unregister():
    import bpy.utils.previews

    if hasattr(bpy.types.Scene, "uvseam_settings"):
        del bpy.types.Scene.uvseam_settings

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

    for pcoll in preview_collections.values():
        bpy.utils.previews.remove(pcoll)
    preview_collections.clear()


if __name__ == "__main__":
    register()