"""Hole Maker – khoan lỗ tại các đỉnh đang chọn (có thể kèm côn countersink).

Mỗi đỉnh được chọn là tâm của một lỗ, hướng theo normal của đỉnh hoặc theo
3D cursor. Ý tưởng chức năng lấy từ addon "Hole Maker" của Tiemen Blankert;
phần code được viết lại hoàn toàn trên bmesh (xem blender_manifest.toml):

  * toạ độ đi qua matrix_world nên đúng với object bị xoay / scale / có parent,
    không cần "apply scale and rotation";
  * cutter dựng trực tiếp bằng bmesh, gộp thành MỘT mesh tạm; Boolean chạy qua
    modifier trên object tạm và lấy kết quả từ depsgraph, rồi ghi ngược vào
    edit-mesh — không bpy.ops, không đổi mode, không để lại collection;
  * object / mesh tạm luôn được dọn, kể cả khi lỗi.
"""

import bpy
import bmesh
from mathutils import Vector, Matrix
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

SOLVER_ITEMS = [
    ("FLOAT", "Float", "Nhanh, đủ cho hầu hết trường hợp"),
    ("EXACT", "Exact", "Chính xác, chậm hơn; xử lý được lỗ chồng lên nhau"),
    ("MANIFOLD", "Manifold", "Nhanh và bền, cần mesh kín (manifold)"),
]

DIRECTION_ITEMS = [
    ("NORMAL", "Normal", "Khoan theo normal của đỉnh"),
    ("CURSOR", "3D Cursor", "Khoan theo trục Z của 3D cursor"),
]

# Properties shared by the operator and the sidebar settings.
HOLE_PROPS = {
    "direction": EnumProperty(name="Hướng", items=DIRECTION_ITEMS, default="NORMAL"),
    "flip": BoolProperty(name="Đảo hướng", default=False),
    "solver": EnumProperty(name="Solver", items=SOLVER_ITEMS, default="FLOAT"),
    "diameter": FloatProperty(
        name="Đường kính", description="Đường kính lỗ",
        default=0.05, min=1e-5, unit="LENGTH", precision=4),
    "depth": FloatProperty(
        name="Chiều sâu", description="Độ sâu của lỗ tính từ bề mặt vào trong",
        default=0.2, min=1e-5, unit="LENGTH", precision=4),
    "segments": IntProperty(name="Số cạnh", default=32, min=3, max=256),
    "countersink": BoolProperty(
        name="Countersink", description="Thêm miệng côn ở bề mặt", default=False),
    "cs_diameter": FloatProperty(
        name="Đường kính miệng", description="Đường kính côn tại bề mặt",
        default=0.1, min=1e-5, unit="LENGTH", precision=4),
    "cs_depth": FloatProperty(
        name="Sâu côn", description="Độ sâu của côn tính từ bề mặt",
        default=0.03, min=1e-5, unit="LENGTH", precision=4),
    "rotation": FloatProperty(
        name="Xoay", description="Xoay lỗ quanh trục của nó",
        default=0.0, subtype="ANGLE", unit="ROTATION"),
    "max_holes": IntProperty(
        name="Tối đa", description="Số lỗ tối đa (đỉnh chọn đầu tiên theo thứ tự index)",
        default=64, min=1, max=10000),
}


class HOLEMAKER_PG_settings(bpy.types.PropertyGroup):
    pass


HOLEMAKER_PG_settings.__annotations__.update(HOLE_PROPS)


# ─── geometry ────────────────────────────────────────────────────────────────

def _frame(direction):
    """Rotation matrix taking +Z to ``direction``."""
    return Vector((0.0, 0.0, 1.0)).rotation_difference(direction).to_matrix().to_4x4()


def _add_solid(bm, matrix, segments, r_bottom, r_top, z0, z1):
    """A closed frustum along the local Z axis from ``z0`` to ``z1``."""
    depth = z1 - z0
    mid = Matrix.Translation((0.0, 0.0, (z0 + z1) / 2.0))
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=r_bottom, radius2=r_top, depth=depth, matrix=matrix @ mid,
    )


def build_cutters(sites, o):
    """Two cutter meshes (hole cylinders, countersink frusta) in world space.

    ``sites`` is a list of (position, outward direction) in world space.
    """
    r = o["diameter"] / 2.0
    over = max(o["diameter"], o["cs_diameter"] if o["countersink"] else 0.0) * 0.5
    holes = bmesh.new()
    cones = bmesh.new() if o["countersink"] else None
    r_cs = o["cs_diameter"] / 2.0
    slope = (r_cs - r) / o["cs_depth"] if o["countersink"] else 0.0

    for pos, outward in sites:
        m = Matrix.Translation(pos) @ _frame(outward) @ Matrix.Rotation(o["rotation"], 4, "Z")
        _add_solid(holes, m, o["segments"], r, r, -o["depth"], over)
        if cones is not None:
            # one straight slope, carried a little beyond the surface so the
            # cut is clean there
            _add_solid(cones, m, o["segments"], r, r_cs + over * slope,
                       -o["cs_depth"], over)

    out = []
    for bm in (holes, cones):
        if bm is None:
            continue
        mesh = bpy.data.meshes.new("HoleMaker_cutter")
        bm.to_mesh(mesh)
        bm.free()
        out.append(mesh)
    return out


def _boolean(context, target_mesh, matrix_world, cutter_mesh, solver):
    """``target_mesh`` minus ``cutter_mesh`` (world space) as a new Mesh."""
    collection = context.scene.collection
    target = bpy.data.objects.new("HoleMaker_target", target_mesh)
    target.matrix_world = matrix_world
    cutter = bpy.data.objects.new("HoleMaker_cutter", cutter_mesh)
    collection.objects.link(target)
    collection.objects.link(cutter)
    try:
        mod = target.modifiers.new("HoleMaker", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.operand_type = "OBJECT"
        mod.object = cutter
        mod.solver = solver
        if solver == "EXACT":
            mod.use_self = True  # holes may overlap each other
        context.view_layer.update()
        evaluated = target.evaluated_get(context.evaluated_depsgraph_get())
        return bpy.data.meshes.new_from_object(evaluated)
    finally:
        collection.objects.unlink(target)
        collection.objects.unlink(cutter)
        bpy.data.objects.remove(target)
        bpy.data.objects.remove(cutter)


def make_holes(context, obj, o, direction_world=None):
    """Cut the holes into ``obj`` (in Edit Mode); returns how many were made."""
    me = obj.data
    bm = bmesh.from_edit_mesh(me)
    bm.normal_update()
    matrix = obj.matrix_world
    normal_matrix = matrix.to_3x3().inverted_safe().transposed()

    sites = []
    for v in bm.verts:
        if not v.select or v.hide:
            continue
        if direction_world is not None:
            outward = direction_world.copy()
        else:
            outward = (normal_matrix @ v.normal).normalized()
            if outward.length < 1e-9:
                continue
        if o["flip"]:
            outward.negate()
        sites.append((matrix @ v.co, outward))
        if len(sites) >= o["max_holes"]:
            break
    if not sites:
        return 0

    work = bpy.data.meshes.new("HoleMaker_work")
    for material in me.materials:
        work.materials.append(material)
    bm.to_mesh(work)

    cutters = build_cutters(sites, o)
    try:
        for cutter_mesh in cutters:
            result = _boolean(context, work, matrix, cutter_mesh, o["solver"])
            bpy.data.meshes.remove(work)
            work = result
        bm.clear()
        bm.from_mesh(work)
        bm.normal_update()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
    finally:
        bpy.data.meshes.remove(work)
        for cutter_mesh in cutters:
            if cutter_mesh.users == 0:
                bpy.data.meshes.remove(cutter_mesh)
    return len(sites)


# ─── operator ────────────────────────────────────────────────────────────────

def _options(op):
    return {name: getattr(op, name) for name in HOLE_PROPS}


class MESH_OT_hole_maker(bpy.types.Operator):
    """Khoan lỗ tại các đỉnh đang chọn (mỗi đỉnh là tâm một lỗ)"""
    bl_idname = "mesh.hole_maker"
    bl_label = "Make Holes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and obj.type == "MESH" and obj.mode == "EDIT"

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "direction")
        layout.prop(self, "flip")
        layout.prop(self, "solver")
        col = layout.column(align=True)
        col.prop(self, "diameter")
        col.prop(self, "depth")
        col.prop(self, "segments")
        layout.prop(self, "countersink")
        if self.countersink:
            col = layout.column(align=True)
            col.prop(self, "cs_diameter")
            col.prop(self, "cs_depth")
        layout.prop(self, "rotation")
        layout.prop(self, "max_holes")

    def execute(self, context):
        o = _options(self)
        if o["countersink"] and o["cs_diameter"] <= o["diameter"]:
            self.report({"WARNING"}, "Đường kính miệng côn phải lớn hơn đường kính lỗ")
            o["countersink"] = False

        direction = None
        if o["direction"] == "CURSOR":
            direction = (context.scene.cursor.matrix.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()

        total = 0
        for obj in context.objects_in_mode_unique_data or [context.object]:
            if obj.type != "MESH":
                continue
            if obj.data.shape_keys:
                self.report({"WARNING"}, f"{obj.name}: có shape key — bỏ qua (hãy xoá shape key trước)")
                continue
            try:
                total += make_holes(context, obj, o, direction)
            except Exception as exc:
                self.report({"ERROR"}, f"{obj.name}: không khoan được: {exc}")
                return {"CANCELLED"} if total == 0 else {"FINISHED"}
        if total == 0:
            self.report({"WARNING"}, "Chưa chọn đỉnh nào — mỗi đỉnh được chọn là tâm một lỗ")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Đã khoan {total} lỗ")
        return {"FINISHED"}


MESH_OT_hole_maker.__annotations__.update(HOLE_PROPS)


# ─── UI ──────────────────────────────────────────────────────────────────────

def draw_hole_maker_ui(layout, context):
    s = context.scene.hole_maker_settings
    layout.label(text="Chọn đỉnh — mỗi đỉnh là tâm một lỗ:")
    layout.prop(s, "direction", expand=True)
    row = layout.row(align=True)
    row.prop(s, "flip")
    row.prop(s, "solver", text="")
    col = layout.column(align=True)
    col.prop(s, "diameter")
    col.prop(s, "depth")
    col.prop(s, "segments")
    layout.prop(s, "countersink")
    if s.countersink:
        col = layout.column(align=True)
        col.prop(s, "cs_diameter")
        col.prop(s, "cs_depth")
    row = layout.row(align=True)
    row.prop(s, "rotation")
    row.prop(s, "max_holes")

    row = layout.row()
    row.scale_y = 1.4
    op = row.operator(MESH_OT_hole_maker.bl_idname, text="Make Holes", icon="HOLDOUT_ON")
    for name in HOLE_PROPS:
        setattr(op, name, getattr(s, name))


classes = (HOLEMAKER_PG_settings, MESH_OT_hole_maker)
