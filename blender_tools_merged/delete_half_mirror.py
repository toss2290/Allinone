"""Delete Half & Mirror Selected.

Hai thao tác Edit Mode:
  * Delete Half     – xoá một nửa mesh theo trục X/Y/Z tính từ pivot
                      (ngược lại với Mirror modifier).
                      Không chọn gì  -> xoá một nửa của toàn bộ mesh.
                      Có chọn        -> chỉ xoá trong phần đang chọn.
  * Mirror Selected – nhân đôi phần đang chọn (không chọn gì = toàn bộ mesh)
                      và lật đối xứng qua mặt phẳng đi qua pivot.

Cả hai có chế độ HUD (phím tắt): hiện mặt phẳng + trục + chữ ngay trong
viewport, bấm X/Y/Z để chọn trục, F đổi nửa, Enter/LMB để áp dụng.
"""

import bpy
import bmesh
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from bpy_extras import view3d_utils
from mathutils import Vector, Matrix
from bpy.props import EnumProperty, BoolProperty, FloatProperty


AXIS_VECTORS = {
    "X": Vector((1.0, 0.0, 0.0)),
    "Y": Vector((0.0, 1.0, 0.0)),
    "Z": Vector((0.0, 0.0, 1.0)),
}

AXIS_COLORS = {
    "X": (1.0, 0.25, 0.30),
    "Y": (0.55, 0.85, 0.20),
    "Z": (0.25, 0.55, 1.00),
}

AXIS_ITEMS = [("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")]

PIVOT_ITEMS = [
    ("ORIGIN", "Object Origin", "Tính từ gốc (origin) của object"),
    ("CURSOR", "3D Cursor", "Tính từ vị trí 3D Cursor"),
    ("WORLD", "World Origin", "Tính từ gốc toạ độ thế giới (0, 0, 0)"),
    ("SELECTION", "Selection Median",
     "Tính từ điểm trung bình của các đỉnh đang chọn (không chọn = cả mesh)"),
]

SPACE_ITEMS = [
    ("LOCAL", "Local", "Dùng trục local của object"),
    ("GLOBAL", "Global", "Dùng trục toạ độ thế giới"),
]

SIDE_ITEMS = [
    ("NEGATIVE", "Âm (-)", "Xoá nửa phía âm của trục"),
    ("POSITIVE", "Dương (+)", "Xoá nửa phía dương của trục"),
]

PIVOT_LABELS = {k: label for k, label, _d in PIVOT_ITEMS}
PIVOT_ORDER = [k for k, _l, _d in PIVOT_ITEMS]


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _edit_objects(context):
    objs = context.objects_in_mode_unique_data
    return objs if objs is not None else []


def _poll_edit_mesh(context):
    return context.mode == "EDIT_MESH" and len(_edit_objects(context)) > 0


def _pivot_world(context, pivot, obj, bm):
    """Vị trí pivot trong toạ độ thế giới."""
    if pivot == "ORIGIN":
        return obj.matrix_world.translation.copy()
    if pivot == "CURSOR":
        return context.scene.cursor.location.copy()
    if pivot == "WORLD":
        return Vector((0.0, 0.0, 0.0))
    # SELECTION: trung bình các đỉnh đang chọn, không chọn thì lấy cả mesh
    coords = [v.co for v in bm.verts if v.select] or [v.co for v in bm.verts]
    if not coords:
        return obj.matrix_world.translation.copy()
    median = sum(coords, Vector()) / len(coords)
    return obj.matrix_world @ median


def _plane_local(context, obj, bm, axis, pivot, space):
    """Trả về (plane_co, plane_no) trong toạ độ local của object."""
    axis_vec = AXIS_VECTORS[axis]
    mat = obj.matrix_world
    plane_co = mat.inverted_safe() @ _pivot_world(context, pivot, obj, bm)

    if space == "LOCAL":
        plane_no = axis_vec.copy()
    else:
        # Pháp tuyến đổi sang local: dùng ma trận chuyển vị
        plane_no = (mat.transposed() @ axis_vec.to_4d()).to_3d()

    if plane_no.length == 0:
        return None, None
    plane_no.normalize()
    return plane_co, plane_no


# ──────────────────────────────────────────────────────────────────────────────
#  Logic lõi (dùng chung cho operator thường và operator HUD)
# ──────────────────────────────────────────────────────────────────────────────

def apply_delete_half(context, axis, side, pivot, space, fill, threshold=0.0001):
    """Xoá một nửa mesh.

    Từng object: nếu có đỉnh đang chọn thì chỉ cắt/xoá trong phần chọn,
    nếu không chọn gì thì cắt/xoá trên toàn bộ mesh.
    Trả về số object đã xử lý.
    """
    count = 0

    for obj in _edit_objects(context):
        if obj.type != "MESH":
            continue

        me = obj.data
        bm = bmesh.from_edit_mesh(me)

        plane_co, plane_no = _plane_local(context, obj, bm, axis, pivot, space)
        if plane_no is None:
            continue

        selected = [v for v in bm.verts if v.select]
        if selected:
            geom = (
                selected
                + [e for e in bm.edges if e.select]
                + [f for f in bm.faces if f.select]
            )
        else:
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]

        if not geom:
            continue

        # clear_outer = xoá phía dương, clear_inner = xoá phía âm
        result = bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=threshold,
            plane_co=plane_co,
            plane_no=plane_no,
            clear_inner=(side == "NEGATIVE"),
            clear_outer=(side == "POSITIVE"),
        )

        if fill:
            cut_edges = [
                e for e in result.get("geom_cut", [])
                if isinstance(e, bmesh.types.BMEdge) and e.is_valid
            ]
            if cut_edges:
                try:
                    filled = bmesh.ops.holes_fill(bm, edges=cut_edges, sides=len(cut_edges))
                    new_f = [f for f in filled.get("faces", []) if f.is_valid]
                    if new_f:
                        bmesh.ops.recalc_face_normals(bm, faces=new_f)
                except Exception:
                    pass

        bm.normal_update()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        count += 1

    return count


def apply_mirror(context, axis, pivot, space, merge, merge_dist, flip_normals):
    """Mirror phần đang chọn (không chọn gì = toàn bộ mesh).

    Trả về số object đã xử lý.
    """
    count = 0

    for obj in _edit_objects(context):
        if obj.type != "MESH":
            continue

        me = obj.data
        bm = bmesh.from_edit_mesh(me)

        sel_verts = [v for v in bm.verts if v.select]
        if sel_verts:
            geom = (
                sel_verts
                + [e for e in bm.edges if e.select]
                + [f for f in bm.faces if f.select]
            )
        else:
            # Không chọn gì thì mirror toàn bộ mesh
            sel_verts = bm.verts[:]
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        if not sel_verts:
            continue

        plane_co, n = _plane_local(context, obj, bm, axis, pivot, space)
        if n is None:
            continue

        # Ma trận phản xạ qua mặt phẳng (đi qua plane_co, pháp tuyến n)
        refl = Matrix((
            (1 - 2 * n.x * n.x, -2 * n.x * n.y, -2 * n.x * n.z),
            (-2 * n.y * n.x, 1 - 2 * n.y * n.y, -2 * n.y * n.z),
            (-2 * n.z * n.x, -2 * n.z * n.y, 1 - 2 * n.z * n.z),
        )).to_4x4()
        m = Matrix.Translation(plane_co) @ refl @ Matrix.Translation(-plane_co)

        dup = bmesh.ops.duplicate(bm, geom=geom)["geom"]
        new_verts = [e for e in dup if isinstance(e, bmesh.types.BMVert)]
        new_faces = [e for e in dup if isinstance(e, bmesh.types.BMFace)]

        bmesh.ops.transform(bm, matrix=m, verts=new_verts)

        if flip_normals and new_faces:
            bmesh.ops.reverse_faces(bm, faces=new_faces)

        if merge and merge_dist > 0:
            # weld only vertices lying on the mirror plane, so close-by vertices
            # elsewhere (small meshes) are never merged by accident
            nn = n.normalized()
            tol = merge_dist * 2.0
            targets = [v for v in [v for v in sel_verts if v.is_valid] + new_verts
                       if abs((v.co - plane_co).dot(nn)) <= tol]
            bmesh.ops.remove_doubles(bm, verts=targets, dist=merge_dist)

        for elem in dup:
            if elem.is_valid:
                elem.select_set(True)
        bm.select_flush_mode()

        bm.normal_update()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        count += 1

    return count


# ──────────────────────────────────────────────────────────────────────────────
#  Settings (lưu trên Scene, dùng cho sidebar và nhớ lại lựa chọn của HUD)
# ──────────────────────────────────────────────────────────────────────────────

class DELETEHALF_PG_settings(bpy.types.PropertyGroup):
    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default="X")
    side: EnumProperty(name="Xoá nửa", items=SIDE_ITEMS, default="NEGATIVE")
    pivot: EnumProperty(name="Pivot", items=PIVOT_ITEMS, default="ORIGIN")
    space: EnumProperty(name="Hệ trục", items=SPACE_ITEMS, default="LOCAL")
    fill: BoolProperty(
        name="Bịt mặt cắt",
        description="Tạo mặt để bịt kín chỗ vừa cắt",
        default=False,
    )
    mirror_merge: BoolProperty(
        name="Hàn đỉnh khi mirror",
        description="Hàn các đỉnh nằm sát mặt phẳng đối xứng với bản gốc",
        default=True,
    )
    mirror_flip_normals: BoolProperty(
        name="Lật normal bản sao",
        description="Đảo chiều mặt của bản mirror để normal hướng đúng",
        default=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Operator thường (nút trong sidebar / menu Mesh)
# ──────────────────────────────────────────────────────────────────────────────

class MESH_OT_delete_half(bpy.types.Operator):
    """Xoá một nửa mesh tính từ pivot. Không chọn gì = cả mesh, có chọn = chỉ phần chọn"""
    bl_idname = "mesh.delete_half"
    bl_label = "Delete Half"
    bl_options = {"REGISTER", "UNDO"}

    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default="X")
    side: EnumProperty(name="Xoá nửa", items=SIDE_ITEMS, default="NEGATIVE")
    pivot: EnumProperty(name="Pivot", items=PIVOT_ITEMS, default="ORIGIN")
    space: EnumProperty(name="Hệ trục", items=SPACE_ITEMS, default="LOCAL")
    fill: BoolProperty(
        name="Bịt mặt cắt",
        description="Tạo mặt để bịt kín chỗ vừa cắt",
        default=False,
    )
    threshold: FloatProperty(
        name="Ngưỡng",
        description="Khoảng cách dung sai quanh mặt phẳng cắt",
        default=0.0001, min=0.0, max=1.0, precision=5,
    )

    @classmethod
    def poll(cls, context):
        return _poll_edit_mesh(context)

    def execute(self, context):
        count = apply_delete_half(
            context, self.axis, self.side, self.pivot, self.space,
            self.fill, self.threshold,
        )
        if count == 0:
            self.report({"WARNING"}, "Không có mesh nào để xử lý")
            return {"CANCELLED"}
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "axis", expand=True)
        layout.prop(self, "side", expand=True)
        layout.prop(self, "pivot")
        layout.prop(self, "space", expand=True)
        layout.prop(self, "fill")
        layout.prop(self, "threshold")


class MESH_OT_mirror_selected(bpy.types.Operator):
    """Nhân đôi phần đang chọn (không chọn gì = tất cả) và lật đối xứng qua pivot"""
    bl_idname = "mesh.mirror_selected"
    bl_label = "Mirror Selected"
    bl_options = {"REGISTER", "UNDO"}

    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default="X")
    pivot: EnumProperty(name="Pivot", items=PIVOT_ITEMS, default="ORIGIN")
    space: EnumProperty(name="Hệ trục", items=SPACE_ITEMS, default="LOCAL")
    merge: BoolProperty(
        name="Hàn đỉnh",
        description="Hàn các đỉnh nằm sát mặt phẳng đối xứng với bản gốc",
        default=True,
    )
    merge_dist: FloatProperty(
        name="Khoảng hàn",
        default=0.001, min=0.0, max=1.0, precision=5,
    )
    flip_normals: BoolProperty(
        name="Lật normal bản sao",
        description="Đảo chiều mặt của bản mirror để normal hướng đúng",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        return _poll_edit_mesh(context)

    def execute(self, context):
        count = apply_mirror(
            context, self.axis, self.pivot, self.space,
            self.merge, self.merge_dist, self.flip_normals,
        )
        if count == 0:
            self.report({"WARNING"}, "Mesh trống, không có gì để mirror")
            return {"CANCELLED"}
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "axis", expand=True)
        layout.prop(self, "pivot")
        layout.prop(self, "space", expand=True)
        layout.prop(self, "flip_normals")
        layout.prop(self, "merge")
        row = layout.row()
        row.active = self.merge
        row.prop(self, "merge_dist")


# ──────────────────────────────────────────────────────────────────────────────
#  HUD: vẽ mặt phẳng + trục + chữ trong viewport
# ──────────────────────────────────────────────────────────────────────────────

def _plane_basis(normal):
    helper = Vector((0.0, 0.0, 1.0)) if abs(normal.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = normal.cross(helper).normalized()
    v = normal.cross(u).normalized()
    return u, v


def _window_region(context):
    """Region WINDOW và RegionView3D của 3D Viewport đang chạy HUD."""
    area = context.area
    if area is None or area.type != "VIEW_3D":
        return None, None
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    space = area.spaces.active
    rv3d = space.region_3d if space else None
    return region, rv3d


def _line_width(width):
    try:
        gpu.state.line_width_set(width)
    except Exception:
        pass


def _draw_batch(shader, kind, coords, color, width=None):
    if width is not None:
        _line_width(width)
    batch = batch_for_shader(shader, kind, {"pos": coords})
    shader.uniform_float("color", color)
    batch.draw(shader)


def _hud_draw_view(op):
    """POST_VIEW: mặt phẳng đối xứng, trục và mũi tên hướng nửa bị xoá."""
    try:
        p = op.h_pivot_w
        n = op.h_normal_w
        s = op.h_size
        col = AXIS_COLORS[op.h_axis]

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        shader.bind()

        u, v = _plane_basis(n)
        c = [p + (u * a + v * b) * s for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        _draw_batch(shader, "TRIS", [c[0], c[1], c[2], c[0], c[2], c[3]], (*col, 0.16))
        _draw_batch(shader, "LINE_STRIP", c + [c[0]], (*col, 0.85), 2.0)

        # 3 trục đi qua pivot, trục đang chọn nổi bật
        for a in ("X", "Y", "Z"):
            d = op.h_axes_w[a] * s * 0.7
            active = (a == op.h_axis)
            ac = AXIS_COLORS[a]
            _draw_batch(
                shader, "LINES", [p - d, p + d],
                (*ac, 1.0 if active else 0.45), 3.0 if active else 1.5,
            )

        # Nửa sẽ bị xoá: khối màu đỏ nằm về phía chuột
        if op.h_mode == "DELETE":
            sign = -1.0 if op.h_side == "NEGATIVE" else 1.0
            red = (1.0, 0.25, 0.25)
            far = [q + n * sign * s for q in c]

            tris = []
            for i in range(4):
                j = (i + 1) % 4
                tris += [c[i], c[j], far[j], c[i], far[j], far[i]]  # 4 mặt bên
            tris += [far[0], far[1], far[2], far[0], far[2], far[3]]  # mặt đáy
            tris += [c[0], c[1], c[2], c[0], c[2], c[3]]              # mặt cắt
            _draw_batch(shader, "TRIS", tris, (*red, 0.14))

            edges = []
            for i in range(4):
                j = (i + 1) % 4
                edges += [c[i], far[i], far[i], far[j]]
            _draw_batch(shader, "LINES", edges, (*red, 0.7), 1.5)

            # Mũi tên chỉ hướng nửa bị xoá
            tip = p + n * sign * s * 0.5
            _draw_batch(shader, "LINES", [p, tip], (*red, 1.0), 4.0)
            _draw_batch(shader, "POINTS", [tip], (*red, 1.0))

        _line_width(1.0)
        gpu.state.blend_set("NONE")
    except Exception:
        pass


def _hud_text(font, text, x, y, size, color):
    blf.size(font, size)
    w, _h = blf.dimensions(font, text)
    blf.color(font, *color)
    blf.position(font, x - w / 2.0, y, 0)
    blf.draw(font, text)
    return w


def _hud_draw_pixel(op):
    """POST_PIXEL: chữ HUD quanh pivot (giống kiểu MACHIN3 Symmetrize)."""
    try:
        context = bpy.context
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return

        p2 = view3d_utils.location_3d_to_region_2d(region, rv3d, op.h_pivot_w)
        if p2 is None:
            p2 = Vector((region.width / 2.0, region.height / 2.0))
        x = min(max(p2.x, 160.0), region.width - 160.0)
        y = min(max(p2.y, 160.0), region.height - 160.0)

        font = 0
        try:
            blf.enable(font, blf.SHADOW)
            blf.shadow(font, 3, 0.0, 0.0, 0.0, 0.9)
            blf.shadow_offset(font, 1, -1)
        except Exception:
            pass

        white = (1.0, 1.0, 1.0, 1.0)
        grey = (0.6, 0.6, 0.6, 1.0)
        blue = (0.35, 0.65, 1.0, 1.0)
        red = (1.0, 0.35, 0.35, 1.0)

        is_delete = op.h_mode == "DELETE"
        _hud_text(font, "Delete Half" if is_delete else "Mirror Selected",
                  x, y + 118, 24, white)

        # Dòng X Y Z, trục đang chọn có màu và to hơn
        step = 34
        for i, a in enumerate(("X", "Y", "Z")):
            active = (a == op.h_axis)
            c = (*AXIS_COLORS[a], 1.0) if active else grey
            _hud_text(font, a, x + (i - 1) * step, y + 86, 22 if active else 15, c)

        if is_delete:
            name = "Negative" if op.h_side == "NEGATIVE" else "Positive"
            _hud_text(font, f"Cut {name} {op.h_axis}", x, y - 118, 22, red)
            hint = ("Click on the side you want to cut" if op.h_follow
                    else "Side locked - press F to flip")
            _hud_text(font, hint, x, y - 140, 13, grey)
            fill_on = op.h_fill
            _hud_text(font, "Fill cut [B]: " + ("On" if fill_on else "Off"),
                      x, y - 168, 16, blue if fill_on else grey)
            _hud_text(font, "Follow mouse [M]: " + ("On" if op.h_follow else "Off"),
                      x, y - 188, 15, blue if op.h_follow else grey)
        else:
            _hud_text(font, f"Mirror across {op.h_axis}", x, y - 118, 22, grey)
            _hud_text(font, "Merge [B]: " + ("On" if op.h_merge else "Off"),
                      x, y - 146, 16, blue if op.h_merge else grey)
            _hud_text(font, "Flip normals [N]: " + ("On" if op.h_flip else "Off"),
                      x, y - 168, 16, blue if op.h_flip else grey)

        _hud_text(font, f"Pivot [P]: {PIVOT_LABELS[op.h_pivot]}", x, y - 216, 15, white)
        _hud_text(font, f"Space [L]: {'Local' if op.h_space == 'LOCAL' else 'Global'}",
                  x, y - 236, 15, white)

        scope = ("Selected part only" if op.h_has_selection else "Whole mesh")
        _hud_text(font, f"Target: {scope}", x, y - 264, 14, grey)

        if is_delete:
            keys = "X/Y/Z axis   LMB/Enter cut   RMB/Esc cancel"
        else:
            keys = "X/Y/Z axis   LMB/Enter mirror   RMB/Esc cancel"
        _hud_text(font, keys, x, y - 292, 13, grey)

        try:
            blf.disable(font, blf.SHADOW)
        except Exception:
            pass
    except Exception:
        pass


class _HudBase:
    """Operator modal dùng chung cho Delete Half / Mirror Selected."""
    bl_options = {"REGISTER", "UNDO"}
    h_mode = "DELETE"

    @classmethod
    def poll(cls, context):
        return _poll_edit_mesh(context)

    # ── trạng thái & preview ──────────────────────────────────────────────
    def _refresh(self, context):
        objs = [o for o in _edit_objects(context) if o.type == "MESH"]
        obj = context.edit_object if context.edit_object in objs else (objs[0] if objs else None)
        if obj is None:
            return
        bm = bmesh.from_edit_mesh(obj.data)
        mat3 = obj.matrix_world.to_3x3()

        self.h_pivot_w = _pivot_world(context, self.h_pivot, obj, bm)
        self.h_has_selection = any(
            v.select for o in objs for v in bmesh.from_edit_mesh(o.data).verts
        )

        axes = {}
        for a, vec in AXIS_VECTORS.items():
            d = (mat3 @ vec) if self.h_space == "LOCAL" else vec.copy()
            axes[a] = d.normalized() if d.length else vec.copy()
        self.h_axes_w = axes

        if self.h_space == "LOCAL":
            n = mat3.inverted_safe().transposed() @ AXIS_VECTORS[self.h_axis]
        else:
            n = AXIS_VECTORS[self.h_axis].copy()
        self.h_normal_w = n.normalized() if n.length else AXIS_VECTORS[self.h_axis].copy()

        dims = [max(o.dimensions) for o in objs if max(o.dimensions) > 0]
        self.h_size = max(max(dims) * 0.75, 0.1) if dims else 1.0

    def _mouse_side(self, context, event):
        """Phía của mặt phẳng nơi con trỏ chuột đang đứng ('POSITIVE'/'NEGATIVE').

        Chiếu pháp tuyến của mặt phẳng lên màn hình rồi xem chuột nằm về
        hướng nào so với pivot. Trả về None nếu đang nhìn dọc theo pháp
        tuyến (không phân biệt được hai phía) hoặc pivot nằm sau camera.
        """
        region, rv3d = _window_region(context)
        if region is None or rv3d is None:
            return None
        origin = view3d_utils.location_3d_to_region_2d(region, rv3d, self.h_pivot_w)
        tip = view3d_utils.location_3d_to_region_2d(
            region, rv3d, self.h_pivot_w + self.h_normal_w * self.h_size)
        if origin is None or tip is None:
            return None
        direction = tip - origin
        if direction.length < 4.0:
            return None
        mouse = Vector((event.mouse_x - region.x, event.mouse_y - region.y))
        return "POSITIVE" if (mouse - origin).dot(direction) > 0.0 else "NEGATIVE"

    def _follow_mouse(self, context, event):
        if self.h_mode != "DELETE" or not self.h_follow:
            return
        side = self._mouse_side(context, event)
        if side is not None:
            self.h_side = side

    def _status(self, context):
        if self.h_mode == "DELETE":
            text = ("Click the side to cut  |  X/Y/Z: axis  |  M: follow mouse  |  F: flip side  |  "
                    "B: fill  |  P: pivot  |  L: local/global  |  LMB/Enter: cut  |  RMB/Esc: cancel")
        else:
            text = ("X/Y/Z: axis  |  B: merge  |  N: flip normals  |  P: pivot  |  "
                    "L: local/global  |  LMB/Enter: mirror  |  RMB/Esc: cancel")
        context.workspace.status_text_set(text)

    def _finish(self, context):
        for attr in ("h_handler_view", "h_handler_pixel"):
            handler = getattr(self, attr, None)
            if handler is not None:
                try:
                    bpy.types.SpaceView3D.draw_handler_remove(handler, "WINDOW")
                except Exception:
                    pass
                setattr(self, attr, None)
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass
        if context.area:
            context.area.tag_redraw()

    # ── vòng đời operator ─────────────────────────────────────────────────
    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Chạy trong 3D Viewport")
            return {"CANCELLED"}

        s = context.scene.delete_half_settings
        self.h_axis = s.axis
        self.h_side = s.side
        self.h_pivot = s.pivot
        self.h_space = s.space
        self.h_fill = s.fill
        self.h_merge = s.mirror_merge
        self.h_flip = s.mirror_flip_normals
        self.h_follow = True  # nửa bị xoá đi theo vị trí chuột

        self._refresh(context)
        self._follow_mouse(context, event)

        self.h_handler_view = bpy.types.SpaceView3D.draw_handler_add(
            _hud_draw_view, (self,), "WINDOW", "POST_VIEW")
        self.h_handler_pixel = bpy.types.SpaceView3D.draw_handler_add(
            _hud_draw_pixel, (self,), "WINDOW", "POST_PIXEL")

        context.window_manager.modal_handler_add(self)
        self._status(context)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if context.area:
            context.area.tag_redraw()

        # Cho phép xoay/zoom/pan viewport khi HUD đang mở
        nav = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN",
               "TRACKPADZOOM", "NDOF_MOTION", "NDOF_BUTTON_MENU"}
        if (event.type in nav or event.type.startswith("NUMPAD_")
                and event.type != "NUMPAD_ENTER"):
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.alt:
            return {"PASS_THROUGH"}

        if event.type == "MOUSEMOVE":
            self._follow_mouse(context, event)
            return {"RUNNING_MODAL"}
        if event.value != "PRESS" or event.is_repeat:
            return {"RUNNING_MODAL"}

        key = event.type
        changed = True

        if key in {"X", "Y", "Z"}:
            if self.h_axis == key and self.h_mode == "DELETE" and not self.h_follow:
                self.h_side = "POSITIVE" if self.h_side == "NEGATIVE" else "NEGATIVE"
            self.h_axis = key
        elif key == "F" and self.h_mode == "DELETE":
            # Đổi nửa bằng tay và khoá lại, không đi theo chuột nữa
            self.h_follow = False
            self.h_side = "POSITIVE" if self.h_side == "NEGATIVE" else "NEGATIVE"
        elif key == "M" and self.h_mode == "DELETE":
            self.h_follow = not self.h_follow
        elif key == "B":
            if self.h_mode == "DELETE":
                self.h_fill = not self.h_fill
            else:
                self.h_merge = not self.h_merge
        elif key == "N" and self.h_mode == "MIRROR":
            self.h_flip = not self.h_flip
        elif key == "P":
            i = PIVOT_ORDER.index(self.h_pivot)
            self.h_pivot = PIVOT_ORDER[(i + 1) % len(PIVOT_ORDER)]
        elif key == "L":
            self.h_space = "GLOBAL" if self.h_space == "LOCAL" else "LOCAL"
        elif key in {"LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE"}:
            return self._confirm(context, event)
        elif key in {"RIGHTMOUSE", "ESC"}:
            self._finish(context)
            return {"CANCELLED"}
        else:
            changed = False

        if changed:
            self._refresh(context)
            self._follow_mouse(context, event)
        return {"RUNNING_MODAL"}

    def _confirm(self, context, event):
        # Lấy phía theo đúng vị trí chuột lúc bấm
        self._follow_mouse(context, event)

        s = context.scene.delete_half_settings
        s.axis = self.h_axis
        s.side = self.h_side
        s.pivot = self.h_pivot
        s.space = self.h_space
        s.fill = self.h_fill
        s.mirror_merge = self.h_merge
        s.mirror_flip_normals = self.h_flip

        self._finish(context)

        # Chép lựa chọn trong HUD sang property của operator rồi chạy execute().
        # Nhờ vậy Blender hiện bảng "Adjust Last Operation" ở góc dưới bên trái
        # và có thể chỉnh lại / Repeat Last sau khi cắt xong.
        self.axis = self.h_axis
        self.pivot = self.h_pivot
        self.space = self.h_space
        if self.h_mode == "DELETE":
            self.side = self.h_side
            self.fill = self.h_fill
        else:
            self.merge = self.h_merge
            self.flip_normals = self.h_flip
        return self.execute(context)

    def cancel(self, context):
        self._finish(context)


class MESH_OT_delete_half_hud(_HudBase, bpy.types.Operator):
    """Delete Half với HUD trong viewport (X/Y/Z chọn trục, click phía muốn cắt, Enter áp dụng)"""
    bl_idname = "mesh.delete_half_hud"
    bl_label = "Delete Half"
    h_mode = "DELETE"

    # Các property này để bảng "Adjust Last Operation" hiện ra sau khi cắt
    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default="X")
    side: EnumProperty(name="Xoá nửa", items=SIDE_ITEMS, default="NEGATIVE")
    pivot: EnumProperty(name="Pivot", items=PIVOT_ITEMS, default="ORIGIN")
    space: EnumProperty(name="Hệ trục", items=SPACE_ITEMS, default="LOCAL")
    fill: BoolProperty(
        name="Bịt mặt cắt",
        description="Tạo mặt để bịt kín chỗ vừa cắt",
        default=False,
    )
    threshold: FloatProperty(
        name="Ngưỡng",
        description="Khoảng cách dung sai quanh mặt phẳng cắt",
        default=0.0001, min=0.0, max=1.0, precision=5,
    )

    def execute(self, context):
        count = apply_delete_half(
            context, self.axis, self.side, self.pivot, self.space,
            self.fill, self.threshold,
        )
        if count == 0:
            self.report({"WARNING"}, "Không có mesh nào để xử lý")
            return {"CANCELLED"}
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "axis", expand=True)
        layout.prop(self, "side", expand=True)
        layout.prop(self, "pivot")
        layout.prop(self, "space", expand=True)
        layout.prop(self, "fill")
        layout.prop(self, "threshold")


class MESH_OT_mirror_selected_hud(_HudBase, bpy.types.Operator):
    """Mirror Selected với HUD trong viewport (X/Y/Z chọn trục, Enter áp dụng)"""
    bl_idname = "mesh.mirror_selected_hud"
    bl_label = "Mirror Selected"
    h_mode = "MIRROR"

    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default="X")
    pivot: EnumProperty(name="Pivot", items=PIVOT_ITEMS, default="ORIGIN")
    space: EnumProperty(name="Hệ trục", items=SPACE_ITEMS, default="LOCAL")
    merge: BoolProperty(
        name="Hàn đỉnh",
        description="Hàn các đỉnh nằm sát mặt phẳng đối xứng với bản gốc",
        default=True,
    )
    merge_dist: FloatProperty(
        name="Khoảng hàn",
        default=0.001, min=0.0, max=1.0, precision=5,
    )
    flip_normals: BoolProperty(
        name="Lật normal bản sao",
        description="Đảo chiều mặt của bản mirror để normal hướng đúng",
        default=True,
    )

    def execute(self, context):
        count = apply_mirror(
            context, self.axis, self.pivot, self.space,
            self.merge, self.merge_dist, self.flip_normals,
        )
        if count == 0:
            self.report({"WARNING"}, "Mesh trống, không có gì để mirror")
            return {"CANCELLED"}
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "axis", expand=True)
        layout.prop(self, "pivot")
        layout.prop(self, "space", expand=True)
        layout.prop(self, "flip_normals")
        layout.prop(self, "merge")
        row = layout.row()
        row.active = self.merge
        row.prop(self, "merge_dist")


# ──────────────────────────────────────────────────────────────────────────────
#  Sidebar UI + menu + phím tắt
# ──────────────────────────────────────────────────────────────────────────────

def draw_delete_half_ui(layout, context):
    s = context.scene.delete_half_settings

    layout.prop(s, "pivot", text="Pivot")
    layout.prop(s, "space", expand=True)
    layout.prop(s, "fill")

    layout.label(text="Xoá nửa (không chọn = cả mesh, có chọn = phần chọn):")
    col = layout.column(align=True)
    col.scale_y = 1.2
    for axis in ("X", "Y", "Z"):
        row = col.row(align=True)
        for side, sign in (("NEGATIVE", "-"), ("POSITIVE", "+")):
            op = row.operator(MESH_OT_delete_half.bl_idname, text=f"{sign}{axis}")
            op.axis = axis
            op.side = side
            op.pivot = s.pivot
            op.space = s.space
            op.fill = s.fill

    layout.separator()
    layout.label(text="Mirror phần đang chọn (không chọn = tất cả):")
    layout.prop(s, "mirror_merge")
    row = layout.row(align=True)
    row.scale_y = 1.2
    for axis in ("X", "Y", "Z"):
        op = row.operator(MESH_OT_mirror_selected.bl_idname, text=axis)
        op.axis = axis
        op.pivot = s.pivot
        op.space = s.space
        op.merge = s.mirror_merge
        op.flip_normals = s.mirror_flip_normals

    layout.separator()
    layout.label(text="HUD trong viewport (phím tắt):")
    row = layout.row(align=True)
    row.operator(MESH_OT_delete_half_hud.bl_idname, text="Delete Half  Alt+X", icon="MOD_MIRROR")
    row = layout.row(align=True)
    row.operator(MESH_OT_mirror_selected_hud.bl_idname, text="Mirror  Shift+Alt+X", icon="MOD_MIRROR")


def delete_half_menu_draw(self, context):
    self.layout.separator()
    self.layout.operator_context = "INVOKE_REGION_WIN"
    self.layout.operator(MESH_OT_delete_half_hud.bl_idname, text="Delete Half")
    self.layout.operator(MESH_OT_mirror_selected_hud.bl_idname, text="Mirror Selected")


addon_keymaps = []


def register_keymaps():
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon if wm else None
    if kc is None:
        return
    km = kc.keymaps.new(name="Mesh", space_type="EMPTY")
    kmi = km.keymap_items.new(MESH_OT_delete_half_hud.bl_idname, "X", "PRESS", alt=True)
    addon_keymaps.append((km, kmi))
    kmi = km.keymap_items.new(
        MESH_OT_mirror_selected_hud.bl_idname, "X", "PRESS", alt=True, shift=True)
    addon_keymaps.append((km, kmi))


def unregister_keymaps():
    for km, kmi in addon_keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    addon_keymaps.clear()


classes = (
    DELETEHALF_PG_settings,
    MESH_OT_delete_half,
    MESH_OT_mirror_selected,
    MESH_OT_delete_half_hud,
    MESH_OT_mirror_selected_hud,
)
