"""Add Thread – tạo ren (thread) từ vùng chọn mặt hình trụ.

Chọn một dải mặt quad dạng ống (hai vòng biên khép kín, cùng số đỉnh) rồi chạy
Add Thread: dải mặt được thay bằng một đường ren xoắn ốc nối liền vào hai vòng
biên, không cần hàn đỉnh.

Chức năng và bộ tham số (Threads, Depth, Fade, Bottom Flank / Crest / Top Flank
/ Root) lấy ý tưởng từ toán tử "Add Thread" của MACHIN3tools (GPL-3.0); phần
code được viết lại hoàn toàn (xem blender_manifest.toml):

  * mỗi cột đỉnh nằm ở góc của đúng một đỉnh trên vòng biên dưới; các hàng đỉnh
    chạy dọc theo đường xoắn ốc, nên profile ren được giữ nguyên qua từng vòng;
  * hai đầu được "fade": bán kính chuyển dần về bán kính của vòng biên, nên
    ren ăn khớp chính xác với phần mesh còn lại;
  * hướng ren tự nhận từ normal của vùng chọn (normal hướng vào trong = ren
    trong / lỗ), có thể chọn tay; có ren trái.
"""

import math

import bpy
import bmesh
from mathutils import Vector
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

TYPE_ITEMS = [
    ("AUTO", "Auto", "Nhận từ normal: hướng ra ngoài = ren ngoài, hướng vào trong = ren trong"),
    ("EXTERNAL", "External", "Ren ngoài (bu-lông): ren ăn vào trong từ bán kính vùng chọn"),
    ("INTERNAL", "Internal", "Ren trong (đai ốc / lỗ): ren ăn ra ngoài từ bán kính vùng chọn"),
]

THREAD_PROPS = {
    "loops": IntProperty(name="Threads", description="Số vòng ren", default=4, min=1, max=500),
    "depth": FloatProperty(
        name="Depth", description="Độ sâu ren, % của bán kính",
        default=5.0, min=0.0, max=100.0, subtype="PERCENTAGE"),
    "fade": FloatProperty(
        name="Fade", description="% của một vòng xoắn dùng để ren mờ dần về mặt trụ phẳng ở mỗi đầu",
        default=15.0, min=0.0, max=100.0, subtype="PERCENTAGE"),
    "h1": FloatProperty(name="Bottom Flank", default=0.2, min=0.0, step=0.1),
    "h2": FloatProperty(name="Crest", default=0.05, min=0.0, step=0.1),
    "h3": FloatProperty(name="Top Flank", default=0.2, min=0.0, step=0.1),
    "h4": FloatProperty(name="Root", default=0.05, min=0.0, step=0.1),
    "thread_type": EnumProperty(name="Loại", items=TYPE_ITEMS, default="AUTO"),
    "left_handed": BoolProperty(name="Ren trái", default=False),
    "tri_ends": BoolProperty(
        name="Chia quad đầu ren",
        description="Chia mặt n-gon ở chỗ ren bắt đầu / kết thúc thành các quad (tắt = giữ n-gon)",
        default=True),
}


# Live update: the sidebar values re-run the last Add Thread (undo it, redo it
# with the new values) as long as it is still the last operator.
_live = {"pending": False, "override": None}
_stats = {"failed": 0}   # faces make_thread could not create (duplicate / invalid)


def cleanup():
    """Cancel a pending live-update timer (called on unregister)."""
    _live["pending"] = False
    _live["override"] = None
    if bpy.app.timers.is_registered(_redo):
        bpy.app.timers.unregister(_redo)


def _last_is_thread(context):
    ops = context.window_manager.operators
    return bool(ops) and ops[-1].bl_idname == "MESH_OT_add_thread"


def _redo():
    """Timer callback: undo the last Add Thread and run it again with the sidebar's values."""
    _live["pending"] = False
    override, _live["override"] = _live["override"], None
    if override is None:
        return None
    try:
        with bpy.context.temp_override(**override):
            if bpy.context.mode != "EDIT_MESH" or not _last_is_thread(bpy.context):
                return None
            s = bpy.context.scene.thread_settings
            props = {name: getattr(s, name) for name in THREAD_PROPS}
            bpy.ops.ed.undo()
            # undo=True: the new thread gets its own undo step, so the next
            # redo again undoes exactly this one
            bpy.ops.mesh.add_thread("EXEC_DEFAULT", True, **props)
    except Exception as exc:  # the live preview must never break editing
        print("Add Thread: live update failed:", exc)
    return None


def _settings_changed(self, context):
    if not self.live or context.mode != "EDIT_MESH" or not _last_is_thread(context):
        return
    area = context.area
    _live["override"] = {
        "window": context.window, "area": area,
        "region": next((r for r in area.regions if r.type == "WINDOW"), context.region),
    } if area else None
    if not _live["pending"] and _live["override"] is not None:
        _live["pending"] = True
        bpy.app.timers.register(_redo, first_interval=0.0)


class THREAD_PG_settings(bpy.types.PropertyGroup):
    live: BoolProperty(
        name="Cập nhật trực tiếp",
        description="Kéo thanh trượt thì ren vừa tạo được dựng lại ngay (chỉ khi nó là thao tác cuối cùng)",
        default=True)


THREAD_PG_settings.__annotations__.update({
    name: prop.function(**dict(prop.keywords, update=_settings_changed))
    for name, prop in THREAD_PROPS.items()
})


# ─── selection analysis ──────────────────────────────────────────────────────

class ThreadError(Exception):
    pass


def _boundary_loops(faces):
    """The boundary of a face selection as closed vertex loops."""
    chosen = set(faces)
    adjacency = {}
    for face in faces:
        for edge in face.edges:
            if sum(1 for f in edge.link_faces if f in chosen) == 1:
                a, b = edge.verts
                adjacency.setdefault(a, []).append(b)
                adjacency.setdefault(b, []).append(a)
    if any(len(n) != 2 for n in adjacency.values()):
        raise ThreadError("vùng chọn không phải một dải ống (biên bị rẽ nhánh)")

    loops, seen = [], set()
    for start in adjacency:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adjacency[cur] if n != prev]
            nxt = nxt[0] if nxt else None
            if nxt is None or nxt == start:
                break
            if nxt in seen:
                raise ThreadError("vòng biên không khép kín")
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        loops.append(loop)
    return loops


def _center(verts):
    return sum((v.co for v in verts), Vector()) / len(verts)


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _profile(o, pitch):
    """Thread profile over one pitch: [(z, q)], q = 1 at the root, 0 at the crest.

    It starts on the crest, so the first row of every turn keeps the selection's
    radius: the row shared with the next turn never moves, and the flat strips
    at both ends have a straight edge to attach to.
    """
    h1, h2, h3, h4 = o["h1"], o["h2"], o["h3"], o["h4"]
    total = h1 + h2 + h3 + h4
    if total <= 0.0:
        raise ThreadError("tổng Bottom Flank + Crest + Top Flank + Root phải lớn hơn 0")
    k = pitch / total
    z2, z3, z4 = h2 * k, (h2 + h3) * k, (h2 + h3 + h4) * k
    candidates = [(0.0, 0.0), (z2, 0.0), (z3, 1.0), (z4, 1.0)]
    eps = pitch * 1e-6
    points = []
    for z, q in candidates:
        if points and abs(z - points[-1][0]) < eps and abs(q - points[-1][1]) < 1e-9:
            continue  # same point twice
        points.append((z, q))
    if abs(points[-1][0] - pitch) < eps and points[-1][1] == 0.0:
        points.pop()  # it is the next turn's first point
    if len(points) < 2:
        raise ThreadError("profile ren suy biến — tăng các giá trị Flank / Crest")
    return points


# ─── core ────────────────────────────────────────────────────────────────────

def make_thread(bm, faces, o):
    """Replace the cylindrical ``faces`` of ``bm`` with a thread; returns new faces."""
    if len(faces) < 4 or any(len(f.verts) != 4 for f in faces):
        raise ThreadError("hãy chọn dải mặt quad hình trụ (chỉ gồm mặt 4 cạnh)")
    loops = _boundary_loops(faces)
    if len(loops) != 2:
        raise ThreadError("vùng chọn phải có đúng hai vòng biên khép kín")
    ring1, ring2 = loops
    n = len(ring1)
    if n != len(ring2) or n < 5:
        raise ThreadError("hai vòng biên phải có cùng số đỉnh (tối thiểu 5)")

    c1, c2 = _center(ring1), _center(ring2)
    axis = c2 - c1
    height = axis.length
    if height < 1e-9:
        raise ThreadError("hai vòng biên trùng nhau")
    axis /= height

    def radial(v):
        d = v.co - c1
        return d - axis * d.dot(axis)

    e1 = radial(ring1[0])
    if e1.length < 1e-9:
        raise ThreadError("vòng biên suy biến")
    e1.normalize()
    e2 = axis.cross(e1)

    def angle(v):
        d = radial(v)
        return math.atan2(d.dot(e2), d.dot(e1)) % (2.0 * math.pi)

    angle_of = angle
    ring1 = sorted(ring1, key=angle)
    theta = [angle(v) for v in ring1]

    angles2 = [(angle(v), v) for v in ring2]
    ring2_sorted = []
    for t in theta:
        best = min(angles2, key=lambda av: abs((av[0] - t + math.pi) % (2.0 * math.pi) - math.pi))
        ring2_sorted.append(best[1])
    if len(set(ring2_sorted)) != n:
        raise ThreadError("hai vòng biên không thẳng hàng theo góc (bị xoắn)")
    ring2 = ring2_sorted

    r1 = [radial(v).length for v in ring1]
    r2 = [radial(v).length for v in ring2]
    mean_r = (sum(r1) + sum(r2)) / (2.0 * n)

    # which way is "out": from the selected faces' own normals
    bias = 0.0
    for f in faces:
        d = f.calc_center_median() - c1
        bias += f.normal.dot(d - axis * d.dot(axis))
    outward = 1.0 if bias >= 0.0 else -1.0
    kind = o["thread_type"]
    if kind == "AUTO":
        sign = -1.0 if outward > 0 else 1.0     # external threads cut inwards
    else:
        sign = -1.0 if kind == "EXTERNAL" else 1.0
    depth = o["depth"] / 100.0 * mean_r
    loops = o["loops"]
    pitch = height / (loops + 1)      # the last pitch is spent on the end strips
    profile = _profile(o, pitch)
    m = len(profile)
    z_row = [p[0] for p in profile]
    q_row = [p[1] for p in profile]
    total_cols = loops * n            # columns of the helix proper
    falloff = o["fade"] / 100.0 * n   # columns over which the relief grows / dies away

    # fraction of a turn at each column; left-handed = the mirror image
    mirror = o["left_handed"]
    frac = [((-1.0 if mirror else 1.0) * (angle_of(v) - angle_of(ring1[0]))) % (2.0 * math.pi) / (2.0 * math.pi)
            for v in ring1]
    if mirror:
        order = sorted(range(n), key=lambda i: frac[i])
        ring1 = [ring1[i] for i in order]
        ring2 = [ring2[i] for i in order]
        r1 = [r1[i] for i in order]
        r2 = [r2[i] for i in order]
        frac = [frac[i] for i in order]
    dirs = [radial(v).normalized() for v in ring1]
    for i in range(n):
        if bm.edges.get((ring1[i], ring1[(i + 1) % n])) is None \
                or bm.edges.get((ring2[i], ring2[(i + 1) % n])) is None:
            raise ThreadError("vòng biên không phải một vòng tròn đơn giản")

    def relief(u):
        """0 at the two ends of the helix, 1 in the middle (``fade`` = how long the ramps are)."""
        if falloff <= 1e-9:
            return 1.0
        return _smoothstep(min(u, total_cols - u) / falloff)

    # delete the selection, keeping the boundary vertices (and edges)
    boundary = set(ring1) | set(ring2)
    inner = {v for f in faces for v in f.verts} - boundary
    keep_edges = {bm.edges.get((ring[i], ring[(i + 1) % n])) for ring in (ring1, ring2) for i in range(n)}
    inner_edges = {e for f in faces for e in f.edges} - keep_edges
    material = faces[0].material_index
    smooth = faces[0].smooth
    bmesh.ops.delete(bm, geom=list(faces), context="FACES_ONLY")
    # what is left of the selection's inside: edges no face uses any more, then vertices
    loose = [e for e in inner_edges if e.is_valid and not e.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="EDGES")
    inner = [v for v in inner if v.is_valid]
    if inner:
        bmesh.ops.delete(bm, geom=inner, context="VERTS")

    # Helix vertices V(u, j): column u along the helix (n per turn), profile row j.
    # Row m of column u is row 0 one turn further on, so every profile row is a
    # single helix and the bands between them are plain quads.
    cache = {}
    last = (loops + 1) * n            # column where the extended row 0 meets the top ring

    # The first / last row 0 vertex does not sit on the boundary ring any more: it
    # is lifted off ring1[0] (lowered from ring2[0]) by one column's rise, so the
    # strip next to the ring starts / ends as a clean quad and row 0 begins / ends
    # parallel to the ring. The ring vertex then joins the seam wall as its own
    # ladder point. If the profile leaves no room for it, fall back to merging.
    z_lo = min(pitch * frac[1], 0.5 * z_row[1])
    sep_b = z_lo > pitch * 1e-4
    gap_hi = min(pitch * (1.0 - frac[n - 1]), 0.5 * (pitch - z_row[m - 1]))
    sep_t = gap_hi > pitch * 1e-4
    z_hi = pitch * (loops + 1) - gap_hi

    def vert(u, j):
        if j == m:
            u, j = u + n, 0
        if u == 0 and j == 0 and not sep_b:
            return ring1[0]
        if u == last and j == 0 and not sep_t:
            return ring2[0]
        key = (u, j)
        if key not in cache:
            i = u % n
            z = pitch * (u // n + frac[i]) + z_row[j]
            if j == 0 and u == 0:
                z = z_lo
            elif j == 0 and u == last:
                z = z_hi
            base = r1[i] + (r2[i] - r1[i]) * (z / height)
            shift = 0.0
            if q_row[j] and u <= total_cols:
                shift = sign * depth * q_row[j] * relief(u)
            cache[key] = bm.verts.new(c1 + axis * z + dirs[i] * (base + shift))
        return cache[key]

    new_faces = []
    sharp_pairs = []
    walls = []
    _stats["failed"] = 0

    def add(vs, wall=False):
        clean = []
        for v in vs:
            if not clean or v is not clean[-1]:
                clean.append(v)
        if len(clean) > 1 and clean[0] is clean[-1]:
            clean.pop()
        if len(clean) < 3:
            return
        try:
            face = bm.faces.new(clean)
        except ValueError:
            _stats["failed"] += 1
            return
        face.material_index = material
        new_faces.append(face)
        if wall and len(clean) > 4:
            walls.append(face)

    # the thread: bands between neighbouring rows
    for u in range(total_cols):
        for j in range(m):
            add([vert(u, j), vert(u + 1, j), vert(u + 1, j + 1), vert(u, j + 1)])
            sharp_pairs.append((vert(u, j), vert(u + 1, j)))

    # bottom: a strip from the ring up to the first row (it grows from nothing),
    # closed at the seam by one wall that follows the profile
    for i in range(n - 1):
        add([ring1[i], ring1[i + 1], vert(i + 1, 0), vert(i, 0)])
    tri = o["tri_ends"]

    # bottom seam wall: ring edge E - ring1[0] and the profile ladder on one side,
    # A (the last strip vertex) on the other. As one n-gon it is the closed cycle
    #   E, P0 .. P(L-1), A
    # With "split" on it is cut by two chords, E-P(lo) and A-P(hi), into quads.
    ladder = ([ring1[0]] if sep_b else []) + [vert(0, j) for j in range(m)] + [vert(n, 0)]
    count = len(ladder)
    e_low, a_up = ring1[n - 1], vert(n - 1, 0)
    lo = (count - 1) // 2
    hi = lo + 1
    if tri and count >= 4:
        add([e_low] + ladder[:lo + 1])
        add([e_low, ladder[lo], ladder[hi], a_up])
        add(ladder[hi:] + [a_up])
    else:
        add([e_low] + ladder + [a_up], wall=True)

    # top: the same, mirrored. The cycle is  Q0, r_low, t_up, Q(L-1) .. Q1
    # and the chords are t_up-Q(L-1-lo) and r_low-Q(L-1-hi).
    for i in range(1, n):
        add([vert(total_cols + i, 0), vert(total_cols + i + 1, 0), ring2[(i + 1) % n], ring2[i]])
    ladder = [vert(total_cols, j) for j in range(m)] + [vert(last, 0)] + ([ring2[0]] if sep_t else [])
    count = len(ladder)
    r_low, t_up = vert(total_cols + 1, 0), ring2[1]
    lo = (count - 1) // 2
    a, b = count - 1 - (lo + 1), count - 1 - lo      # a < b = a + 1
    if tri and count >= 4:
        add([t_up] + ladder[:b - 1:-1])                # t_up, Q(L-1) .. Q(b)
        add([r_low, t_up, ladder[b], ladder[a]])
        add([r_low] + ladder[a::-1])                   # r_low, Q(a) .. Q0
    else:
        add([ladder[0], r_low, t_up] + ladder[::-1][:-1], wall=True)

    # faces were built counter-clockwise seen from outside, in the frame where the
    # helix turns with increasing angle; the mirror image and inward-facing
    # selections are the cases that need turning round
    if (outward > 0) == mirror:
        bmesh.ops.reverse_faces(bm, faces=new_faces)
    for f in new_faces:
        if f.is_valid:
            f.smooth = smooth
    if smooth:
        for a, b in sharp_pairs:
            e = bm.edges.get((a, b))
            if e is not None:
                e.smooth = False
    return [f for f in new_faces if f.is_valid]


class MESH_OT_add_thread(bpy.types.Operator):
    """Tạo ren từ vùng chọn mặt quad hình trụ (ống)"""
    bl_idname = "mesh.add_thread"
    bl_label = "Add Thread"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and context.edit_object is not None

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(self, "loops")
        row.prop(self, "depth")
        row.prop(self, "fade")
        row = col.row(align=True)
        row.prop(self, "h1", text="")
        row.prop(self, "h3", text="")
        row.prop(self, "h2", text="")
        row.prop(self, "h4", text="")
        layout.prop(self, "thread_type")
        layout.prop(self, "left_handed")

    def execute(self, context):
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        bm.normal_update()
        faces = [f for f in bm.faces if f.select]
        if not faces:
            self.report({"WARNING"}, "Hãy chọn một dải mặt quad hình trụ (ống)")
            return {"CANCELLED"}
        o = {name: getattr(self, name) for name in THREAD_PROPS}
        try:
            new_faces = make_thread(bm, faces, o)
        except ThreadError as exc:
            self.report({"WARNING"}, f"Không tạo được ren: {exc}")
            return {"CANCELLED"}

        for v in bm.verts:
            v.select_set(False)
        for f in new_faces:
            if f.is_valid:
                f.select_set(True)
        bm.select_flush_mode()
        bm.normal_update()   # new geometry has no normals yet: the viewport would draw it black
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
        if _stats["failed"]:
            self.report({"WARNING"}, f"Ren có {_stats['failed']} mặt không tạo được (có thể bị thủng)")
        return {"FINISHED"}


MESH_OT_add_thread.__annotations__.update(THREAD_PROPS)


# ─── UI ──────────────────────────────────────────────────────────────────────

def draw_thread_ui(layout, context):
    s = context.scene.thread_settings
    if _last_is_thread(context):
        layout.label(text="Đang chỉnh ren vừa tạo — kéo để cập nhật" if s.live
                     else "Ren vừa tạo (cập nhật trực tiếp đang tắt)", icon="MOD_SCREW")
    else:
        layout.label(text="Chọn dải mặt quad hình trụ (ống):")
    col = layout.column(align=True)
    col.prop(s, "loops")
    col.prop(s, "depth")
    col.prop(s, "fade")
    row = layout.row(align=True)
    row.prop(s, "h1", text="")
    row.prop(s, "h3", text="")
    row.prop(s, "h2", text="")
    row.prop(s, "h4", text="")
    layout.label(text="Flank dưới · Flank trên · Crest · Root")
    layout.prop(s, "thread_type", text="")
    row = layout.row(align=True)
    row.prop(s, "left_handed")
    row.prop(s, "tri_ends", text="Chia quad đầu")
    layout.prop(s, "live")

    row = layout.row()
    row.scale_y = 1.4
    row.enabled = not _last_is_thread(context)   # the thread just made is edited, not stacked
    op = row.operator(MESH_OT_add_thread.bl_idname, text="Add Thread", icon="MOD_SCREW")
    for name in THREAD_PROPS:
        setattr(op, name, getattr(s, name))


classes = (THREAD_PG_settings, MESH_OT_add_thread)
