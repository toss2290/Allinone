"""Mesh check overlay: non-manifold / pole / n-gon / elongated-tri diagnostics
and the Facet Ratio (Blender vs Unreal Engine) estimate.

Vendored from ilumetric/Poly_Source (https://github.com/ilumetric/Poly_Source),
licensed GNU GPL-3.0-or-later. Only the preferences-lookup import below was
changed to match this package's module layout. Attribution is in
POLY_SOURCE_LICENSE.txt; the full license text ships as GPL-3.0.txt.

Additions made in this add-on (not part of upstream Poly Source):
  * Interior faces check (see ps_interior.py), inspired by Mesh Check GPU edition.
  * T-vertices, concave faces and shading artifacts (see geo_checks.py), plus a
    one-click full scan.
  * "Show Hidden": a second, fainter draw pass for what lies behind the mesh.
  * Configurable polygon limit, and a count of the objects skipped because of it.
"""

import bpy
import gpu
import bmesh
import math
import numpy as np
from mathutils import Vector
from gpu_extras.batch import batch_for_shader
from mathutils.geometry import tessellate_polygon
from bpy.types import Gizmo, GizmoGroup, Operator
from gpu import state
from . import ps_analysis, ps_interior, geo_checks
from .ps_utils import get_addon_prefs


UPDATE = False

# В фоновом режиме (--background) GPU недоступен: шейдеры не создаём,
# иначе import падает и аддон не регистрируется.
shader = None if bpy.app.background else gpu.shader.from_builtin('UNIFORM_COLOR')


def _create_point_shader():
    """шейдер для точек с per-vertex цветами и поддержкой наложений"""
    try:
        iface = gpu.types.GPUStageInterfaceInfo("pt_iface")
        iface.flat('VEC4', "vCol1")
        iface.flat('VEC4', "vCol2")

        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', "ModelViewProjectionMatrix")
        info.push_constant('FLOAT', "pointSize")
        info.push_constant('FLOAT', "alphaMul")  # fades the points of the hidden pass
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC4', "col1")
        info.vertex_in(2, 'VEC4', "col2")
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(
            "void main()\n"
            "{\n"
            "  gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);\n"
            "  gl_PointSize = pointSize;\n"
            "  vCol1 = col1;\n"
            "  vCol2 = col2;\n"
            "}\n"
        )
        info.fragment_source(
            "void main()\n"
            "{\n"
            "  vec2 center = gl_PointCoord - vec2(0.5);\n"
            "  float dist = length(center);\n"
            "  if (dist > 0.5) discard;\n"
            "  float edge = smoothstep(0.45, 0.5, dist);\n"
            "  if (vCol2.a > 0.001) {\n"
            "    float split = smoothstep(-0.03, 0.03, center.x);\n"
            "    vec4 c = mix(vCol1, vCol2, split);\n"
            "    fragColor = vec4(c.rgb, c.a * (1.0 - edge) * alphaMul);\n"
            "  } else {\n"
            "    fragColor = vec4(vCol1.rgb, vCol1.a * (1.0 - edge) * alphaMul);\n"
            "  }\n"
            "}\n"
        )
        return gpu.shader.create_from_info(info)
    except Exception:
        return None


def _create_line_shader():
    """шейдер для линий с контролем ширины (geometry shader);
    на бэкендах без geometry-стадии (Metal) вернёт None — используется fallback"""
    try:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', "ModelViewProjectionMatrix")
        info.push_constant('VEC4', "color")
        info.push_constant('FLOAT', "lineWidth")
        info.push_constant('VEC2', "viewportSize")
        info.vertex_in(0, 'VEC3', "pos")
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source(
            "void main()\n"
            "{\n"
            "  gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);\n"
            "}\n"
        )
        info.geometry_layout('LINES', 'TRIANGLE_STRIP', 4)
        info.geometry_source(
            "void main()\n"
            "{\n"
            "  vec4 p0 = gl_in[0].gl_Position;\n"
            "  vec4 p1 = gl_in[1].gl_Position;\n"
            "  vec2 ndc0 = p0.xy / p0.w;\n"
            "  vec2 ndc1 = p1.xy / p1.w;\n"
            "  vec2 diff = (ndc1 - ndc0) * viewportSize;\n"
            "  float len = length(diff);\n"
            "  if (len < 0.001) return;\n"
            "  vec2 screenDir = diff / len;\n"
            "  vec2 offset = vec2(-screenDir.y, screenDir.x) * (lineWidth * 0.5) / viewportSize;\n"
            "  gl_Position = vec4((ndc0 + offset) * p0.w, p0.z, p0.w);\n"
            "  EmitVertex();\n"
            "  gl_Position = vec4((ndc0 - offset) * p0.w, p0.z, p0.w);\n"
            "  EmitVertex();\n"
            "  gl_Position = vec4((ndc1 + offset) * p1.w, p1.z, p1.w);\n"
            "  EmitVertex();\n"
            "  gl_Position = vec4((ndc1 - offset) * p1.w, p1.z, p1.w);\n"
            "  EmitVertex();\n"
            "  EndPrimitive();\n"
            "}\n"
        )
        info.fragment_source(
            "void main()\n"
            "{\n"
            "  fragColor = color;\n"
            "}\n"
        )
        return gpu.shader.create_from_info(info)
    except Exception:
        return None


point_shader = None if bpy.app.background else _create_point_shader()
line_shader = None if bpy.app.background else _create_line_shader()


# данные для отрисовки гизмо
ngone_co = []
tris_co = []
custom_co = []
e_non_co = []
elongated_tris_co = []
interior_co = []
interior_indices = []
concave_co = []
concave_indices = []
cylinder_co = []
cylinder_indices = []
cylinder_records = []
shading_co = []
tvert_co = []

# unified данные для точек (per-vertex цвета)
point_pos = []
point_col1 = []
point_col2 = []

# закешированные GPU-батчи, собранные из списков координат выше.
# Пересобираются только в refresh() (когда меняются настройки/выбор),
# а не на каждый кадр — batch_for_shader выгружает данные на GPU, и
# делать это в check_draw (вызывается на каждую перерисовку вьюпорта,
# то есть многократно в секунду) было бы расточительно для мешей с
# большим числом отмеченных элементов.
_batch_ngone = None
_batch_tris = None
_batch_custom = None
_batch_non_manifold = None
_batch_elongated = None
_batch_points = None
_batch_interior = None
_batch_concave = None
_batch_cylinder = None
_batch_shading = None
_batch_tverts = None

# Distance (world units) the hidden pass is pulled towards the camera, so the
# highlights lying on the visible surface fail its depth test instead of
# flickering against the mesh. Set from the checked objects' size in refresh().
hidden_bias = 1e-3

# счётчики для статистики
v_alone_count = 0
v_bound_count = 0
e_pole_count = 0
n_pole_count = 0
f_pole_count = 0
v_inline_count = 0
ngone_count = 0
custom_faces_count = 0
non_manifold_count = 0
interior_count = 0
tvert_count = 0
concave_count = 0
cylinder_count = 0
cylinder_div4_count = 0
cylinder_density_count = 0
shading_smooth_count = 0
shading_seam_count = 0
shading_flipped_count = 0
# selected meshes left out because they exceed the polygon limit
skipped_objects = 0

# статистика соотношения вершин: физические точки Blender и
# точки, как их разобьёт Unreal по хард-эджам / смуз-группам
ratio_phys_verts = 0
ratio_faces = 0
ratio_render_verts = 0
ratio_tris = 0


def _make_batch(sh, kind, attrs, indices=None):
    """batch_for_shader from numpy arrays; falls back to plain lists if the
    build refuses buffers."""
    try:
        return batch_for_shader(sh, kind, attrs, indices=indices)
    except Exception:
        attrs = {k: v.tolist() for k, v in attrs.items()}
        if indices is not None:
            indices = indices.tolist() if hasattr(indices, "tolist") else indices
        return batch_for_shader(sh, kind, attrs, indices=indices)


def _rebuild_batches():
    """Пересобрать закешированные GPU-батчи из текущих массивов координат.

    Вызывается только из refresh(), см. комментарий у объявления
    закешированных батчей выше.
    """
    global _batch_ngone, _batch_tris, _batch_custom
    global _batch_non_manifold, _batch_elongated, _batch_points, _batch_interior
    global _batch_concave, _batch_shading, _batch_tverts, _batch_cylinder

    if shader is None:  # --background: нет GPU
        return

    _batch_interior = (
        batch_for_shader(shader, 'TRIS', {"pos": interior_co}, indices=interior_indices)
        if len(interior_co) else None
    )
    _batch_concave = (
        batch_for_shader(shader, 'TRIS', {"pos": concave_co}, indices=concave_indices)
        if len(concave_co) else None
    )
    _batch_cylinder = (
        batch_for_shader(shader, 'TRIS', {"pos": cylinder_co}, indices=cylinder_indices)
        if len(cylinder_co) else None
    )
    _batch_ngone = _make_batch(shader, 'TRIS', {"pos": ngone_co}) if len(ngone_co) else None
    _batch_tris = _make_batch(shader, 'TRIS', {"pos": tris_co}) if len(tris_co) else None
    _batch_custom = _make_batch(shader, 'TRIS', {"pos": custom_co}) if len(custom_co) else None

    # рёбра рисуются либо кастомным line_shader (с контролем толщины),
    # либо, если он не скомпилировался (нет geometry-стадии, напр. Metal),
    # обычным shader — тем же самым, которым check_draw будет их рисовать
    _line_batch_shader = line_shader if line_shader else shader
    _batch_non_manifold = (
        _make_batch(_line_batch_shader, 'LINES', {"pos": e_non_co}) if len(e_non_co) else None
    )
    _batch_elongated = (
        _make_batch(_line_batch_shader, 'LINES', {"pos": elongated_tris_co})
        if len(elongated_tris_co) else None
    )
    _batch_shading = (
        _make_batch(_line_batch_shader, 'LINES', {"pos": shading_co}) if len(shading_co) else None
    )
    # T-vertices are single points: drawn with the plain shader, in their own colour
    _batch_tverts = _make_batch(shader, 'POINTS', {"pos": tvert_co}) if len(tvert_co) else None

    if len(point_pos):
        if point_shader:
            _batch_points = _make_batch(point_shader, 'POINTS', {
                "pos": point_pos, "col1": point_col1, "col2": point_col2,
            })
        else:
            _batch_points = _make_batch(shader, 'POINTS', {"pos": point_pos})
    else:
        _batch_points = None


def count_render_verts(v):
    """Сколько вершин получит Unreal из общей точки v.

    Unreal расщепляет вершину там, где меняется нормаль (хард-эдж).
    Грани вокруг v объединяются в группы: соседние грани попадают в
    одну группу, если их общее ребро гладкое (не sharp) и обе грани
    со сглаживанием. Число групп = число вершин на стороне Unreal.
    """
    faces = v.link_faces
    n = len(faces)
    if n == 0:
        return 0
    if n == 1:
        return 1

    # union-find по граням вокруг вершины
    parent = {f: f for f in faces}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for e in v.link_edges:
        lf = e.link_faces
        if len(lf) != 2:
            continue
        if not e.smooth:  # ребро помечено как sharp — нормаль рвётся
            continue
        f1, f2 = lf
        if not (f1.smooth and f2.smooth):  # flat-грань всегда рвёт нормаль
            continue
        r1, r2 = find(f1), find(f2)
        if r1 != r2:
            parent[r1] = r2

    return len({find(f) for f in faces})


def collect_face_triangles(faces, matrix, coords, indices):
    """триангулирует произвольные грани и добавляет их в батч 'TRIS'

    работает без копии bmesh: каждая грань тесселируется независимо
    """
    for f in faces:
        vs = [matrix @ v.co for v in f.verts]
        base = len(coords)
        if len(vs) == 3:
            coords.extend(vs)
            indices.append((base, base + 1, base + 2))
        else:
            for a, b, c in tessellate_polygon((vs,)):
                indices.append((base + a, base + b, base + c))
            coords.extend(vs)


def _faded(color, fade):
    """An RGBA colour with its alpha scaled by ``fade``."""
    return (color[0], color[1], color[2], color[3] * fade)


def _toward_camera(context):
    """The hidden pass's shift: ``hidden_bias`` along the view axis, to the viewer."""
    rv3d = context.region_data
    if rv3d is None:
        return (0.0, 0.0, 0.0)
    return tuple((rv3d.view_rotation @ Vector((0.0, 0.0, 1.0))) * hidden_bias)


def _draw_pass(context, props, settings, fade, cull):
    """One pass over every enabled highlight; ``fade`` scales all their alphas.

    ``cull`` hides the back faces of the highlighted triangles (the normal
    look); the X-Ray mode draws them all.
    """
    # --- грани (TRIS) — стандартный шейдер ---
    if shader is None:
        return
    state.face_culling_set('BACK' if cull else 'NONE')
    shader.bind()

    if settings.ngone and _batch_ngone:
        shader.uniform_float("color", _faded(props.ps_ngone_col, fade))
        _batch_ngone.draw(shader)

    if settings.tris and _batch_tris:
        shader.uniform_float("color", _faded(props.ps_tris_col, fade))
        _batch_tris.draw(shader)

    if settings.custom_count and _batch_custom:
        shader.uniform_float("color", _faded(props.ps_custom_col, fade))
        _batch_custom.draw(shader)

    # отключаем face culling для линий и точек (quad-линии из geometry shader);
    # the interior faces are seen from either side, so they go without culling too
    state.face_culling_set('NONE')

    if settings.interior_faces and _batch_interior:
        shader.uniform_float("color", _faded(props.ps_interior_col, fade))
        _batch_interior.draw(shader)

    if settings.concave_faces and _batch_concave:
        shader.uniform_float("color", _faded(props.ps_concave_col, fade))
        _batch_concave.draw(shader)

    if settings.cylinder_check and _batch_cylinder:
        shader.uniform_float("color", _faded(props.ps_cylinder_col, fade))
        _batch_cylinder.draw(shader)

    # --- рёбра (LINES) ---
    if line_shader:
        line_shader.bind()
        mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
        line_shader.uniform_float("ModelViewProjectionMatrix", mvp)
        line_shader.uniform_float("lineWidth", props.ps_line_width)
        region = context.region
        line_shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
        _ls = line_shader
    else:
        state.line_width_set(props.ps_line_width)
        _ls = shader

    if settings.non_manifold_check and _batch_non_manifold:
        _ls.uniform_float("color", _faded(props.ps_non_manifold_color, fade))
        _batch_non_manifold.draw(_ls)

    if settings.elongated_tris and _batch_elongated:
        _ls.uniform_float("color", _faded(props.ps_elongated_tris_col, fade))
        _batch_elongated.draw(_ls)

    if settings.shading_check and _batch_shading:
        _ls.uniform_float("color", _faded(props.ps_shading_col, fade))
        _batch_shading.draw(_ls)

    if settings.t_verts and _batch_tverts:
        state.point_size_set(props.ps_point_width)
        shader.bind()
        shader.uniform_float("color", _faded(props.ps_tvert_col, fade))
        _batch_tverts.draw(shader)

    # --- вершины (POINTS) — единый draw call с per-vertex цветами ---
    if _batch_points:
        if point_shader:
            state.program_point_size_set(True)
            point_shader.bind()
            mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
            point_shader.uniform_float("ModelViewProjectionMatrix", mvp)
            point_shader.uniform_float("pointSize", props.ps_point_width)
            point_shader.uniform_float("alphaMul", fade)
            _batch_points.draw(point_shader)
        else:
            # fallback для OpenGL — рисуем все точки одним цветом
            state.point_size_set(props.ps_point_width)
            shader.uniform_float("color", (1.0, 1.0, 0.0, fade))
            _batch_points.draw(shader)


def check_draw(self, context):
    """отрисовка результатов проверки меша"""
    props = get_addon_prefs()
    if not props:
        return
    settings = context.scene.poly_source

    state.blend_set('ALPHA')

    if settings.xray_for_check:
        # On top of everything: nothing is hidden, so nothing is faded.
        _draw_pass(context, props, settings, 1.0, cull=False)
    else:
        state.depth_mask_set(False)
        state.depth_test_set('LESS_EQUAL')
        _draw_pass(context, props, settings, 1.0, cull=True)

        if settings.show_hidden:
            # What lies behind the mesh, fainter: a second pass that keeps only
            # the fragments farther than what is already drawn. The highlights
            # lying on the visible surface sit at the very depth of the mesh, so
            # this pass is pulled a little towards the viewer: they then fail its
            # depth test cleanly instead of flickering against the surface.
            state.depth_test_set('GREATER')
            gpu.matrix.push()
            try:
                gpu.matrix.translate(_toward_camera(context))
                _draw_pass(context, props, settings, props.ps_hidden_alpha, cull=True)
            finally:
                gpu.matrix.pop()

    # восстанавливаем состояние GPU
    if point_shader:
        state.program_point_size_set(False)
    state.depth_mask_set(True)
    state.depth_test_set('NONE')
    state.face_culling_set('NONE')
    state.point_size_set(3.0)
    state.line_width_set(1.0)
    state.blend_set('NONE')


def _polygon_count(context, obj, settings, depsgraph):
    """Polygons the check would really read: the live edit-mesh in Edit Mode
    (``obj.data`` is stale there) or the evaluated mesh when modifiers count."""
    if context.mode == 'EDIT_MESH' and obj.mode == 'EDIT':
        return len(bmesh.from_edit_mesh(obj.data).faces)
    if settings.use_modifiers and obj.modifiers:
        return len(obj.evaluated_get(depsgraph).data.polygons)
    return len(obj.data.polygons)


_NO_COORDS = np.zeros((0, 3), np.float32)
_NO_COLORS = np.zeros((0, 4), np.float32)


def _options(settings, prefs):
    """Flags and colours the analysis needs, read once per refresh."""
    def col(name, flag):
        return tuple(getattr(prefs, name)) if (prefs and flag) else (0.0, 0.0, 0.0, 0.0)

    return {
        "ngone": settings.ngone,
        "custom": settings.custom_count, "custom_n": settings.custom_count_verts,
        "tris": settings.tris,
        "elongated": settings.elongated_tris, "aspect": settings.elongated_aspect_ratio,
        "non_manifold": settings.non_manifold_check,
        "facet": settings.facet_ratio,
        "v_alone": settings.v_alone and prefs is not None,
        "v_bound": settings.v_bound and prefs is not None,
        "e_pole": settings.e_pole and prefs is not None,
        "n_pole": settings.n_pole and prefs is not None,
        "f_pole": settings.f_pole and prefs is not None,
        "v_inline": settings.v_inline and prefs is not None,
        "col_alone": col("ps_v_alone_color", settings.v_alone),
        "col_bound": col("ps_bound_col", settings.v_bound),
        "col_e": col("ps_e_pole_col", settings.e_pole),
        "col_n": col("ps_n_pole_col", settings.n_pole),
        "col_f": col("ps_f_pole_col", settings.f_pole),
        "col_inline": col("ps_v_inline_col", settings.v_inline),
    }


def _unrolled(coords, indices):
    """Indexed triangles as a flat, non-indexed ``(3n, 3)`` array."""
    if not indices:
        return _NO_COORDS
    xyz = np.array([tuple(c) for c in coords], np.float32).reshape(-1, 3)
    return xyz[np.array(indices, np.int64).ravel()]


def _analyze_bmesh(bm, matrix, o):
    """The bmesh version of ``ps_analysis.analyze``: same checks, same result.

    Used in Edit Mode (the live edit-mesh is only readable through bmesh) and
    as the fallback if the numpy path ever fails.
    """
    res = ps_analysis.empty_result()
    ngone_faces = [] if o["ngone"] else None
    custom_faces = [] if o["custom"] else None
    tri_pts = []
    elong_pts = []
    face_tris_sum = 0
    tri_shapes = o["tris"] or o["elongated"]

    for f in bm.faces:
        n = len(f.verts)
        if ngone_faces is not None and n > 4:
            ngone_faces.append(f)
        if custom_faces is not None and n == o["custom_n"]:
            custom_faces.append(f)
        if o["facet"]:
            face_tris_sum += n - 2
        if tri_shapes and n == 3:
            verts = [matrix @ v.co for v in f.verts]
            if o["tris"]:
                tri_pts.extend(verts)
            if o["elongated"]:
                a = (verts[0] - verts[1]).length
                b = (verts[1] - verts[2]).length
                c = (verts[2] - verts[0]).length
                longest_side = max(a, b, c)
                s = (a + b + c) / 2
                area = math.sqrt(max(0, s * (s - a) * (s - b) * (s - c)))
                if area > 0 and longest_side / (2 * area / longest_side) > o["aspect"]:
                    elong_pts.extend([verts[0], verts[1], verts[1], verts[2], verts[2], verts[0]])

    def np3(points):
        return np.array([tuple(p) for p in points], np.float32).reshape(-1, 3)

    res["tris"] = np3(tri_pts)
    res["elongated"] = np3(elong_pts)
    if ngone_faces is not None:
        coords, indices = [], []
        collect_face_triangles(ngone_faces, matrix, coords, indices)
        res["ngone_n"] = len(ngone_faces)
        res["ngone"] = _unrolled(coords, indices)
    if custom_faces is not None:
        coords, indices = [], []
        collect_face_triangles(custom_faces, matrix, coords, indices)
        res["custom_n"] = len(custom_faces)
        res["custom"] = _unrolled(coords, indices)
    if o["facet"]:
        res["faces"] = len(bm.faces)
        res["tris_n"] = face_tris_sum

    if o["non_manifold"]:
        pts = []
        for e in bm.edges:
            if not e.is_manifold:
                res["non_manifold_n"] += 1
                pts.extend((matrix @ e.verts[0].co, matrix @ e.verts[1].co))
        res["non_manifold"] = np3(pts)

    flags = [("v_alone", "col_alone", "alone_n"), ("v_bound", "col_bound", "bound_n"),
             ("e_pole", "col_e", "e_n"), ("n_pole", "col_n", "n_n"),
             ("f_pole", "col_f", "f_n"), ("v_inline", "col_inline", "inline_n")]
    any_vert = any(o[k] for k, _c, _n in flags)
    if any_vert or o["facet"]:
        no_col = (0.0, 0.0, 0.0, 0.0)
        pos, c1, c2 = [], [], []
        render = 0
        for v in bm.verts:
            if any_vert:
                colors = []
                ec = len(v.link_edges)
                if o["v_alone"] and ec < 1:
                    res["alone_n"] += 1
                    colors.append(o["col_alone"])
                if o["v_bound"] and (v.is_boundary or not v.is_manifold):
                    res["bound_n"] += 1
                    colors.append(o["col_bound"])
                if o["e_pole"] and ec == 5:
                    res["e_n"] += 1
                    colors.append(o["col_e"])
                if o["n_pole"] and ec == 3:
                    res["n_n"] += 1
                    colors.append(o["col_n"])
                if o["f_pole"] and ec > 5:
                    res["f_n"] += 1
                    colors.append(o["col_f"])
                if o["v_inline"] and ec == 2:
                    res["inline_n"] += 1
                    colors.append(o["col_inline"])
                if colors:
                    pos.append(matrix @ v.co)
                    c1.append(colors[0])
                    c2.append(colors[1] if len(colors) > 1 else no_col)
            if o["facet"]:
                render += count_render_verts(v)
        res["point_pos"] = np3(pos)
        res["point_c1"] = np.array(c1, np.float32).reshape(-1, 4)
        res["point_c2"] = np.array(c2, np.float32).reshape(-1, 4)
        if o["facet"]:
            res["phys_verts"] = len(bm.verts)
            res["render_verts"] = render
    return res


class PS_GT_check(Gizmo):
    """Mesh check overlay gizmo"""
    bl_idname = 'PS_GT_check'

    def draw(self, context):
        check_draw(self, context)


class PS_GGT_check_group(GizmoGroup):
    """Mesh check overlay gizmo group"""
    bl_idname = 'PS_GGT_check_group'
    bl_label = "PS Draw"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'PERSISTENT', 'SHOW_MODAL_ALL'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.poly_source
        return settings.show_check

    def setup(self, context):
        self.mesh = self.gizmos.new(PS_GT_check.bl_idname)
        self.mesh.use_draw_modal = True
        self.mesh.hide_select = True

    def refresh(self, context):
        global ngone_co, tris_co, custom_co
        global e_non_co, elongated_tris_co, interior_co, interior_indices
        global concave_co, concave_indices, shading_co, tvert_co
        global cylinder_co, cylinder_indices, cylinder_records
        global cylinder_count, cylinder_div4_count, cylinder_density_count
        global tvert_count, concave_count, shading_smooth_count, shading_seam_count, shading_flipped_count
        global point_pos, point_col1, point_col2
        global v_alone_count, v_bound_count, e_pole_count, n_pole_count, f_pole_count, v_inline_count
        global ngone_count, custom_faces_count, non_manifold_count, interior_count
        global skipped_objects, hidden_bias
        global ratio_phys_verts, ratio_faces, ratio_render_verts, ratio_tris

        # сброс всех данных
        interior_co = []
        interior_indices = []
        interior_count = 0
        concave_co = []
        concave_indices = []
        cylinder_co = []
        cylinder_indices = []
        cylinder_records = []
        cylinder_count = cylinder_div4_count = cylinder_density_count = 0
        shading_co = tvert_co = _NO_COORDS
        tvert_count = concave_count = 0
        shading_smooth_count = shading_seam_count = shading_flipped_count = 0
        skipped_objects = 0
        ngone_co = tris_co = custom_co = e_non_co = elongated_tris_co = _NO_COORDS
        point_pos, point_col1, point_col2 = _NO_COORDS, _NO_COLORS, _NO_COLORS
        v_alone_count = v_bound_count = e_pole_count = n_pole_count = 0
        f_pole_count = v_inline_count = 0
        ngone_count = custom_faces_count = non_manifold_count = 0
        ratio_phys_verts = ratio_faces = ratio_render_verts = ratio_tris = 0

        # A polygon limit keeps the viewport responsive; the objects over it are
        # counted, not hidden silently.
        prefs = get_addon_prefs()
        max_polys = prefs.ps_max_polys if prefs else 150000
        depsgraph = context.evaluated_depsgraph_get()
        settings = context.scene.poly_source
        meshes = [obj for obj in context.selected_objects if obj.type == 'MESH']
        objs = [obj for obj in meshes
                if _polygon_count(context, obj, settings, depsgraph) < max_polys]
        skipped_objects = len(meshes) - len(objs)
        if not objs:
            _rebuild_batches()
            return

        # How far the hidden pass is pulled towards the viewer (see check_draw):
        # a tiny fraction of the biggest checked object, whatever its scale.
        hidden_bias = (max(max(obj.dimensions) for obj in objs) or 1.0) * 5e-4

        opts = _options(settings, prefs)
        geo_on = (settings.t_verts or settings.concave_faces or settings.shading_check
                  or settings.cylinder_check)
        need_bm = settings.interior_faces or geo_on
        geo_tverts, geo_shading = [], []

        parts = []
        for obj in objs:
            matrix = obj.matrix_world
            in_edit = context.mode == 'EDIT_MESH' and obj.mode == 'EDIT'
            if in_edit:
                # the live edit-mesh can only be read through bmesh
                bm = bmesh.from_edit_mesh(obj.data)
                result = _analyze_bmesh(bm, matrix, opts)
                if settings.interior_faces:
                    PS_GGT_check_group._interior(bm, matrix)
                if geo_on:
                    PS_GGT_check_group._geo(bm, matrix, settings, geo_tverts, geo_shading)
                parts.append(result)
                continue

            mesh_data = (obj.evaluated_get(depsgraph).data
                         if settings.use_modifiers and obj.modifiers else obj.data)
            result = None
            try:
                result = ps_analysis.analyze(mesh_data, matrix, opts)
            except Exception as exc:  # never lose the overlay over the fast path
                print("Poly Source: numpy analysis failed, using bmesh:", exc)
            bm = None
            if result is None or need_bm:
                bm = bmesh.new()
                bm.from_mesh(mesh_data)
                bm.verts.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
            if result is None:
                result = _analyze_bmesh(bm, matrix, opts)
            if settings.interior_faces:
                PS_GGT_check_group._interior(bm, matrix)
            if geo_on:
                PS_GGT_check_group._geo(bm, matrix, settings, geo_tverts, geo_shading)
            if bm is not None:
                bm.free()
            parts.append(result)

        def cat(key, empty):
            arrays = [p[key] for p in parts if len(p[key])]
            return np.concatenate(arrays) if arrays else empty

        def total(key):
            return sum(p[key] for p in parts)

        ngone_co = cat("ngone", _NO_COORDS)
        custom_co = cat("custom", _NO_COORDS)
        tris_co = cat("tris", _NO_COORDS)
        elongated_tris_co = cat("elongated", _NO_COORDS)
        e_non_co = cat("non_manifold", _NO_COORDS)
        point_pos = cat("point_pos", _NO_COORDS)
        point_col1 = cat("point_c1", _NO_COLORS)
        point_col2 = cat("point_c2", _NO_COLORS)

        ngone_count = total("ngone_n")
        custom_faces_count = total("custom_n")
        non_manifold_count = total("non_manifold_n")
        v_alone_count = total("alone_n")
        v_bound_count = total("bound_n")
        e_pole_count = total("e_n")
        n_pole_count = total("n_n")
        f_pole_count = total("f_n")
        v_inline_count = total("inline_n")
        ratio_phys_verts = total("phys_verts")
        ratio_faces = total("faces")
        ratio_tris = total("tris_n")
        ratio_render_verts = total("render_verts")

        PS_GGT_check_group._judge_cylinders()

        if geo_tverts:
            tvert_co = np.array([tuple(p) for p in geo_tverts], np.float32).reshape(-1, 3)
        if geo_shading:
            shading_co = np.array([tuple(p) for p in geo_shading], np.float32).reshape(-1, 3)

        _rebuild_batches()

    @staticmethod
    def _interior(bm, matrix):
        """Interior faces of one object, added to the overlay's lists."""
        global interior_count
        interior = ps_interior.find_interior_faces(bm)
        interior_count += len(interior)
        collect_face_triangles(interior, matrix, interior_co, interior_indices)

    @staticmethod
    def _judge_cylinders():
        """Flag cylinders whose segment count is not divisible by four, or that
        have fewer segments than a clearly smaller one (a bigger diameter needs
        at least as many). Runs once all checked objects have been read."""
        global cylinder_count, cylinder_div4_count, cylinder_density_count
        cylinder_count = len(cylinder_records)
        for diameter, segments, coords, indices in cylinder_records:
            bad_div = segments % 4 != 0
            bad_density = any(
                d2 * 1.25 < diameter and s2 > segments for d2, s2, _c, _i in cylinder_records
            )
            cylinder_div4_count += bad_div
            cylinder_density_count += bad_density
            if bad_div or bad_density:
                base = len(cylinder_co)
                cylinder_co.extend(coords)
                cylinder_indices.extend((a + base, b + base, c + base) for a, b, c in indices)

    @staticmethod
    def _geo(bm, matrix, settings, tvert_points, shading_points):
        """T-vertices, concave faces and shading artifacts of one object,
        added to the overlay's lists and counters."""
        global tvert_count, concave_count
        global shading_smooth_count, shading_seam_count, shading_flipped_count
        if settings.t_verts:
            verts = geo_checks.find_t_vertices(bm)
            tvert_count += len(verts)
            tvert_points.extend(matrix @ v.co for v in verts)
        if settings.concave_faces:
            faces = geo_checks.find_concave_faces(bm)
            concave_count += len(faces)
            collect_face_triangles(faces, matrix, concave_co, concave_indices)
        if settings.cylinder_check:
            for cyl in geo_checks.find_cylinders(bm, matrix):
                coords, indices = [], []
                collect_face_triangles(cyl["faces"], matrix, coords, indices)
                cylinder_records.append((cyl["diameter"], cyl["segments"], coords, indices))
        if settings.shading_check:
            found = geo_checks.find_shading_issues(bm, settings.shading_angle)
            shading_smooth_count += len(found["smooth_hard"])
            shading_seam_count += len(found["hard_no_seam"])
            shading_flipped_count += len(found["flipped"])
            for edges in found.values():
                for e in edges:
                    shading_points.append(matrix @ e.verts[0].co)
                    shading_points.append(matrix @ e.verts[1].co)

    def draw_prepare(self, context):
        global UPDATE
        if UPDATE:
            self.refresh(context)
            UPDATE = False


class PS_OT_facet_info(Operator):
    """кнопка-заглушка: показывает описание метрики при наведении курсора"""
    bl_idname = 'wm.ps_facet_info'
    bl_label = 'Facet Metric Info'
    bl_options = {'INTERNAL'}

    info_type: bpy.props.StringProperty(default='', options={'HIDDEN'})

    @classmethod
    def description(cls, context, properties):
        if properties.info_type == 'VT':
            return (
                "Vertex-to-triangle ratio of the triangulated mesh, the way Unreal sees it.\n"
                "Below 1.0 is ideal. 2:1 or higher likely indicates a problem. "
                "3:1 means the mesh is fully faceted — every triangle has its own 3 vertices"
            )
        if properties.info_type == 'SPLIT':
            return (
                "How much hard edges inflate the vertex count compared to the Blender mesh.\n"
                "x1.0 means perfect vertex sharing. Higher values mean hard edges / "
                "smooth groups force Unreal to duplicate vertices"
            )
        return ""

    def execute(self, context):
        return {'CANCELLED'}
