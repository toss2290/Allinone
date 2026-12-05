"""Geometry checks for the "Check Objects" overlay: T-vertices, concave faces
and shading artifacts.

These are original bmesh implementations written for this add-on, based on
the checks' plain definitions. They work on a bmesh (the live edit-mesh in
Edit Mode, or one built from the mesh in Object Mode) and return the elements
at fault, in the mesh's local space; the caller transforms them to world space.
"""

import math

from mathutils.kdtree import KDTree

# Same tolerance Blender uses to decide whether two UV corners are connected
UV_CONNECT_LIMIT = 1e-4

# A hard edge between two (almost) coplanar faces is not a seam candidate
COPLANAR_ANGLE = math.radians(0.5)


def find_t_vertices(bm):
    """Vertices lying on the inside of an edge they are not part of.

    Such a vertex splits the neighbouring face's edge without being connected
    to it, which leaves a crack that shows as sparkling pixels and breaks
    smooth shading and baking. Returns a list of BMVert.
    """
    verts = bm.verts
    verts.ensure_lookup_table()
    count = len(verts)
    if count < 3 or not bm.edges:
        return []

    lo = [min(v.co[i] for v in verts) for i in range(3)]
    hi = [max(v.co[i] for v in verts) for i in range(3)]
    diag = math.sqrt(sum((h - l) ** 2 for l, h in zip(lo, hi)))
    tol = max(diag, 1e-9) * 1e-5

    tree = KDTree(count)
    for index, vert in enumerate(verts):
        tree.insert(vert.co, index)
    tree.balance()

    found = {}
    for edge in bm.edges:
        if not edge.link_faces:
            continue
        v0, v1 = edge.verts
        a = v0.co
        d = v1.co - a
        length_sq = d.length_squared
        if length_sq <= tol * tol:
            continue
        length = math.sqrt(length_sq)
        mid = a + d * 0.5
        for co, index, _dist in tree.find_range(mid, length * 0.5 + tol):
            vert = verts[index]
            if vert is v0 or vert is v1 or index in found or not vert.link_faces:
                continue
            t = (co - a).dot(d) / length_sq
            if t * length <= tol or (1.0 - t) * length <= tol:
                continue  # at an end: that is a duplicate vertex, not a T
            if (co - (a + d * t)).length > tol:
                continue
            found[index] = vert
    return list(found.values())


def _face_normal(coords):
    """Newell normal of a polygon (unnormalised), robust to concave shapes."""
    nx = ny = nz = 0.0
    count = len(coords)
    for i in range(count):
        a = coords[i]
        b = coords[(i + 1) % count]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    return nx, ny, nz


def find_concave_faces(bm):
    """Faces with at least one reflex corner (bending the wrong way).

    Triangles are never concave. A concave quad or n-gon triangulates
    differently from one engine to the next, and bakes with a crease.
    """
    result = []
    for face in bm.faces:
        count = len(face.verts)
        if count < 4:
            continue
        coords = [v.co for v in face.verts]
        nx, ny, nz = _face_normal(coords)
        if nx == 0.0 and ny == 0.0 and nz == 0.0:
            continue  # degenerate: no plane to be concave in
        for i in range(count):
            prev = coords[i - 1]
            cur = coords[i]
            nxt = coords[(i + 1) % count]
            e1 = cur - prev
            e2 = nxt - cur
            c = e1.cross(e2)
            side = c.x * nx + c.y * ny + c.z * nz
            scale = (e1.length * e2.length) * math.sqrt(nx * nx + ny * ny + nz * nz)
            if scale > 0.0 and side < -1e-6 * scale:
                result.append(face)
                break
    return result


def _uv_corner(loop, vert, uv_layer):
    return (loop if loop.vert is vert else loop.link_loop_next)[uv_layer].uv


def _uv_split(edge, uv_layer):
    """True if the two faces on this edge do not share its UVs (a UV border)."""
    loops = edge.link_loops
    if len(loops) != 2:
        return False
    for vert in edge.verts:
        a = _uv_corner(loops[0], vert, uv_layer)
        b = _uv_corner(loops[1], vert, uv_layer)
        if (a - b).length >= UV_CONNECT_LIMIT:
            return True
    return False


def find_shading_issues(bm, angle_limit):
    """Edges that cause shading or baking artifacts, in three groups.

    * ``smooth_hard``: smooth-shaded edge whose faces meet at more than
      ``angle_limit`` (radians). Normals are averaged across a sharp bend,
      which gives dark gradients and a bent normal map.
    * ``hard_no_seam``: hard edge (sharp, or next to a flat-shaded face) that
      is not a UV border. The normals split but the texture does not, so the
      bake shows a visible line. Skipped when the mesh has no UV map.
    * ``flipped``: edge whose two faces run it in the same direction, i.e.
      inconsistent winding or a flipped normal.

    Boundary and non-manifold edges are ignored. Returns a dict of BMEdge lists.
    """
    uv_layer = bm.loops.layers.uv.active
    out = {"smooth_hard": [], "hard_no_seam": [], "flipped": []}
    for edge in bm.edges:
        loops = edge.link_loops
        if len(loops) != 2:
            continue
        l0, l1 = loops
        if l0.vert is l1.vert:
            out["flipped"].append(edge)
            continue  # the angle of a flipped pair is meaningless
        angle = edge.calc_face_angle(None)
        if angle is None:
            continue
        hard = (not edge.smooth) or (not l0.face.smooth) or (not l1.face.smooth)
        if not hard:
            if angle > angle_limit:
                out["smooth_hard"].append(edge)
        elif (uv_layer is not None and angle > COPLANAR_ANGLE
              and not _uv_split(edge, uv_layer)):
            out["hard_no_seam"].append(edge)
    return out


def find_cylinders(bm, matrix, max_bend=math.radians(75)):
    """Cylindrical surfaces in the mesh, with their segment count and diameter.

    Faces are grown into smooth regions (neighbours bending less than
    ``max_bend``). A region is a cylinder when its normals are all
    perpendicular to one axis, its vertices lie on one circle around that axis
    and it goes (almost) all the way round, so caps, bevels and half-cut
    tubes are not mistaken for one. Measured in world space through
    ``matrix``. Returns dicts with ``faces``, ``segments`` and ``diameter``.
    """
    import numpy as np

    world = {}
    normals = {}
    for face in bm.faces:
        pts = [matrix @ v.co for v in face.verts]
        nx, ny, nz = _face_normal(pts)
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length > 0.0:
            normals[face] = (nx / length, ny / length, nz / length)
    cos_limit = math.cos(max_bend)

    seen = set()
    out = []
    for start in normals:
        if start in seen:
            continue
        seen.add(start)
        region = [start]
        stack = [start]
        while stack:
            face = stack.pop()
            n0 = normals[face]
            for edge in face.edges:
                for other in edge.link_faces:
                    if other in seen or other not in normals:
                        continue
                    n1 = normals[other]
                    if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] >= cos_limit:
                        seen.add(other)
                        region.append(other)
                        stack.append(other)
        if len(region) < 3:
            continue

        n_arr = np.array([normals[f] for f in region])
        weights, vectors = np.linalg.eigh(n_arr.T @ n_arr)
        if weights[0] > 1e-3 * len(region) or weights[1] < 0.1 * len(region):
            continue  # normals do not turn around a single axis
        axis = vectors[:, 0]
        u = vectors[:, 1]
        w = np.cross(axis, u)

        verts = {v for f in region for v in f.verts}
        pts = np.array([tuple(matrix @ v.co) for v in verts])
        xy = np.stack(((pts - pts.mean(axis=0)) @ u, (pts - pts.mean(axis=0)) @ w), axis=1)
        a = np.column_stack((2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))))
        sol, *_ = np.linalg.lstsq(a, (xy ** 2).sum(axis=1), rcond=None)
        cx, cy = sol[0], sol[1]
        radius_sq = sol[2] + cx * cx + cy * cy
        if radius_sq <= 0.0:
            continue
        radius = math.sqrt(radius_sq)
        dist = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        if np.abs(dist - radius).max() > 0.03 * radius:
            continue  # not a circle (cone, ellipse, ...)

        angles = np.sort(np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx))
        gaps = np.append(np.diff(angles), angles[0] + 2 * math.pi - angles[-1])
        if gaps.max() > math.radians(121):
            continue  # only part of a circle
        out.append({
            "faces": region,
            "segments": int((gaps > math.radians(1.0)).sum()),
            "diameter": 2.0 * radius,
        })
    return out
