"""Numpy analysis of one mesh for the Poly Source "Check Objects" overlay.

The bmesh version walks every face, edge and vertex in Python; this one reads
the mesh into flat arrays once (``foreach_get``) and answers every check with
array operations. It works on a plain ``bpy.types.Mesh`` (Object Mode, or an
evaluated mesh), so it is not used in Edit Mode, where the live edit-mesh has
to be read through bmesh instead.

The results are the same as the bmesh path's (``ps_mesh_check._analyze_bmesh``
returns the same dictionary): coordinates are world space, float32, flat
``(N, 3)`` arrays ready for ``batch_for_shader``.

The Facet Ratio needs "how many vertices does Unreal make out of this one?",
i.e. how many groups the faces around a vertex fall into when hard edges and
flat faces cut them apart. That is done on *corners* (face loops): two corners
at one vertex are joined when they sit on the two sides of a smooth edge, and
the connected components are found by label propagation with pointer jumping
instead of a Python union-find.
"""

import numpy as np


def empty_result():
    z3 = np.zeros((0, 3), np.float32)
    z4 = np.zeros((0, 4), np.float32)
    return {
        "ngone": z3, "ngone_n": 0,
        "custom": z3, "custom_n": 0,
        "tris": z3, "elongated": z3,
        "non_manifold": z3, "non_manifold_n": 0,
        "point_pos": z3, "point_c1": z4, "point_c2": z4,
        "alone_n": 0, "bound_n": 0, "e_n": 0, "n_n": 0, "f_n": 0, "inline_n": 0,
        "phys_verts": 0, "faces": 0, "tris_n": 0, "render_verts": 0,
    }


def _read(collection, name, dtype, count, width=1):
    arr = np.empty(count * width, dtype)
    if count:
        collection.foreach_get(name, arr)
    return arr.reshape(count, width) if width > 1 else arr


def _bool_attr(mesh, name, count):
    attr = mesh.attributes.get(name)
    arr = np.zeros(count, bool)
    if attr is not None and count:
        attr.data.foreach_get("value", arr)
    return arr


def _components(size, a, b):
    """Connected-component label (smallest member index) of each of ``size``
    nodes, given edges ``a[i] - b[i]``."""
    lab = np.arange(size, dtype=np.int64)
    if len(a) == 0:
        return lab
    while True:
        la = lab[a]
        lb = lab[b]
        diff = la != lb
        if not diff.any():
            return lab
        la = la[diff]
        lb = lb[diff]
        low = np.minimum(la, lb)
        np.minimum.at(lab, la, low)
        np.minimum.at(lab, lb, low)
        while True:  # pointer jumping: every node points at its root
            jumped = lab[lab]
            if np.array_equal(jumped, lab):
                break
            lab = jumped


def analyze(mesh, matrix, o):
    """Analyse ``mesh`` (transformed by ``matrix``) for the checks in ``o``.

    ``o`` is a dict with the flags and colours; see ``ps_mesh_check``.
    """
    res = empty_result()
    V = len(mesh.vertices)
    if V == 0:
        return res
    E = len(mesh.edges)
    P = len(mesh.polygons)
    L = len(mesh.loops)

    co = _read(mesh.vertices, "co", np.float32, V, 3)
    m = np.array(matrix, dtype=np.float32)
    wco = co @ m[:3, :3].T + m[:3, 3]

    need_faces = o["ngone"] or o["custom"] or o["tris"] or o["elongated"] or o["facet"]
    totals = _read(mesh.polygons, "loop_total", np.int32, P) if need_faces else None

    # --- tessellated shapes -------------------------------------------------
    if (o["ngone"] or o["custom"] or o["tris"] or o["elongated"]) and P:
        mesh.calc_loop_triangles()
        T = len(mesh.loop_triangles)
        tri_verts = _read(mesh.loop_triangles, "vertices", np.int32, T, 3)
        tri_poly = _read(mesh.loop_triangles, "polygon_index", np.int32, T)

        def tris_of(face_mask):
            return wco[tri_verts[face_mask[tri_poly]]].reshape(-1, 3)

        if o["ngone"]:
            mask = totals > 4
            res["ngone_n"] = int(mask.sum())
            res["ngone"] = tris_of(mask)
        if o["custom"]:
            mask = totals == o["custom_n"]
            res["custom_n"] = int(mask.sum())
            res["custom"] = tris_of(mask)
        if o["tris"] or o["elongated"]:
            t = wco[tri_verts[(totals == 3)[tri_poly]]]  # (n, 3, 3)
            if o["tris"]:
                res["tris"] = t.reshape(-1, 3)
            if o["elongated"] and len(t):
                a = np.linalg.norm(t[:, 0] - t[:, 1], axis=1).astype(np.float64)
                b = np.linalg.norm(t[:, 1] - t[:, 2], axis=1).astype(np.float64)
                c = np.linalg.norm(t[:, 2] - t[:, 0], axis=1).astype(np.float64)
                longest = np.maximum(np.maximum(a, b), c)
                s = (a + b + c) / 2.0
                area = np.sqrt(np.maximum(0.0, s * (s - a) * (s - b) * (s - c)))
                ok = area > 0
                ratio = np.zeros_like(area)
                ratio[ok] = longest[ok] * longest[ok] / (2.0 * area[ok])
                keep = ok & (ratio > o["aspect"])
                if keep.any():
                    k = t[keep]
                    res["elongated"] = np.stack(
                        (k[:, 0], k[:, 1], k[:, 1], k[:, 2], k[:, 2], k[:, 0]), axis=1
                    ).reshape(-1, 3)

    # --- edges --------------------------------------------------------------
    any_vert = (o["e_pole"] or o["n_pole"] or o["f_pole"]
                or o["v_bound"] or o["v_alone"] or o["v_inline"])
    need_edges = o["non_manifold"] or any_vert or o["facet"]
    if need_edges:
        ev = _read(mesh.edges, "vertices", np.int32, E, 2)
        loop_edge = _read(mesh.loops, "edge_index", np.int32, L)
        face_count = np.bincount(loop_edge, minlength=E) if E else np.zeros(0, np.int64)

    if o["non_manifold"] and E:
        bad = face_count != 2
        res["non_manifold_n"] = int(bad.sum())
        res["non_manifold"] = wco[ev[bad]].reshape(-1, 3)

    # --- corner groups ------------------------------------------------------
    shared = {}

    def loop_tables():
        """Loop tables both component runs need, built once."""
        if not shared:
            loop_vert = _read(mesh.loops, "vertex_index", np.int32, L).astype(np.int64)
            loop_totals = totals if totals is not None else _read(mesh.polygons, "loop_total", np.int32, P)
            starts = np.cumsum(loop_totals) - loop_totals
            nxt = np.arange(L, dtype=np.int64) + 1
            nxt[starts + loop_totals - 1] = starts
            order = np.argsort(loop_edge, kind="stable")
            first = np.cumsum(face_count) - face_count
            pair = face_count == 2
            shared.update(
                loop_vert=loop_vert, loop_totals=loop_totals, nxt=nxt,
                edge_ids=np.nonzero(pair)[0],
                A=order[first[pair]], B=order[first[pair] + 1],
            )
        return shared

    def corner_groups(split):
        """Number of face groups around each vertex. ``split`` cuts them at
        sharp edges and flat faces (the Unreal view); otherwise only at
        non-manifold edges (a vertex shared by two separate fans)."""
        t = loop_tables()
        loop_vert, nxt, A, B = t["loop_vert"], t["nxt"], t["A"], t["B"]
        if split and len(A):
            sharp_edge = _bool_attr(mesh, "sharp_edge", E)
            sharp_face = _bool_attr(mesh, "sharp_face", P)
            loop_poly = np.repeat(np.arange(P), t["loop_totals"])
            keep = ~sharp_edge[t["edge_ids"]] & ~sharp_face[loop_poly[A]] & ~sharp_face[loop_poly[B]]
            A = A[keep]
            B = B[keep]
        same = loop_vert[A] == loop_vert[B]  # both faces run the edge the same way
        a1 = np.concatenate((A, nxt[A]))
        b1 = np.concatenate((np.where(same, B, nxt[B]), np.where(same, nxt[B], B)))
        lab = _components(L, a1, b1)
        roots = lab == np.arange(L)
        return np.bincount(loop_vert[roots], minlength=V), int(roots.sum())

    # --- vertices -----------------------------------------------------------
    if any_vert:
        ec = np.bincount(ev.ravel(), minlength=V)
        masks = []
        if o["v_alone"]:
            masks.append((ec < 1, o["col_alone"], "alone_n"))
        if o["v_bound"]:
            odd = np.zeros(V, bool)
            if E:
                odd[ev[face_count != 2].ravel()] = True
            groups, _ = corner_groups(False) if L else (np.zeros(V, np.int64), 0)
            masks.append(((ec < 1) | odd | (groups > 1), o["col_bound"], "bound_n"))
        if o["e_pole"]:
            masks.append((ec == 5, o["col_e"], "e_n"))
        if o["n_pole"]:
            masks.append((ec == 3, o["col_n"], "n_n"))
        if o["f_pole"]:
            masks.append((ec > 5, o["col_f"], "f_n"))
        if o["v_inline"]:
            masks.append((ec == 2, o["col_inline"], "inline_n"))

        c1 = np.zeros((V, 4), np.float32)
        c2 = np.zeros((V, 4), np.float32)
        has1 = np.zeros(V, bool)
        has2 = np.zeros(V, bool)
        for mask, col, key in masks:
            res[key] = int(mask.sum())
            second = mask & has1 & ~has2
            first_ = mask & ~has1
            c2[second] = col
            c1[first_] = col
            has2 |= second
            has1 |= first_
        res["point_pos"] = wco[has1]
        res["point_c1"] = c1[has1]
        res["point_c2"] = c2[has1]

    # --- facet ratio --------------------------------------------------------
    if o["facet"]:
        res["phys_verts"] = V
        res["faces"] = P
        res["tris_n"] = int((totals - 2).sum()) if P else 0
        res["render_verts"] = corner_groups(True)[1] if L else 0

    return res
