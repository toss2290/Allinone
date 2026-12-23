"""Interior faces check for the Poly Source "Check Objects" overlay.

An *interior face* is a wall left inside a volume: joining two shells that
touch or overlap leaves their common wall inside the union, a surface a
slicer cannot make sense of. Topology alone cannot tell such a wall from a
piece of shell, so the check asks a physical question: is there material on
**both** sides of the face?

The approach follows the "Interior faces" check of Mesh Check GPU edition by
Jeremy Legigan (Pistiwique), GPL-3.0-or-later, reimplemented here on bmesh so
it fits the way the rest of Poly Source reads a mesh (see POLY_SOURCE_LICENSE.txt):

1. Faces connected through manifold edges (exactly two faces) form regions
   that are interior or not as a whole.
2. A wall can only end on a *crowded* edge (three faces or more), so only the
   regions touching one are candidates; everything else is skipped, which is
   what keeps this affordable on a large mesh.
3. Each candidate region is judged on a handful of its faces, by majority.
   For one face, rays are cast from a point just off each side of it: material
   there means a ray meets the mesh from *inside*, that is a surface whose
   normal points the same way as the ray. A ray that escapes, or meets a
   surface facing it, is in open air.
"""

import math

from mathutils.bvhtree import BVHTree

# How many faces of a region are put to the test. A region is one surface, so
# a few of its faces answer for all; the margin absorbs a ray that grazed an
# edge or escaped through a hole.
SAMPLES_PER_REGION = 8

# Rays leave a point just off a face along its normal, plus four more spread
# around it at about 55 degrees, turned off the face's own axes so a box does
# not send them along its edges. Five rays and a majority, because a single
# one can meet another interior wall first, whose normal, drawn by hand,
# points anywhere.
_RAY_TILT = math.radians(55)
_RAY_TURNS = tuple(math.radians(20 + 90 * k) for k in range(4))


def _has_material(tree, origin, normal):
    """Whether the point ``origin`` lies in material, judged along ``normal``.

    ``normal`` is the direction the test looks in; the caller passes the
    face normal for one side and its opposite for the other.
    """
    u = normal.orthogonal().normalized()
    v = normal.cross(u)
    directions = [normal]
    for turn in _RAY_TURNS:
        directions.append(
            normal * math.cos(_RAY_TILT)
            + (u * math.cos(turn) + v * math.sin(turn)) * math.sin(_RAY_TILT)
        )

    inside = 0
    for direction in directions:
        _location, hit_normal, _index, _distance = tree.ray_cast(origin, direction)
        if hit_normal is not None and hit_normal.dot(direction) > 0.0:
            inside += 1
    return inside * 2 > len(directions)


def _material_on_both_sides(tree, face, step):
    normal = face.normal.copy()
    if normal.length < 1e-9:  # degenerate face: nothing to say about it
        return False
    normal.normalize()
    centre = face.calc_center_median()
    return (
        _has_material(tree, centre + normal * step, normal)
        and _has_material(tree, centre - normal * step, -normal)
    )


def _extent(bm):
    """Largest side of the mesh's bounding box (local space)."""
    return max(max(axis) - min(axis) for axis in zip(*(v.co for v in bm.verts)))


def interior_regions(bm):
    """The candidate regions: lists of face indices touching a crowded edge.

    Split from :func:`find_interior_faces` so the grouping can be checked
    without any ray casting.
    """
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.index_update()

    face_count = len(bm.faces)
    if face_count == 0:
        return []

    parent = list(range(face_count))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    crowded = []
    for edge in bm.edges:
        linked = edge.link_faces
        count = len(linked)
        if count == 2:
            a, b = find(linked[0].index), find(linked[1].index)
            if a != b:
                parent[a] = b
        elif count > 2:
            crowded.extend(face.index for face in linked)

    if not crowded:
        return []

    candidates = {find(i) for i in crowded}
    regions = {}
    for i in range(face_count):
        root = find(i)
        if root in candidates:
            regions.setdefault(root, []).append(i)
    return list(regions.values())


def find_interior_faces(bm):
    """The faces of ``bm`` that are walls inside a volume, as BMFace objects."""
    regions = interior_regions(bm)
    if not regions:
        return []

    try:
        bm.normal_update()
    except Exception:
        pass

    tree = BVHTree.FromBMesh(bm)
    # Enough to step off the face itself without crossing a neighbouring wall:
    # a ten-thousandth of the mesh's extent.
    step = _extent(bm) * 1e-4 or 1e-6

    faces = bm.faces
    interior = []
    last = SAMPLES_PER_REGION - 1
    for members in regions:
        count = len(members)
        if count <= SAMPLES_PER_REGION:
            picks = members
        else:
            picks = [members[(k * (count - 1)) // last] for k in range(SAMPLES_PER_REGION)]
        votes = sum(1 for i in picks if _material_on_both_sides(tree, faces[i], step))
        if votes * 2 > len(picks):
            interior.extend(faces[i] for i in members)
    return interior
