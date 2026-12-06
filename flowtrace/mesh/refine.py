"""Uniform refinement of 2-D meshes of arbitrary polygons.

Every edge is split at its midpoint and every cell with k corners becomes k quadrilaterals
(corner, edge midpoint, cell centroid, edge midpoint): a quad gives the usual 4 quads, a
triangle 3, a polygon one per corner. The refined mesh covers exactly the same polygonal
domain with the same boundary zones, so two solutions differ by discretisation error only,
which is what a Richardson estimate needs.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .unstructured import UnstructuredMesh, Zone, _renumber_cells, compute_geometry, sort_faces_by_zone


def refine_2d(mesh: UnstructuredMesh) -> Tuple[UnstructuredMesh, np.ndarray]:
    """Return ``(fine mesh, parent)``; ``parent[i]`` is the cell of ``mesh`` that fine cell i lies in."""
    if mesh.dim != 2:
        raise NotImplementedError("uniform refinement is implemented for 2-D meshes")
    if mesh.periodic:
        raise NotImplementedError("refining a mesh with paired periodic zones is not supported")
    if np.any(np.diff(mesh.face_ptr) != 2):
        raise ValueError("a 2-D mesh must have two nodes per face")
    nn, nf, nc = mesh.n_nodes, mesh.n_faces, mesh.n_cells
    geo = compute_geometry(mesh)
    n0 = mesh.face_nodes[mesh.face_ptr[:-1]]
    n1 = mesh.face_nodes[mesh.face_ptr[:-1] + 1]
    mid = nn + np.arange(nf)
    cen = nn + nf + np.arange(nc)
    nodes = np.concatenate([mesh.nodes, 0.5 * (mesh.nodes[n0] + mesh.nodes[n1]), geo.cell_centre[:, :2]])

    # fine cell of (coarse cell, corner node): its position in the cell's node loop
    ptr, loops = mesh.cell_polygons_2d()
    cell_of = np.repeat(np.arange(nc), np.diff(ptr))
    keys = cell_of * (nn + 1) + loops
    order = np.argsort(keys)
    skeys = keys[order]

    def sub(c, v):
        k = c * (nn + 1) + v
        pos = np.searchsorted(skeys, k)
        if np.any(pos >= skeys.size) or np.any(skeys[np.minimum(pos, skeys.size - 1)] != k):
            raise ValueError("inconsistent cell connectivity (a face node is not a corner of its cell)")
        return order[pos]

    P, N = mesh.owner, mesh.neighbour
    inner = N >= 0
    Ni = N[inner]
    # each coarse face in two halves; the direction (owner on the left) is kept
    fa = np.stack([n0, mid], axis=1)
    fb = np.stack([mid, n1], axis=1)
    own_a, own_b = sub(P, n0), sub(P, n1)
    nei_a = np.full(nf, -1, dtype=np.int64)
    nei_b = np.full(nf, -1, dtype=np.int64)
    nei_a[inner] = sub(Ni, n0[inner])
    nei_b[inner] = sub(Ni, n1[inner])
    # new faces edge midpoint -> centroid; walking that way the corner behind the edge direction is on the left
    fo = np.stack([mid, cen[P]], axis=1)
    fn = np.stack([mid[inner], cen[Ni]], axis=1)
    interior = [z for z in mesh.face_zones() if z.type == "interior"]
    zones = {k: Zone(z.id, z.name, z.type, z.kind) for k, z in mesh.zones.items()}
    if interior:
        zin = interior[0].id
    else:
        zin = max(zones) + 1
        zones[zin] = Zone(zin, "interior-refined", "interior", "face")
    faces = np.concatenate([fa, fb, fo, fn]).astype(np.int64)
    owner = np.concatenate([own_a, own_b, sub(P, n0), sub(Ni, n1[inner])]).astype(np.int64)
    neigh = np.concatenate([nei_a, nei_b, sub(P, n1), sub(Ni, n0[inner])]).astype(np.int64)
    fzone = np.concatenate([mesh.face_zone, mesh.face_zone, np.full(nf + int(inner.sum()), zin)]).astype(np.int64)
    cz = mesh.cell_zone[cell_of]
    out = UnstructuredMesh(dim=2, nodes=nodes, face_ptr=np.arange(0, 2 * faces.shape[0] + 1, 2, dtype=np.int64),
                           face_nodes=faces.ravel(), owner=owner, neighbour=neigh, face_zone=fzone,
                           n_cells=int(loops.size), cell_zone=cz, zones=zones, name=mesh.name + "-refined")
    # _renumber_cells sorts cells by zone (stable): apply the same permutation to the parent map
    perm = np.argsort(cz, kind="stable")
    out = sort_faces_by_zone(_renumber_cells(out, cz, out.zones))
    return out, cell_of[perm]

def refine_hex(mesh):
    """Split each hexahedron into eight children sharing edge and face midpoints."""
    if mesh.dim != 3 or mesh.periodic or np.any(np.diff(mesh.face_ptr) != 4):
        raise NotImplementedError("3-D refinement requires non-periodic hexahedra")
    faces = mesh.face_nodes.reshape(-1, 4)
    edges = np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1), axis=-1)
    pairs, inverse = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
    mid = mesh.n_nodes + inverse.reshape(-1, 4)
    centre = mesh.n_nodes + len(pairs) + np.arange(mesh.n_faces)
    cell_offset = int(centre[-1]) + 1
    geo = compute_geometry(mesh)
    nodes = np.vstack((mesh.nodes, mesh.nodes[pairs].mean(axis=1), mesh.nodes[faces].mean(axis=1), geo.cell_centre))
    corners = {}
    side_faces = {}
    parents = []
    polygons, owners, neighbours, zones = [], [], [], []
    interior = next((z.id for z in mesh.face_zones() if z.type == "interior"), None)
    new_zones = dict(mesh.zones)
    if interior is None:
        interior = max(new_zones) + 1
        new_zones[interior] = Zone(interior, "interior-refined", "interior", "face")

    def child(parent, vertex):
        key = (parent, vertex)
        if key not in corners:
            corners[key] = len(parents)
            parents.append(parent)
        return corners[key]

    for f, face in enumerate(faces):
        p, n = mesh.owner[f], mesh.neighbour[f]
        for j, v in enumerate(face):
            polygons.append([v, mid[f, j], centre[f], mid[f, j-1]])
            owners.append(child(p, v))
            neighbours.append(child(n, v) if n >= 0 else -1)
            zones.append(mesh.face_zone[f])
            for parent in (p, n):
                if parent < 0:
                    continue
                key = (parent, mid[f, j])
                if key not in side_faces:
                    side_faces[key] = centre[f]
                    continue
                quad = [mid[f, j], side_faces.pop(key), cell_offset + parent, centre[f]]
                a, b = pairs[mid[f, j] - mesh.n_nodes]
                normal = np.cross(nodes[quad[2]] - nodes[quad[0]], nodes[quad[3]] - nodes[quad[1]])
                if np.dot(normal, mesh.nodes[b] - mesh.nodes[a]) < 0:
                    quad.reverse()
                polygons.append(quad)
                owners.append(child(parent, a))
                neighbours.append(child(parent, b))
                zones.append(interior)
    parents = np.asarray(parents)
    if side_faces or np.any(np.bincount(parents, minlength=mesh.n_cells) != 8):
        raise ValueError("3-D certificate requires closed hexahedral cells")
    cz = mesh.cell_zone[parents]
    out = UnstructuredMesh(dim=3, nodes=nodes, face_ptr=4*np.arange(len(polygons)+1),
                           face_nodes=np.asarray(polygons).ravel(), owner=np.asarray(owners),
                           neighbour=np.asarray(neighbours), face_zone=np.asarray(zones), n_cells=len(parents),
                           cell_zone=cz, zones=new_zones, name=mesh.name + "-refined")
    return sort_faces_by_zone(_renumber_cells(out, cz, new_zones)), parents[np.argsort(cz, kind="stable")]


def refine_marked_2d(mesh, marked):
    """Split marked convex polygons into triangles without hanging faces; return the child-parent map."""
    marked = np.asarray(marked)
    if mesh.dim != 2 or mesh.periodic:
        raise ValueError("local refinement requires a nonperiodic 2-D mesh")
    if marked.dtype != bool or marked.shape != (mesh.n_cells,):
        raise ValueError("marked must be a boolean mask in original cell order")
    if not marked.any():
        return mesh, np.arange(mesh.n_cells)
    ptr, loops = mesh.cell_polygons_2d()
    edges = mesh.face_nodes.reshape(-1, 2)
    centres = compute_geometry(mesh).cell_centre[marked]
    centre = mesh.n_nodes + np.cumsum(marked) - 1
    counts = np.where(marked, np.diff(ptr), 1)
    offsets = np.cumsum(counts) - counts
    parents = np.repeat(np.arange(mesh.n_cells), counts)
    children = {}
    extra_faces, owner, neighbour = [], [], []
    nodes = np.vstack((mesh.nodes, centres))
    for c in np.flatnonzero(marked):
        vertices = loops[ptr[c]:ptr[c+1]]
        for j, v in enumerate(vertices):
            w = vertices[(j+1) % len(vertices)]
            edge = nodes[w] - nodes[v]
            radius = nodes[centre[c]] - nodes[v]
            if edge[0]*radius[1] - edge[1]*radius[0] <= 0:
                raise ValueError("marked polygon is not star-shaped about its centroid")
            children[c, v] = offsets[c] + j
            extra_faces.append((v, centre[c]))
            owner.append(offsets[c] + (j-1) % len(vertices))
            neighbour.append(offsets[c] + j)
    owners = [children.get((c, v), offsets[c]) for c, (v, _) in zip(mesh.owner, edges)]
    neighbours = [children.get((c, w), offsets[c]) if c >= 0 else -1 for c, (_, w) in zip(mesh.neighbour, edges)]
    zones = dict(mesh.zones)
    interior = next((z.id for z in mesh.face_zones() if z.type == "interior"), None)
    if interior is None:
        interior = max(zones) + 1
        zones[interior] = Zone(interior, "interior-refined", "interior", "face")
    faces = np.vstack((edges, extra_faces))
    cz = mesh.cell_zone[parents]
    fine = UnstructuredMesh(dim=2, nodes=nodes, face_ptr=2*np.arange(len(faces)+1), face_nodes=faces.ravel(),
                            owner=np.asarray(owners+owner), neighbour=np.asarray(neighbours+neighbour),
                            face_zone=np.r_[mesh.face_zone, np.full(len(owner), interior)], n_cells=len(parents),
                            cell_zone=cz, zones=zones, name=mesh.name+"-adaptive")
    return sort_faces_by_zone(_renumber_cells(fine, cz, zones)), parents[np.argsort(cz, kind="stable")]


def adapt_velocity_mesh(mesh, velocity, relative_jump):
    """Mark both sides of large interior velocity jumps and locally refine their cells."""
    velocity = np.asarray(velocity)
    if velocity.shape != (mesh.n_cells, mesh.dim) or not np.isfinite(velocity).all():
        raise ValueError("velocity must be a finite cell vector in original mesh order")
    if not np.isfinite(relative_jump) or relative_jump <= 0:
        raise ValueError("relative_jump must be positive and finite")
    interior = mesh.neighbour >= 0
    p, n = mesh.owner[interior], mesh.neighbour[interior]
    jump = np.linalg.norm(velocity[p] - velocity[n], axis=1)
    threshold = relative_jump * np.linalg.norm(velocity, axis=1).max()
    marked = np.zeros(mesh.n_cells, dtype=bool)
    marked[p[jump > threshold]] = True
    marked[n[jump > threshold]] = True
    return refine_marked_2d(mesh, marked)
