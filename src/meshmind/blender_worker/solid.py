"""Turns a torn, fused mesh into one closed body, with numpy only. No bpy here, so that it can be tested alone.

The body is filled as small cubes. There it is easy to close holes, to cut between parts that are far apart in the
skeleton (a hand and a thigh) and to take off thin tufts. Then a new surface is made around what is left.
"""

from __future__ import annotations

from typing import Any

import numpy as np

AXES = (0, 1, 2)
MAX_CELLS = 45_000_000


def _shift(grid: Any, axis: int, step: int, empty: Any) -> Any:
    out = np.full_like(grid, empty)
    size = grid.shape[axis]
    if abs(step) >= size:
        return out
    to, source = [slice(None)] * 3, [slice(None)] * 3
    to[axis], source[axis] = (slice(step, None), slice(None, size - step)) if step > 0 else (slice(None, size + step), slice(-step, None))
    out[tuple(to)] = grid[tuple(source)]
    return out


def near(mask: Any, reach: float) -> Any:
    """Distance to the nearest True, in cubes, exact up to reach and reach + 1 past it."""
    steps, far = int(np.ceil(reach)), float(reach + 1) ** 2
    square = np.where(mask, np.float32(0), np.float32(far))
    for axis in AXES:
        best = square.copy()
        for k in range(1, steps + 1):
            for step in (k, -k):
                moved = _shift(square, axis, step, np.float32(far))
                moved += np.float32(k * k)
                np.minimum(best, moved, out=best)
        square = best
    return np.sqrt(np.minimum(square, far))


def flood(free: Any, start: Any) -> Any:
    """Every free cube that can be reached from start."""
    seen = start & free
    while True:
        before = int(seen.sum())
        for axis in AXES:
            look, room = np.moveaxis(seen, axis, 0), np.moveaxis(free, axis, 0)
            for i in range(1, len(look)):
                look[i] |= look[i - 1] & room[i]
            for i in range(len(look) - 2, -1, -1):
                look[i] |= look[i + 1] & room[i]
        if int(seen.sum()) == before:
            return seen


def outside(solid: Any) -> Any:
    start = np.zeros_like(solid)
    start[0, 0, 0] = True  # the grid has a margin
    return flood(~solid, start)


def rasterize(corners: Any, low: Any, size: float, shape: Any) -> Any:
    """Cubes crossed by the triangles (n, 3, 3)."""
    grid = np.zeros(shape, dtype=bool)
    sides = np.stack([np.linalg.norm(corners[:, i] - corners[:, i - 1], axis=1) for i in range(3)])
    steps = np.maximum(1, np.ceil(sides.max(axis=0) / (size * 0.45))).astype(int)
    for count in np.unique(steps):
        chosen = corners[steps == count]
        i, j = np.meshgrid(np.arange(count + 1), np.arange(count + 1), indexing="ij")
        keep = i + j <= count
        u, v = (i[keep] / count)[:, None], (j[keep] / count)[:, None]
        for part in np.array_split(chosen, max(1, len(chosen) * len(u) // 2_000_000)):
            points = part[:, None, 0] * (1 - u - v) + part[:, None, 1] * u + part[:, None, 2] * v
            cells = ((points.reshape(-1, 3) - low) / size).astype(int)
            grid[tuple(cells.T)] = True
    return grid


def fill(shell: Any, inner: Any, most: int) -> tuple[Any, int, float]:
    """(body, cubes that the widest closed hole measures, share of the inner points that are inside)."""
    best = None
    for reach in range(0, most + 1):
        gap = near(shell, reach) if reach else None
        out = outside(shell if gap is None else gap <= reach)
        if reach:
            out = (near(out, reach) <= reach) & ~shell
        solid = ~out
        share = float(solid[tuple(inner.T)].mean())
        if best is None or share > best[2] + 0.02:
            best = (solid, reach * 2, share)
        if share >= 0.9:
            break
    return best  # type: ignore[return-value]


def to_segment(points: Any, a: Any, b: Any) -> Any:
    way = b - a
    along = np.clip((points - a) @ way / max(float(way @ way), 1e-12), 0, 1)
    return np.linalg.norm(points - a - along[:, None] * way, axis=1)


def thickness(bones: list[tuple[Any, Any]], body: Any, low: Any, size: float, least: float, most: float) -> list[float]:
    """How thick the body is around each bone: the middle value of rays to the skin, all around its line.

    A bone that is off center, or a side where another part is fused, changes few of the rays.
    """
    far = np.arange(1, int(most / size) + 1)
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    out = []
    for a, b in bones:
        way = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        side = np.cross(way, (1.0, 0, 0) if abs(way[0]) < 0.7 else (0, 1.0, 0))
        side /= np.linalg.norm(side)
        rays = np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * np.cross(way, side)
        found: list[float] = []
        for t in (0.2, 0.35, 0.5, 0.65, 0.8):
            middle = a + (b - a) * t
            cells = ((middle + rays[:, None] * (far[:, None] * size) - low) / size).astype(int)
            cells = np.clip(cells, 0, np.array(body.shape) - 1)
            inside = body[cells[..., 0], cells[..., 1], cells[..., 2]]
            if not body[tuple(np.clip(((middle - low) / size).astype(int), 0, np.array(body.shape) - 1))]:
                continue
            found += list(np.where(inside.all(axis=1), len(far), (~inside).argmax(axis=1)) * size)
        out.append(max(least, float(np.median(found))) if found else least)
    return out


def label(points: Any, bones: list[tuple[Any, Any]], thick: list[float], limbs: list[bool]) -> tuple[Any, Any]:
    """(bone that each point belongs to, its distance in thicknesses). Far from its own skin, a limb claims less."""
    best, which = np.full(len(points), np.inf, dtype=np.float32), np.zeros(len(points), dtype=np.int16)
    for i, ((a, b), width, limb) in enumerate(zip(bones, thick, limbs)):
        away = (to_segment(points, a, b) / width).astype(np.float32)
        if limb:
            away = np.where(away > 1.6, 2 * away - np.float32(1.6), away)
        closer = away < best
        best[closer], which[closer] = away[closer], i
    return which, best


def grow(body: Any, seeds: Any, reach: int = 18) -> Any:
    """Each bone grows inside the body from its core to the skin, the deepest cubes first, so that two parts meet at the
    narrowest place between them. seeds: the bone of each core cube, -1 elsewhere. Cubes never reached stay at -1."""
    depth = np.ceil(near(~body, reach)).astype(np.int16).ravel()
    depth[~body.ravel()] = 0  # the grid has a margin, so that no neighbor wraps around
    owner = np.where(body, seeds, np.int16(-1)).astype(np.int16).ravel()
    steps = (body.shape[1] * body.shape[2], body.shape[2], 1)
    offsets = [s * way for s in steps for way in (1, -1)]
    fresh = np.nonzero(owner >= 0)[0]
    late, late_owner = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)
    for level in range(int(depth.max()), 0, -1):
        ready = (owner[late] < 0) & (depth[late] >= level)
        now, now_owner = late[ready], late_owner[ready]
        waiting = (owner[late] < 0) & ~ready
        late, late_owner = late[waiting], late_owner[waiting]
        now, first = np.unique(now, return_index=True)
        owner[now] = now_owner[first]
        fresh = np.concatenate([fresh, now])
        while len(fresh):
            found = np.concatenate([fresh + o for o in offsets])
            whose = np.tile(owner[fresh], len(offsets))
            free = (owner[found] < 0) & (depth[found] > 0)
            found, whose = found[free], whose[free]
            deep = depth[found] >= level
            late, late_owner = np.concatenate([late, found[~deep]]), np.concatenate([late_owner, whose[~deep]])
            fresh, first = np.unique(found[deep], return_index=True)
            owner[fresh] = whose[deep][first]
        late, first = np.unique(late, return_index=True)
        late_owner = late_owner[first]
    return owner.reshape(body.shape)


def settle(owner: Any, edges: Any, apart: Any, rounds: int = 12) -> tuple[Any, int]:
    """(owner of each vertex, edges that still join parts far apart). A vertex beside a cut may have been given to the wrong side."""
    owner = owner.copy()
    both = np.concatenate([edges, edges[:, ::-1]])
    for _ in range(rounds):
        wrong = apart[owner[both[:, 0]], owner[both[:, 1]]]
        if not wrong.any():
            break
        votes = np.zeros((len(owner), len(apart)), dtype=np.int32)
        np.add.at(votes, (both[:, 0], owner[both[:, 1]]), 1)
        rows = np.unique(both[wrong, 0])
        friends = (votes[rows] * ~apart[owner[rows]]).sum(axis=1)
        strangers = votes[rows] * apart[owner[rows]]
        flip = strangers.sum(axis=1) > friends
        if not flip.any():
            break
        owner[rows[flip]] = strangers[flip].argmax(axis=1)
    return owner, int(apart[owner[edges[:, 0]], owner[edges[:, 1]]].sum())


def part(solid: Any, which: Any, apart: Any) -> Any:
    """Cubes to remove so that parts that are apart in the skeleton stop touching. which is -1 outside the body.

    At the skin it looks two cubes away: the smooth surface would bridge a single empty one.
    """
    flat, cut = which.ravel(), np.zeros(solid.size, dtype=bool)
    skin = solid & (near(~solid, 1) <= 1)
    for cubes, reach in ((np.nonzero(solid.ravel())[0], 1), (np.nonzero(skin.ravel())[0], 2)):
        mine = flat[cubes]
        for x in range(-reach, reach + 1):
            for y in range(-reach, reach + 1):
                for z in range(-reach, reach + 1):
                    if max(abs(x), abs(y), abs(z)) != reach:
                        continue
                    other = flat[cubes + (x * solid.shape[1] + y) * solid.shape[2] + z]
                    cut[cubes] |= (other >= 0) & apart[mine, other]
    return cut.reshape(solid.shape)


def opened(solid: Any, reach: float) -> Any:
    """Without what is thinner than twice the reach."""
    core = near(~solid, reach) > reach
    return near(core, reach) <= reach


def smooth(values: Any, width: float) -> Any:
    steps = int(np.ceil(width * 3))
    weights = np.exp(-0.5 * (np.arange(-steps, steps + 1) / width) ** 2)
    weights /= weights.sum()
    for axis in AXES:
        total = np.zeros_like(values)
        for k, weight in zip(range(-steps, steps + 1), weights):
            total += np.float32(weight) * (values if k == 0 else _shift(values, axis, k, values.flat[0]))
        values = total
    return values


def surface(field: Any) -> tuple[Any, Any]:
    """(vertices in cubes, triangles) where the field crosses zero. Each cube is six tetrahedra, so it is always closed."""
    field = np.where(np.abs(field) < 1e-4, np.float32(-1e-4), field)
    nx, ny, nz = field.shape
    flat = field.ravel()
    offsets = np.array([(c & 1) * ny * nz + (c >> 1 & 1) * nz + (c >> 2 & 1) for c in range(8)])
    inside = field > 0
    mixed = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int8)
    for c in range(8):
        mixed += inside[c & 1:nx - 1 + (c & 1), (c >> 1 & 1):ny - 1 + (c >> 1 & 1), (c >> 2 & 1):nz - 1 + (c >> 2 & 1)]
    i, j, k = np.nonzero((mixed > 0) & (mixed < 8))
    base = i * ny * nz + j * nz + k
    pairs, ways = [], []
    for order in ((1, 2, 4), (1, 4, 2), (2, 1, 4), (2, 4, 1), (4, 1, 2), (4, 2, 1)):
        corners = base[:, None] + offsets[[0, order[0], order[0] | order[1], 7]]
        full = flat[corners] > 0
        count = full.sum(axis=1)
        for amount in (1, 2, 3):
            rows = count == amount
            if not rows.any():
                continue
            # Full corners first, each group in its own order.
            sort = np.argsort(~full[rows], axis=1, kind="stable")
            c = np.take_along_axis(corners[rows], sort, axis=1)
            edges = {1: [(0, 1), (0, 2), (0, 3)], 3: [(0, 3), (1, 3), (2, 3)], 2: [(0, 2), (0, 3), (1, 3), (1, 2)]}[amount]
            line = np.stack([c[:, e] for e in edges], axis=1)
            for tri in ((0, 1, 2),) if amount != 2 else ((0, 1, 2), (0, 2, 3)):
                pairs.append(line[:, tri])
                ways.append(c[:, [0, 3]])
    pairs, ways = np.concatenate(pairs), np.concatenate(ways)
    ends = np.sort(pairs.reshape(-1, 2), axis=1)
    keys, index = np.unique(ends[:, 0] * flat.size + ends[:, 1], return_inverse=True)
    a, b = keys // flat.size, keys % flat.size

    def place(at: Any) -> Any:
        return np.stack([at // (ny * nz), at // nz % ny, at % nz], axis=-1).astype(np.float64)

    share = np.clip(flat[a] / (flat[a] - flat[b]), 0.05, 0.95)[:, None]
    points, faces = place(a) * (1 - share) + place(b) * share, index.reshape(-1, 3)
    normal = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    # Outward: from a full corner to an empty one.
    turned = (normal * (place(ways[:, 1]) - place(ways[:, 0]))).sum(axis=1) < 0
    faces[turned] = faces[turned][:, ::-1]
    return points, faces
