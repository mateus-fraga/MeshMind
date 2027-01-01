"""Several pictures of one character or object, each from a side, for one model.

A generator that receives a sheet with the front and the back side by side makes two characters.
Here the sheet is cut into one picture per side, and the sides go together to a tool that reads them all.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from meshmind.neural.pictures import open_rgba

# Side -> (azimuth, elevation) of the camera, in degrees. The names are of who looks at the front, as in
# neural_pixel_match and trellis.cpp: `right` is the camera at +X, which sees the character's own left.
VIEWS: dict[str, tuple[int, int]] = {
    "front": (0, 0), "front_right": (45, 0), "right": (90, 0), "back_right": (135, 0),
    "back": (180, 0), "back_left": (225, 0), "left": (270, 0), "front_left": (315, 0),
    "top": (0, 90), "bottom": (0, -90),
}
SMALL = 256  # size at which the figures are told apart
CAMERA_ANGLE = math.radians(20)  # the orbit that Pixal3D documents
CAMERA_DISTANCE = 3.1192049980163574
FILL = 1 / (2 * CAMERA_DISTANCE * math.tan(CAMERA_ANGLE / 2))  # part of the frame that a 1 m object takes


def _mask(picture: Any) -> Any | None:
    """White where there is a figure. None when the background is neither transparent nor of one color."""
    from PIL import Image, ImageChops

    alpha = picture.getchannel("A")
    if alpha.getextrema()[0] < 13:
        return alpha.point(lambda v: 255 if v > 64 else 0)
    rgb = picture.convert("RGB")
    bands = ImageChops.difference(rgb, Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))).split()
    most = ImageChops.lighter(ImageChops.lighter(bands[0], bands[1]), bands[2])
    found = most.point(lambda v: 255 if v > 24 else 0)
    width, height = found.size
    edge = Image.new("L", (width, height), 255)
    edge.paste(0, (2, 2, max(width - 2, 2), max(height - 2, 2)))
    inside = ImageChops.multiply(found, edge).histogram()[255]
    return found if inside <= 0.02 * edge.histogram()[255] else None


def _figures(mask: Any) -> list[tuple[int, int, int, int]]:
    """Boxes of the large separate figures, in pixels of the picture. Loose hairs and shadows do not count."""
    from PIL import Image

    scale = min(1.0, SMALL / max(mask.size))
    size = (max(1, round(mask.width * scale)), max(1, round(mask.height * scale)))
    small = mask.resize(size, Image.Resampling.BOX).point(lambda v: 255 if v > 100 else 0)
    width, height = small.size
    full = bytearray(small.tobytes())
    found = []
    for start in range(len(full)):
        if not full[start]:
            continue
        full[start] = 0
        queue, area = [start], 0
        x0, y0, x1, y1 = width, height, 0, 0
        while queue:
            at = queue.pop()
            x, y = at % width, at // width
            area += 1
            x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
            for nx in range(max(x - 1, 0), min(x + 2, width)):
                for ny in range(max(y - 1, 0), min(y + 2, height)):
                    if full[ny * width + nx]:
                        full[ny * width + nx] = 0
                        queue.append(ny * width + nx)
        found.append((area, x0, y0, x1, y1))
    if not found:
        return []
    area = max(f[0] for f in found)
    tall = max(f[4] - f[2] + 1 for f in found if f[0] >= area * 0.25)
    large = [f for f in found if f[0] >= area * 0.25 and f[4] - f[2] + 1 >= tall * 0.6]
    return [
        (int(x0 / scale), int(y0 / scale), min(math.ceil((x1 + 1) / scale), mask.width), min(math.ceil((y1 + 1) / scale), mask.height))
        for _, x0, y0, x1, y1 in large
    ]


def _touching(mask: Any) -> int:
    """How many figures side by side a single outline looks like: hands or feet that touch join two into one.

    Each part is as tall as the others, full in the middle and thin where it meets the next one. Half a table is not:
    its leg is at the edge.
    """
    from PIL import Image

    scale = min(1.0, SMALL / max(mask.size))
    whole = mask.crop(mask.getbbox())
    small = whole.resize((max(1, round(whole.width * scale)), max(1, round(whole.height * scale))), Image.Resampling.BOX)
    small = small.point(lambda v: 255 if v > 100 else 0)
    filled = _filled(small, False)
    for count in (4, 3, 2):
        part = small.width / count
        if part < 12:
            continue
        lines, thin = [0], True
        for k in range(1, count):
            at, least = _cut(filled, round(part * (k - 0.25)), round(part * (k + 0.25)))
            thin = thin and least <= 0.15 * max(filled)
            lines.append(at)
        if not thin:
            continue
        pieces = [small.crop((a, 0, b, small.height)) for a, b in zip(lines, [*lines[1:], small.width])]
        boxes = [p.getbbox() for p in pieces]
        if any(b is None or b[3] - b[1] < 0.8 * small.height for b in boxes):
            continue
        if all(_full_in_the_middle(_filled(p.crop(b), False)) for p, b in zip(pieces, boxes)):
            return count
    return 1


def _full_in_the_middle(filled: list[int]) -> bool:
    fifth = max(1, len(filled) // 5)
    edges, middle = filled[:fifth] + filled[-fifth:], filled[2 * fifth:-2 * fifth] or filled
    return sum(middle) / len(middle) > 2 * sum(edges) / len(edges)


def count_figures(image: Path) -> int | None:
    """How many figures a picture shows, separate or side by side and touching. None when the background does not let it be told."""
    try:
        mask = _mask(open_rgba(image))
        if mask is None:
            return None
        found = len(_figures(mask))
        return _touching(mask) if found == 1 else found
    except (ImportError, OSError, ValueError):
        return None


def _filled(mask: Any, across: bool) -> list[int]:
    """Pixels of figure in each column (or row)."""
    from PIL import Image

    turned = mask if not across else mask.transpose(Image.Transpose.TRANSPOSE)
    raw, width = turned.point(lambda v: 1 if v else 0).tobytes(), turned.width
    return [sum(raw[k::width]) for k in range(width)]


def _cut(filled: list[int], low: int, high: int) -> tuple[int, int]:
    """(where to cut between low and high, pixels of figure in the way), in the middle of the emptiest stretch."""
    least = min(filled[low:high])
    runs, start = [], None
    for at in range(low, high + 1):
        inside = at < high and filled[at] == least
        if inside and start is None:
            start = at
        elif not inside and start is not None:
            runs.append((at - start, start))
            start = None
    size, start = max(runs)
    return start + size // 2, least


def _rows(figures: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    """Figures in reading order: those at the same height are one row."""
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(figures, key=lambda b: b[1]):
        middle = (box[1] + box[3]) / 2
        if rows and middle < max(b[3] for b in rows[-1]):
            rows[-1].append(box)
        else:
            rows.append([box])
    return [sorted(row) for row in rows]


def split_views(image_path: Path, output_dir: Path, *, views: list[str], name: str = "view") -> dict[str, Any]:
    """Cut a sheet with several sides of ONE character into one picture per side, all at the same scale."""
    from PIL import Image

    source, out = Path(image_path), Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Picture not found: {source}")
    if len(views) < 2 or len(set(views)) != len(views):
        raise ValueError("views has to name each side once, two or more, in the order they are in the picture.")
    for view in views:
        if view not in VIEWS:
            raise ValueError(f"Unknown view '{view}'. Use: {', '.join(VIEWS)}.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,55}", name):
        raise ValueError(f"'{name}' is not a valid name: use letters without accents, digits, _ and -.")
    sheet = open_rgba(source)
    mask = _mask(sheet)
    if mask is None:
        raise ValueError("The background is not transparent nor of one color, so the figures cannot be told apart. Cut out the background first.")
    figures, warnings = _figures(mask), []
    if not figures:
        raise ValueError("No figure was found in the picture.")
    if len(figures) == len(views):
        crops = []
        rows = _rows(figures)
        filled = _filled(mask, True)
        lines = [0, *(_cut(filled, *sorted((max(b[3] for b in a), min(b[1] for b in c) + 1)))[0] for a, c in zip(rows, rows[1:])), sheet.height]
        for row, top, bottom in zip(rows, lines, lines[1:]):
            filled = _filled(mask.crop((0, top, sheet.width, bottom)), False)
            columns, blocked = [0], 0
            for a, c in zip(row, row[1:]):
                at, least = _cut(filled, *sorted((min(a[2], sheet.width - 1), c[0] + 1)))
                columns.append(at)
                blocked = max(blocked, least)
            if blocked:
                warnings.append("The figures overlap: a piece of one is in the picture of the other. Look at them.")
            crops += [(a, top, b, bottom) for a, b in zip(columns, [*columns[1:], sheet.width])]
    elif len(figures) == 1:
        # Hands or tails that touch make one figure of all: cut where there is least of it, near equal parts.
        left, _, right, _ = mask.getbbox()
        filled, part = _filled(mask, False), (right - left) / len(views)
        columns = [0]
        for k in range(1, len(views)):
            at, least = _cut(filled, round(left + part * (k - 0.25)), round(left + part * (k + 0.25)))
            if least > 0.25 * max(filled):
                raise ValueError(f"The picture shows one figure, and not {len(views)} side by side.")
            if least:
                warnings.append(f"{views[k - 1]} and {views[k]} touch: cut through {least} pixels at x={at}. A hand or a tail may be missing a piece. Look at them.")
            columns.append(at)
        crops = [(a, 0, b, sheet.height) for a, b in zip(columns, [*columns[1:], sheet.width])]
    else:
        raise ValueError(f"views names {len(views)} side(s), and the picture shows {len(figures)} figures.")

    pieces = []
    for box in crops:
        inside = mask.crop(box).getbbox()
        if inside is None:
            raise ValueError("One of the parts is empty: check views.")
        pieces.append((box[0] + inside[0], box[1] + inside[1], box[0] + inside[2], box[1] + inside[3]))
    heights = [b[3] - b[1] for b, view in zip(pieces, views) if VIEWS[view][1] == 0]
    if heights and max(heights) > 1.12 * min(heights):
        warnings.append("The sides do not have the same height in the sheet: the model may come out deformed.")
    side = math.ceil(max(max(b[2] - b[0], b[3] - b[1]) for b in pieces) * 1.1)
    plain = (0, 0, 0, 0) if sheet.getchannel("A").getextrema()[0] < 13 else sheet.getpixel((0, 0))
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for box, view in zip(pieces, views):
        path = out / f"{name}_{view}.png"
        if path.resolve() == source.resolve():
            raise ValueError("The name would overwrite the sheet: choose another name or folder.")
        canvas = Image.new("RGBA", (side, side), plain)
        canvas.paste(sheet.crop(box), ((side - (box[2] - box[0])) // 2, (side - (box[3] - box[1])) // 2))
        canvas.save(path)
        written[view] = str(path)
    return {
        "source_image": str(source), "views": written, "size_px": side, "warnings": warnings,
        "next": "Open every picture. Is each side named right? In `right` the face looks to the left of the picture, and in "
                "`left` to the right. Then pass views to neural_generate_asset.",
    }


def check_views(pictures: dict[str, Path]) -> dict[str, Path]:
    """The sides in order, the front first."""
    unknown = [view for view in pictures if view not in VIEWS]
    if unknown:
        raise ValueError(f"Unknown view: {', '.join(unknown)}. Use: {', '.join(VIEWS)}.")
    if "front" not in pictures:
        raise ValueError("The front is missing: pass it in image_path, or as views.front.")
    for view, path in pictures.items():
        if not path.is_file():
            raise FileNotFoundError(f"Picture of view '{view}' not found: {path}")
    if len({path.resolve() for path in pictures.values()}) != len(pictures):
        raise ValueError("The same picture was passed for two sides.")
    return {view: pictures[view] for view in VIEWS if view in pictures}


def view_arguments(pictures: dict[str, Path]) -> list[str]:
    """The other sides, as trellis.cpp reads them: --view PATH:AZIMUTH:ELEVATION. The front goes in {image}."""
    return [word for view, path in pictures.items() if view != "front"
            for word in ("--view", f"{path}:{VIEWS[view][0]}:{VIEWS[view][1]}")]


def write_rig(pictures: dict[str, Path], folder: Path, size: int = 1024) -> Path:
    """Folder with the pictures and transforms.json, as the multi-view script of Pixal3D reads them."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    cut = {}
    for view, path in pictures.items():
        picture = open_rgba(path)
        mask = _mask(picture)
        box = mask.getbbox() if mask is not None else None
        cut[view] = picture.crop(box) if box else picture
    # Every side of the same object is equally tall. From above there is no height to compare.
    level = {view: p for view, p in cut.items() if VIEWS[view][1] == 0}
    widest = max(p.width / p.height for p in level.values())
    tall = size * FILL / max(1.0, widest)
    frames = []
    for view, picture in cut.items():
        # From above, the object is as wide as from the front.
        ratio = tall / picture.height if view in level else tall * cut["front"].width / cut["front"].height / picture.width
        small = picture.resize((max(1, round(picture.width * ratio)), max(1, round(picture.height * ratio))), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.paste(small, ((size - small.width) // 2, (size - small.height) // 2))
        canvas.save(folder / f"{view}.png")
        azimuth, elevation = (math.radians(v) for v in VIEWS[view])
        away = (math.cos(elevation) * math.sin(azimuth), -math.cos(elevation) * math.cos(azimuth), math.sin(elevation))
        right = (math.cos(azimuth), math.sin(azimuth), 0.0)
        up = (away[1] * right[2] - away[2] * right[1], away[2] * right[0] - away[0] * right[2], away[0] * right[1] - away[1] * right[0])
        matrix = [[round(right[k], 9), round(up[k], 9), round(away[k], 9), round(away[k] * CAMERA_DISTANCE, 9)] for k in range(3)]
        frames.append({"file_path": f"{view}.png", "name": view, "transform_matrix": [*matrix, [0.0, 0.0, 0.0, 1.0]]})
    rig = {"camera_angle_x": CAMERA_ANGLE, "mesh_scale": 1.0, "frames": frames}
    (folder / "transforms.json").write_text(json.dumps(rig, indent=2) + "\n", encoding="utf-8")
    return folder
