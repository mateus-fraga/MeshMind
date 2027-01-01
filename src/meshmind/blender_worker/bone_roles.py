"""What a bone is, by its name. Only the standard library: the server and Blender both read it."""

from __future__ import annotations

import re

SIDES = {"l": "left", "left": "left", "r": "right", "right": "right"}
FINGERS = re.compile(r"thumb|index|middle|ring|pinky|little|finger")
# The first match wins.
ROLES = (
    ("shoulder", re.compile(r"shoulder|clavicle|collar")),
    ("lower_arm", re.compile(r"forearm|lowerarm|elbow")),
    ("upper_arm", re.compile(r"upperarm|^arm")),
    ("hand", re.compile(r"hand|wrist")),
    ("toe", re.compile(r"toe|ball")),
    ("upper_leg", re.compile(r"upleg|upperleg|thigh")),
    ("lower_leg", re.compile(r"lowerleg|shin|calf|knee|^leg")),
    ("foot", re.compile(r"foot|ankle")),
    ("hips", re.compile(r"hip|pelvis")),
    ("head", re.compile(r"^head$")),
    ("neck", re.compile(r"neck")),
    ("spine", re.compile(r"spine|chest|torso")),
)
PAIRED = {"shoulder", "upper_arm", "lower_arm", "hand", "upper_leg", "lower_leg", "foot", "toe"}
HUMANOID = ("upper_arm", "lower_arm", "hand", "upper_leg", "lower_leg", "foot")
# The 15 bones a Unity Humanoid asks for.
REQUIRED = {"hips", "spine", "head"} | {f"{side}_{role}" for side in ("left", "right") for role in HUMANOID}


def words(name: str) -> list[str]:
    name = name.rsplit(":", 1)[-1]  # mixamorig:LeftArm
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return [w for w in re.split(r"[^a-z]+", name.lower()) if w and w not in {"b", "def", "bip", "bone", "joint", "jnt"}]


def side(name: str) -> tuple[str | None, str]:
    """(side, the name without it)."""
    parts = words(name)
    found = next((SIDES[w] for w in parts if w in SIDES), None)
    return found, "".join(w for w in parts if w not in SIDES)


def role(name: str) -> str | None:
    """`left_upper_arm`, `hips`, ... or None for a bone with no common part, such as a tail."""
    which, rest = side(name)
    if FINGERS.search(rest) or rest.startswith("front") or rest.endswith("end"):
        return None
    found = next((r for r, pattern in ROLES if pattern.search(rest)), None)
    if found in PAIRED:
        return f"{which}_{found}" if which else None
    return found


def roles(parents: dict[str, str | None]) -> dict[str, str]:
    """The role of each bone of a skeleton, given the parent of each. A name alone may not be enough:
    LeftLeg is the shin of Mixamo, and the thigh of a skeleton that also has LeftShin."""
    found = {name: r for name in parents if (r := role(name))}
    for name, what in list(found.items()):
        above = parents[name]
        while above is not None and found.get(above) is None:
            above = parents.get(above)
        for low, high in (("lower_leg", "upper_leg"), ("lower_arm", "upper_arm")):
            which = what.split("_", 1)[0]
            if what == f"{which}_{low}" and above and found.get(above) == what and f"{which}_{high}" not in found.values():
                found[above] = f"{which}_{high}"
    return found
