"""Keypoints: named sets of points placed after a label's template, or free points."""

import math
import uuid
from dataclasses import dataclass, field
from typing import Optional

# What an attribute can take, as the application names it.
ATTRIBUTE_KINDS = ("bool", "choice", "multichoice", "number", "text")


@dataclass
class Keypoint:
    """
    One point, in image pixels. ``slot`` is its index in the label's template
    (None for a free point); ``attributes`` the values given to the label's
    attributes, by name.
    """

    x: float
    y: float
    slot: Optional[int] = None
    attributes: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Keypoint":
        return cls(
            x=float(d["x"]),
            y=float(d["y"]),
            slot=d.get("slot"),
            attributes=dict(d.get("attributes") or {}),
        )

    def to_dict(self) -> dict:
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise ValueError(f"a keypoint needs a finite position, not ({self.x}, {self.y})")
        d = {"x": float(self.x), "y": float(self.y)}
        if self.slot is not None:
            d["slot"] = int(self.slot)
        if self.attributes:
            d["attributes"] = dict(self.attributes)
        return d


@dataclass
class KeypointSet:
    """
    The points of one object: for a label with a template, one point per named
    slot (a set may miss some); for a label without one, a single free point.
    """

    points: list = field(default_factory=list)
    label_id: Optional[int] = None
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    @classmethod
    def from_dict(cls, d: dict) -> "KeypointSet":
        return cls(
            points=[Keypoint.from_dict(p) for p in d.get("points", [])],
            label_id=d.get("labelId"),
            id=d.get("id") or str(uuid.uuid4()),
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "labelId": self.label_id,
            "points": [p.to_dict() for p in self.points],
        }

    def named(self, template: list) -> dict:
        """The set's points by template name."""
        return {template[p.slot]: p for p in self.points if p.slot is not None}


def attribute_problem(attributes: list) -> Optional[str]:
    """Why a label's attribute definitions cannot be used, if they cannot."""
    seen = set()
    for a in attributes:
        name = (a.get("name") or "").strip()
        if not name:
            return "Every attribute needs a name"
        if name in seen:
            return f"Two attributes are named {name!r}"
        seen.add(name)
        kind = a.get("kind")
        if kind not in ATTRIBUTE_KINDS:
            return f"{name!r}: the kind must be one of {', '.join(ATTRIBUTE_KINDS)}"
        options = a.get("options") or []
        if kind in ("choice", "multichoice"):
            if not options:
                return f"{name!r} needs at least one option"
            if len(set(options)) != len(options):
                return f"{name!r} has the same option twice"
        low, high = a.get("min"), a.get("max")
        if low is not None and high is not None and low >= high:
            return f"{name!r}: the minimum must be below the maximum"
    return None


def template_problem(template: dict) -> Optional[str]:
    """Why a keypoint template cannot be used, if it cannot."""
    points = template.get("points") or []
    if not points:
        return "A template needs at least one point"
    if any(not (p or "").strip() for p in points):
        return "Every template point needs a name"
    if len(set(points)) != len(points):
        return "Two template points have the same name"
    for edge in template.get("edges") or []:
        a, b = edge
        if a == b or not (0 <= a < len(points) and 0 <= b < len(points)):
            return f"The edge {list(edge)} does not join two points of the template"
    return None
