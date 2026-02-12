"""Hex grid helpers for a flat-top layout.
Clean-room implementation inspired by standard axial/cube math.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Axial_Point:
    q: int
    r: int


@dataclass(frozen=True)
class Hex:
    q: float
    r: float
    s: float

    def __post_init__(self) -> None:
        if round(self.q + self.r + self.s, 6) != 0:
            raise ValueError("Cube coords must satisfy q + r + s = 0")


def Axial_Hex(axial: Axial_Point) -> Hex:
    return Hex(axial.q, axial.r, -axial.q - axial.r)


def hex_add(a: Hex, b: Hex) -> Hex:
    return Hex(a.q + b.q, a.r + b.r, a.s + b.s)


def hex_subtract(a: Hex, b: Hex) -> Hex:
    return Hex(a.q - b.q, a.r - b.r, a.s - b.s)


def hex_length(h: Hex) -> float:
    return (abs(h.q) + abs(h.r) + abs(h.s)) / 2


def hex_distance(a: Hex, b: Hex) -> float:
    return hex_length(hex_subtract(a, b))


# Neighbor directions for axial coordinates (q, r)
AXIAL_DIRECTIONS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]


def axial_neighbors(axial: Axial_Point) -> List[Axial_Point]:
    return [Axial_Point(axial.q + dq, axial.r + dr) for dq, dr in AXIAL_DIRECTIONS]


@dataclass(frozen=True)
class Orientation:
    f0: float
    f1: float
    f2: float
    f3: float
    b0: float
    b1: float
    b2: float
    b3: float
    start_angle: float


layout_flat = Orientation(
    1.5, 0.0, math.sqrt(3.0) / 2.0, math.sqrt(3.0),
    2.0 / 3.0, 0.0, -1.0 / 3.0, math.sqrt(3.0) / 3.0,
    0.0,
)


@dataclass(frozen=True)
class Layout:
    orientation: Orientation
    size: Point
    origin: Point


def hex_to_pixel(layout: Layout, h: Hex) -> Point:
    m = layout.orientation
    x = (m.f0 * h.q + m.f1 * h.r) * layout.size.x + layout.origin.x
    y = (m.f2 * h.q + m.f3 * h.r) * layout.size.y + layout.origin.y
    return Point(x, y)


def pixel_to_hex(layout: Layout, p: Point) -> Hex:
    m = layout.orientation
    px = (p.x - layout.origin.x) / layout.size.x
    py = (p.y - layout.origin.y) / layout.size.y
    q = m.b0 * px + m.b1 * py
    r = m.b2 * px + m.b3 * py
    return Hex(q, r, -q - r)


def _corner_offset(layout: Layout, corner: int) -> Point:
    angle = 2.0 * math.pi * (layout.orientation.start_angle - corner) / 6.0
    return Point(layout.size.x * math.cos(angle), layout.size.y * math.sin(angle))


def polygon_corners(layout: Layout, h: Hex) -> List[Point]:
    center = hex_to_pixel(layout, h)
    corners: List[Point] = []
    for i in range(6):
        offset = _corner_offset(layout, i)
        corners.append(Point(round(center.x + offset.x, 2), round(center.y + offset.y, 2)))
    return corners
