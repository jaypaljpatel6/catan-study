"""Hex tile and vertex primitives for the Catan board."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from hexLib import Axial_Point, Axial_Hex, Point


@dataclass(frozen=True)
class Resource:
    type: str
    num: Optional[int]


class hexTile:
    """Single hex tile on the board."""

    def __init__(self, hex_index: int, resource: Resource, axial_coords: Axial_Point):
        self.index = hex_index
        self.resource = resource
        self.coord = axial_coords
        self.hex = Axial_Hex(axial_coords)
        self.pixelCenter: Optional[Point] = None
        self.neighborList: List[int] = []
        self.robber = False

    def displayHexInfo(self) -> None:
        print(f"Index:{self.index}; Resource:{self.resource}; Axial:{self.coord}")


class Vertex:
    """Graph vertex for settlements/cities."""

    def __init__(self, pixel_coord: Point, adj_hex_index: int, v_index: int):
        self.vertexIndex = v_index
        self.pixelCoordinates = pixel_coord
        self.edgeList: List[Point] = []
        self.adjacentHexList: List[int] = [adj_hex_index]
        self.edgeState: List[list] = []  # populated after edgeList is built

        self.state = {"Player": None, "Settlement": False, "City": False}
        self.port = False
        self.isColonised = False

        self.edgeLength = 80

    def isAdjacent(self, v1: "Vertex", v2: "Vertex") -> bool:
        dist = ((v1.pixelCoordinates.x - v2.pixelCoordinates.x) ** 2 + (v1.pixelCoordinates.y - v2.pixelCoordinates.y) ** 2) ** 0.5
        return round(dist) == self.edgeLength
