"""Board logic and graph construction for Catan."""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

from hexTile import hexTile, Vertex, Resource
from hexLib import Layout, layout_flat, Point, Axial_Point, polygon_corners, axial_neighbors


class catanBoard:
    """Catan board with hex tiles, vertex graph, and ports."""

    def __init__(self) -> None:
        self.hexTileDict: Dict[int, hexTile] = {}
        self.vertex_index_to_pixel_dict: Dict[int, Point] = {}
        self.boardGraph: Dict[Point, Vertex] = {}

        self.edgeLength = 80
        self.size = self.width, self.height = 1200, 850
        self.flat = Layout(layout_flat, Point(self.edgeLength, self.edgeLength), Point(self.width / 2, self.height / 2))

        print("Initializing Catan Game Board...")

        self._hex_index_to_axial = self._build_axial_map()
        self._axial_to_hex_index = {v: k for k, v in self._hex_index_to_axial.items()}

        resources = self._generate_resources()
        shuffled = resources[:]
        random.shuffle(shuffled)
        tries = 0
        while not self._valid_six_eight_layout(shuffled):
            random.shuffle(shuffled)
            tries += 1
        print(f"Re-initialized random board {tries} times")

        for idx in range(len(self._hex_index_to_axial)):
            axial = self._hex_index_to_axial[idx]
            tile = hexTile(idx, shuffled[idx], axial)
            if tile.resource.type == "DESERT":
                tile.robber = True
            self.hexTileDict[idx] = tile

        self.vertexIndexCount = 0
        self._generate_vertex_graph()
        self._assign_ports()

        self.devCardStack = {
            "KNIGHT": 15,
            "VP": 5,
            "MONOPOLY": 2,
            "ROADBUILDER": 2,
            "YEAROFPLENTY": 2,
        }

    def _build_axial_map(self) -> Dict[int, Axial_Point]:
        # Ordered axial coordinates (radius 2) matching the classic Catan layout
        coords = [
            (0, 0), (0, -1), (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0),
            (0, -2), (1, -2), (2, -2), (2, -1), (2, 0), (1, 1), (0, 2),
            (-1, 2), (-2, 2), (-2, 1), (-2, 0), (-1, -1),
        ]
        return {i: Axial_Point(q, r) for i, (q, r) in enumerate(coords)}

    def _generate_resources(self) -> List[Resource]:
        resource_counts = {
            "DESERT": 1,
            "ORE": 3,
            "BRICK": 3,
            "WHEAT": 4,
            "WOOD": 4,
            "SHEEP": 4,
        }
        number_tokens = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
        random.shuffle(number_tokens)

        resources: List[Resource] = []
        for res, count in resource_counts.items():
            if res == "DESERT":
                resources.append(Resource(res, None))
                continue
            for _ in range(count):
                resources.append(Resource(res, number_tokens.pop()))
        return resources

    def _valid_six_eight_layout(self, resources: List[Resource]) -> bool:
        for idx, res in enumerate(resources):
            if res.num not in (6, 8):
                continue
            axial = self._hex_index_to_axial[idx]
            for nbr in axial_neighbors(axial):
                n_idx = self._axial_to_hex_index.get(nbr)
                if n_idx is None:
                    continue
                if resources[n_idx].num in (6, 8):
                    return False
        return True

    def _generate_vertex_graph(self) -> None:
        for tile in self.hexTileDict.values():
            corners = polygon_corners(self.flat, tile.hex)
            for corner in corners:
                if corner in self.boardGraph:
                    self.boardGraph[corner].adjacentHexList.append(tile.index)
                else:
                    v = Vertex(corner, tile.index, self.vertexIndexCount)
                    self.vertex_index_to_pixel_dict[self.vertexIndexCount] = corner
                    self.boardGraph[corner] = v
                    self.vertexIndexCount += 1

        # Build edges
        for v1 in self.boardGraph.keys():
            for v2 in self.boardGraph.keys():
                if v1 == v2:
                    continue
                if self._vertex_distance(v1, v2) == self.edgeLength:
                    self.boardGraph[v1].edgeList.append(v2)

        # Initialize edge state to match edgeList length
        for v in self.boardGraph.values():
            v.edgeState = [[None, False] for _ in v.edgeList]

    @staticmethod
    def _vertex_distance(v1: Point, v2: Point) -> int:
        dist = ((v1.x - v2.x) ** 2 + (v1.y - v2.y) ** 2) ** 0.5
        return round(dist)

    def printGraph(self) -> None:
        print(len(self.boardGraph))
        for node, vertex in self.boardGraph.items():
            print(
                f"Pixel:{node}, Index:{vertex.vertexIndex}, NeighborVertexCount:{len(vertex.edgeList)}, AdjacentHexes:{vertex.adjacentHexList}"
            )

    def _assign_ports(self) -> None:
        # Vertex index pairs along the outer edge of the board
        port_pairs = [
            [43, 44], [33, 34], [45, 49], [27, 53], [24, 29],
            [30, 31], [36, 39], [41, 42], [51, 52],
        ]
        random_indices = list(range(len(port_pairs)))
        random.shuffle(random_indices)

        port_counts = {
            "2:1 BRICK": 1,
            "2:1 SHEEP": 1,
            "2:1 WOOD": 1,
            "2:1 WHEAT": 1,
            "2:1 ORE": 1,
            "3:1 PORT": 4,
        }

        idx_cursor = 0
        for port_type, count in port_counts.items():
            chosen_vertices: List[int] = []
            for _ in range(count):
                chosen_vertices += port_pairs[random_indices[idx_cursor]]
                idx_cursor += 1
            for v_idx in chosen_vertices:
                vertex_pixel = self.vertex_index_to_pixel_dict.get(v_idx)
                if vertex_pixel is None:
                    continue
                self.boardGraph[vertex_pixel].port = port_type

    # ---------- Build/placement helpers ----------
    def get_potential_roads(self, player) -> Dict[Tuple[Point, Point], bool]:
        colonisable: Dict[Tuple[Point, Point], bool] = {}
        for edge in player.buildGraph["ROADS"]:
            for vertex in edge:
                vertex_info = self.boardGraph[vertex]
                if vertex_info.state["Player"] not in (None, player):
                    continue
                for idx, neighbor in enumerate(vertex_info.edgeList):
                    if vertex_info.edgeState[idx][1] is False:
                        if (vertex, neighbor) not in colonisable and (neighbor, vertex) not in colonisable:
                            colonisable[(vertex, neighbor)] = True
        return colonisable

    def get_potential_settlements(self, player) -> Dict[Point, bool]:
        colonisable: Dict[Point, bool] = {}
        for edge in player.buildGraph["ROADS"]:
            for vertex in edge:
                if vertex in colonisable:
                    continue
                vertex_info = self.boardGraph[vertex]
                if vertex_info.isColonised:
                    continue
                if any(self.boardGraph[n].isColonised for n in vertex_info.edgeList):
                    continue
                colonisable[vertex] = True
        return colonisable

    def get_potential_cities(self, player) -> Dict[Point, bool]:
        return {v: True for v in player.buildGraph["SETTLEMENTS"]}

    def get_setup_settlements(self, player) -> Dict[Point, bool]:
        colonisable: Dict[Point, bool] = {}
        for v_coord, vertex in self.boardGraph.items():
            if vertex.isColonised:
                continue
            if any(self.boardGraph[n].isColonised for n in vertex.edgeList):
                continue
            colonisable[v_coord] = True
        return colonisable

    def get_setup_roads(self, player) -> Dict[Tuple[Point, Point], bool]:
        colonisable: Dict[Tuple[Point, Point], bool] = {}
        latest_settlement = player.buildGraph["SETTLEMENTS"][-1]
        for neighbor in self.boardGraph[latest_settlement].edgeList:
            colonisable[(latest_settlement, neighbor)] = True
        return colonisable

    # ---------- Graph updates ----------
    def updateBoardGraph_road(self, v1: Point, v2: Point, player) -> None:
        for idx, neighbor in enumerate(self.boardGraph[v1].edgeList):
            if neighbor == v2:
                self.boardGraph[v1].edgeState[idx][0] = player
                self.boardGraph[v1].edgeState[idx][1] = True
        for idx, neighbor in enumerate(self.boardGraph[v2].edgeList):
            if neighbor == v1:
                self.boardGraph[v2].edgeState[idx][0] = player
                self.boardGraph[v2].edgeState[idx][1] = True

    def updateBoardGraph_settlement(self, v: Point, player) -> None:
        vertex = self.boardGraph[v]
        vertex.state["Player"] = player
        vertex.state["Settlement"] = True
        vertex.isColonised = True

    def updateBoardGraph_city(self, v: Point, player) -> None:
        vertex = self.boardGraph[v]
        vertex.state["Player"] = player
        vertex.state["Settlement"] = False
        vertex.state["City"] = True
        if v in player.buildGraph["SETTLEMENTS"]:
            player.buildGraph["SETTLEMENTS"].remove(v)

    def updateBoardGraph_robber(self, hex_index: int) -> None:
        for tile in self.hexTileDict.values():
            tile.robber = False
        self.hexTileDict[hex_index].robber = True

    # ---------- Robber helpers ----------
    def get_robber_spots(self) -> Dict[int, hexTile]:
        return {idx: tile for idx, tile in self.hexTileDict.items() if not tile.robber}

    def get_players_to_rob(self, hex_index: int) -> Dict[object, Point]:
        hex_tile = self.hexTileDict[hex_index]
        vertex_coords = polygon_corners(self.flat, hex_tile.hex)
        players: Dict[object, Point] = {}
        for v in vertex_coords:
            player = self.boardGraph[v].state["Player"]
            if player is not None and player not in players:
                players[player] = v
        return players

    # ---------- Dice helper ----------
    def getHexResourceRolled(self, dice_roll: int) -> List[int]:
        return [tile.index for tile in self.hexTileDict.values() if tile.resource.num == dice_roll]
