"""Heuristic AI player behaviors."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from player import player


class heuristicAIPlayer(player):
    """Simple heuristic AI for Catan."""

    def updateAI(self) -> None:
        self.isAI = True
        self.setupResources = []
        # Resources tuned for two settlements + two roads
        self.resources = {"ORE": 0, "BRICK": 4, "WHEAT": 2, "WOOD": 4, "SHEEP": 2}
        print(f"Added new AI Player: {self.name}")

    def initial_setup(self, board) -> None:
        possible = board.get_setup_settlements(self)
        if not possible:
            return

        dice_expectation = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1, None: 0}
        scores = []

        for v in possible.keys():
            value = 0
            resources_here = []
            for adj_hex in board.boardGraph[v].adjacentHexList:
                res_type = board.hexTileDict[adj_hex].resource.type
                if res_type not in resources_here:
                    resources_here.append(res_type)
                num_val = board.hexTileDict[adj_hex].resource.num
                value += dice_expectation[num_val]

            value += len(resources_here) * 2
            for res in resources_here:
                if res != "DESERT" and res not in self.setupResources:
                    value += 2.5
            scores.append(value)

        best_idx = scores.index(max(scores))
        chosen_vertex = list(possible.keys())[best_idx]

        for adj_hex in board.boardGraph[chosen_vertex].adjacentHexList:
            res_type = board.hexTileDict[adj_hex].resource.type
            if res_type != "DESERT" and res_type not in self.setupResources:
                self.setupResources.append(res_type)

        self.build_settlement(chosen_vertex, board)

        possible_roads = board.get_setup_roads(self)
        if possible_roads:
            random_edge = np.random.randint(0, len(possible_roads))
            edge = list(possible_roads.keys())[random_edge]
            self.build_road(edge[0], edge[1], board)

    def move(self, board) -> None:
        print(f"AI Player {self.name} playing...")
        self.trade()

        possible_settlements = board.get_potential_settlements(self)
        if possible_settlements and all(self.resources[r] > 0 for r in ["BRICK", "WOOD", "SHEEP", "WHEAT"]):
            pick = np.random.randint(0, len(possible_settlements))
            self.build_settlement(list(possible_settlements.keys())[pick], board)

        possible_cities = board.get_potential_cities(self)
        if possible_cities and self.resources["WHEAT"] >= 2 and self.resources["ORE"] >= 3:
            pick = np.random.randint(0, len(possible_cities))
            self.build_city(list(possible_cities.keys())[pick], board)

        for _ in range(2):
            if self.resources["BRICK"] > 0 and self.resources["WOOD"] > 0:
                possible_roads = board.get_potential_roads(self)
                if not possible_roads:
                    break
                pick = np.random.randint(0, len(possible_roads))
                edge = list(possible_roads.keys())[pick]
                self.build_road(edge[0], edge[1], board)

        if np.random.randint(0, 3) == 0:
            self.draw_devCard(board)

    def trade(self) -> None:
        for r1, amount in self.resources.items():
            if amount >= 6:
                for r2, amt2 in self.resources.items():
                    if amt2 < 1:
                        self.trade_with_bank(r1, r2)
                        break

    def propose_interplayer_trade(self, game) -> Optional[Tuple["player", str, int, str, int]]:
        """Consider proposing a trade to another AI. Returns (target, r_give, amt_give, r_recv, amt_recv) or None."""
        others: List[player] = [p for p in list(game.playerQueue.queue) if p is not self]
        if not others:
            return None
        # Look for a resource we have surplus of (3+) and one we need (0 or 1)
        for r_give, amt_self in self.resources.items():
            if amt_self < 3:
                continue
            for r_recv in self.resources:
                if r_recv == r_give or self.resources[r_recv] >= 2:
                    continue
                # Propose give 2 get 1 (or 1:1 if we have only 3)
                amt_give = 2 if amt_self >= 4 else 1
                amt_recv = 1
                for target in others:
                    if target.resources.get(r_recv, 0) >= amt_recv and target.resources.get(r_give, 0) <= 2:
                        return (target, r_give, amt_give, r_recv, amt_recv)
        return None

    def would_accept_trade(
        self, proposer: "player", r_give: str, amt_give: int, r_recv: str, amt_recv: int
    ) -> bool:
        """Decide whether to accept a trade proposed by another player. Self is the responder."""
        if self.resources.get(r_recv, 0) < amt_recv:
            return False
        # Accept if we have surplus of what they want and need what they offer
        have_recv = self.resources.get(r_recv, 0)
        need_give = self.resources.get(r_give, 0) <= 1
        surplus_recv = have_recv >= 3
        if surplus_recv and need_give:
            return True
        # Also accept 1:1 if we're not hurting (we have 2+ of r_recv and could use r_give)
        if amt_give == 1 and amt_recv == 1 and have_recv >= 2 and need_give:
            return True
        return False

    def choose_player_to_rob(self, board):
        robber_hexes = board.get_robber_spots()
        best_hex = None
        best_score = -10**9
        best_player = None

        for hex_idx in robber_hexes.keys():
            players_here = board.get_players_to_rob(hex_idx)
            if not players_here:
                continue

            score = 0
            candidate_player = None
            candidate_vp = -1

            for p in players_here.keys():
                if p is self:
                    score -= self.visibleVictoryPoints
                else:
                    score += p.visibleVictoryPoints
                    if p.visibleVictoryPoints >= candidate_vp and sum(p.resources.values()) > 0:
                        candidate_vp = p.visibleVictoryPoints
                        candidate_player = p

            if candidate_player is not None and score >= best_score:
                best_score = score
                best_hex = hex_idx
                best_player = candidate_player

        return best_hex, best_player

    def heuristic_move_robber(self, board) -> None:
        hex_idx, player_robbed = self.choose_player_to_rob(board)
        if hex_idx is None:
            return
        self.move_robber(hex_idx, board, player_robbed)

    def resources_needed_for_settlement(self):
        needed = {}
        for r in ["BRICK", "WOOD", "SHEEP", "WHEAT"]:
            if self.resources[r] == 0:
                needed[r] = 1
        return needed

    def resources_needed_for_city(self):
        needed = {}
        if self.resources["ORE"] < 3:
            needed["ORE"] = 3 - self.resources["ORE"]
        if self.resources["WHEAT"] < 2:
            needed["WHEAT"] = 2 - self.resources["WHEAT"]
        return needed

    def heuristic_discard(self):
        return
