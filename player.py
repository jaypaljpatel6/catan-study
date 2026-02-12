"""Player rules and actions."""
from __future__ import annotations

import numpy as np


class player:
    """Human or AI player base class."""

    def __init__(self, playerName: str, playerColor: str) -> None:
        self.name = playerName
        self.color = playerColor
        self.victoryPoints = 0
        self.isAI = False

        self.settlementsLeft = 5
        self.roadsLeft = 15
        self.citiesLeft = 4

        # Generous defaults for testing (mirrors original behavior)
        self.resources = {
            "ORE": 5,
            "BRICK": 6,
            "WHEAT": 3,
            "WOOD": 6,
            "SHEEP": 3,
        }

        self.knightsPlayed = 0
        self.largestArmyFlag = False

        self.maxRoadLength = 0
        self.longestRoadFlag = False

        self.buildGraph = {"ROADS": [], "SETTLEMENTS": [], "CITIES": []}
        self.portList = []

        self.newDevCards = []
        self.devCards = {
            "KNIGHT": 0,
            "VP": 0,
            "MONOPOLY": 0,
            "ROADBUILDER": 0,
            "YEAROFPLENTY": 0,
        }
        self.devCardPlayedThisTurn = False

        self.visibleVictoryPoints = self.victoryPoints - self.devCards["VP"]

    # ---------- Building ----------
    def build_road(self, v1, v2, board) -> None:
        if self.resources["BRICK"] > 0 and self.resources["WOOD"] > 0:
            if self.roadsLeft > 0:
                self.buildGraph["ROADS"].append((v1, v2))
                self.roadsLeft -= 1

                self.resources["BRICK"] -= 1
                self.resources["WOOD"] -= 1

                board.updateBoardGraph_road(v1, v2, self)
                self.maxRoadLength = self.get_road_length(board)

                print(f"{self.name} built a road. MaxRoadLength: {self.maxRoadLength}")
            else:
                print("No roads available to build")
        else:
            print("Insufficient resources to build road: need 1 BRICK, 1 WOOD")

    def build_settlement(self, v_coord, board) -> None:
        if (
            self.resources["BRICK"] > 0
            and self.resources["WOOD"] > 0
            and self.resources["SHEEP"] > 0
            and self.resources["WHEAT"] > 0
        ):
            if self.settlementsLeft > 0:
                self.buildGraph["SETTLEMENTS"].append(v_coord)
                self.settlementsLeft -= 1

                self.resources["BRICK"] -= 1
                self.resources["WOOD"] -= 1
                self.resources["SHEEP"] -= 1
                self.resources["WHEAT"] -= 1

                self.victoryPoints += 1
                board.updateBoardGraph_settlement(v_coord, self)
                self._update_visible_points()

                print(f"{self.name} built a settlement")

                if board.boardGraph[v_coord].port and board.boardGraph[v_coord].port not in self.portList:
                    self.portList.append(board.boardGraph[v_coord].port)
                    print(f"{self.name} now has {board.boardGraph[v_coord].port} port access")
            else:
                print("No settlements available to build")
        else:
            print("Insufficient resources to build settlement: need BRICK, WOOD, WHEAT, SHEEP")

    def build_city(self, v_coord, board) -> None:
        if self.resources["WHEAT"] >= 2 and self.resources["ORE"] >= 3:
            if self.citiesLeft > 0:
                self.buildGraph["CITIES"].append(v_coord)
                self.settlementsLeft += 1
                self.citiesLeft -= 1

                self.resources["ORE"] -= 3
                self.resources["WHEAT"] -= 2
                self.victoryPoints += 1
                board.updateBoardGraph_city(v_coord, self)
                self._update_visible_points()

                print(f"{self.name} built a city")
            else:
                print("No cities available to build")
        else:
            print("Insufficient resources to build city: need 3 ORE, 2 WHEAT")

    # ---------- Robber ----------
    def move_robber(self, hex_index, board, player_robbed) -> None:
        board.updateBoardGraph_robber(hex_index)
        self.steal_resource(player_robbed)

    def steal_resource(self, player_2) -> None:
        if player_2 is None:
            print("No player on this hex to rob")
            return
        p2_resources = []
        for name, amount in player_2.resources.items():
            p2_resources += [name] * amount
        if not p2_resources:
            print(f"Player {player_2.name} has no resources to steal")
            return
        resource_stolen = np.random.permutation(p2_resources)[0]
        player_2.resources[resource_stolen] -= 1
        self.resources[resource_stolen] += 1
        print(f"Stole 1 {resource_stolen} from Player {player_2.name}")

    # ---------- Longest road ----------
    def get_road_length(self, board) -> int:
        if not self.buildGraph["ROADS"]:
            return 0

        adjacency = {}
        for a, b in self.buildGraph["ROADS"]:
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)

        def dfs(vertex, used_edges):
            owner = board.boardGraph[vertex].state["Player"]
            if owner not in (None, self):
                return 0
            best = 0
            for neighbor in adjacency.get(vertex, []):
                edge_key = frozenset((vertex, neighbor))
                if edge_key in used_edges:
                    continue
                used_edges.add(edge_key)
                length = 1 + dfs(neighbor, used_edges)
                used_edges.remove(edge_key)
                if length > best:
                    best = length
            return best

        return max(dfs(v, set()) for v in adjacency.keys())

    # ---------- Dev cards ----------
    def draw_devCard(self, board) -> None:
        if self.resources["WHEAT"] >= 1 and self.resources["ORE"] >= 1 and self.resources["SHEEP"] >= 1:
            available = []
            for card, count in board.devCardStack.items():
                available += [card] * count
            if not available:
                print("No dev cards left!")
                return
            card_drawn = np.random.permutation(available)[0]

            self.resources["ORE"] -= 1
            self.resources["WHEAT"] -= 1
            self.resources["SHEEP"] -= 1

            if card_drawn == "VP":
                self.victoryPoints += 1
                board.devCardStack[card_drawn] -= 1
                self.devCards[card_drawn] += 1
                self._update_visible_points()
            else:
                self.newDevCards.append(card_drawn)
                board.devCardStack[card_drawn] -= 1

            print(f"{self.name} drew a {card_drawn} from the dev card stack")
        else:
            print("Insufficient resources for dev card: need 1 ORE, 1 WHEAT, 1 SHEEP")

    def updateDevCards(self) -> None:
        for card in self.newDevCards:
            self.devCards[card] += 1
        self.newDevCards = []

    def play_devCard(self, game) -> None:
        if self.devCardPlayedThisTurn:
            print("Already played a dev card this turn")
            return

        available = [(name, cnt) for name, cnt in self.devCards.items() if name != "VP" and cnt > 0]
        if not available:
            print("No development cards available to play")
            return

        options = {i: card for i, (card, _) in enumerate(available)}
        print("Development Cards Available", options)

        choice = -1
        while choice not in options:
            try:
                choice = int(input("Enter dev card number to play:"))
            except ValueError:
                choice = -1

        card = options[choice]
        self.devCardPlayedThisTurn = True
        self.devCards[card] -= 1
        print(f"Playing dev card: {card}")

        if card == "KNIGHT":
            game.robber(self)
            self.knightsPlayed += 1

        if card == "ROADBUILDER":
            game.build(self, "ROAD")
            game.boardView.displayGameScreen()
            game.build(self, "ROAD")
            game.boardView.displayGameScreen()

        if card == "YEAROFPLENTY":
            resource_list = list(self.resources.keys())
            print("Resources available:", resource_list)
            r1, r2 = "", ""
            while r1 not in self.resources or r2 not in self.resources:
                r1 = input("Enter resource 1 name: ").upper()
                r2 = input("Enter resource 2 name: ").upper()
            self.resources[r1] += 1
            self.resources[r2] += 1

        if card == "MONOPOLY":
            resource_list = list(self.resources.keys())
            print("Resources to monopolize:", resource_list)
            r = ""
            while r not in self.resources:
                r = input("Enter resource name to monopolize: ").upper()
            for p in list(game.playerQueue.queue):
                if p is self:
                    continue
                stolen = p.resources[r]
                p.resources[r] = 0
                self.resources[r] += stolen

    # ---------- Trading ----------
    def trade_with_bank(self, r1: str, r2: str) -> None:
        r1_port = f"2:1 {r1}"
        if r1_port in self.portList and self.resources[r1] >= 2:
            self.resources[r1] -= 2
            self.resources[r2] += 1
            print(f"Traded 2 {r1} for 1 {r2} using {r1_port}")
            return
        if "3:1 PORT" in self.portList and self.resources[r1] >= 3:
            self.resources[r1] -= 3
            self.resources[r2] += 1
            print(f"Traded 3 {r1} for 1 {r2} using 3:1 port")
            return
        if self.resources[r1] >= 4:
            self.resources[r1] -= 4
            self.resources[r2] += 1
            print(f"Traded 4 {r1} for 1 {r2}")
            return
        print(f"Insufficient {r1} to trade with bank")

    def execute_trade_with_player(
        self, target: "player", r_give: str, amt_give: int, r_recv: str, amt_recv: int
    ) -> bool:
        """Execute a resource swap with another player. Returns True if trade was done."""
        if self.resources.get(r_give, 0) < amt_give or target.resources.get(r_recv, 0) < amt_recv:
            return False
        self.resources[r_give] -= amt_give
        self.resources[r_recv] += amt_recv
        target.resources[r_recv] -= amt_recv
        target.resources[r_give] += amt_give
        print(
            f"Player {self.name} traded {amt_give} {r_give} for {amt_recv} {r_recv} with player {target.name}"
        )
        return True

    def initiate_trade(self, game, trade_type: str) -> None:
        resource_list = ["BRICK", "WOOD", "WHEAT", "SHEEP", "ORE"]

        if trade_type == "BANK":
            print("\nBank Trading Menu - Resources:", resource_list)
            r_trade = ""
            while r_trade not in self.resources:
                r_trade = input("Enter resource to trade with bank: ").upper()
            r_recv = ""
            while r_recv not in self.resources or r_recv == r_trade:
                r_recv = input("Enter resource to receive from bank: ").upper()
            self.trade_with_bank(r_trade, r_recv)
            return

        if trade_type == "PLAYER":
            player_names = [p.name for p in list(game.playerQueue.queue)]
            print("\nInter-Player Trading Menu - Players:", player_names)
            print("Resources:", resource_list)

            target_name = ""
            while target_name not in player_names or target_name == self.name:
                target_name = input("Enter name of another player to trade with: ")

            target = None
            for p in list(game.playerQueue.queue):
                if p.name == target_name:
                    target = p

            r_trade = ""
            while r_trade not in self.resources:
                r_trade = input(f"Enter resource to trade with player {target_name}: ").upper()
                if r_trade in self.resources and self.resources[r_trade] == 0:
                    print("Players can only trade resources they already have")
                    r_trade = ""

            amt_trade = 0
            while amt_trade < 1 or amt_trade > self.resources[r_trade]:
                amt_trade = int(input(f"Enter quantity of {r_trade} to trade: "))

            r_recv = ""
            while r_recv not in self.resources or r_recv == r_trade:
                r_recv = input(f"Enter resource to receive from player {target_name}: ").upper()
                if r_recv in self.resources and target.resources[r_recv] == 0:
                    print(f"Player {target_name} doesn't have any {r_recv} to trade")
                    r_recv = ""

            amt_recv = 0
            while amt_recv < 1 or amt_recv > target.resources[r_recv]:
                amt_recv = int(input(f"Enter quantity of {r_recv} to receive: "))

            self.resources[r_recv] += amt_recv
            self.resources[r_trade] -= amt_trade

            target.resources[r_recv] -= amt_recv
            target.resources[r_trade] += amt_trade

            print(
                f"Player {self.name} traded {amt_trade} {r_trade} for {amt_recv} {r_recv} with player {target_name}"
            )
            return

        print("Illegal trade_type flag")

    # ---------- Discarding ----------
    def discardResources(self) -> None:
        max_cards = 7
        total = sum(self.resources.values())
        if total <= max_cards:
            print(f"\nPlayer {self.name} has {total} cards and does not need to discard")
            return

        discard_count = total // 2
        print(
            f"\nPlayer {self.name} has {total} cards and must discard {discard_count} cards..."
        )

        for i in range(discard_count):
            print(f"Player {self.name} current resources:", self.resources)
            choice = ""
            while choice not in self.resources or self.resources[choice] == 0:
                choice = input("Enter resource to discard: ").upper()
            self.resources[choice] -= 1
            remaining = discard_count - i - 1
            print(f"Player {self.name} discarded a {choice}, {remaining} more to discard")

    def _update_visible_points(self) -> None:
        self.visibleVictoryPoints = self.victoryPoints - self.devCards["VP"]
