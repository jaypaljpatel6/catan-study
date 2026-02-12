"""Pygame rendering for the Catan board and actions."""
from __future__ import annotations

import sys
import pygame

from hexLib import hex_to_pixel, polygon_corners


pygame.init()


class catanGameView:
    def __init__(
        self,
        catanBoardObject,
        catanGameObject,
        show_legend: bool = False,
        show_buttons: bool = True,
    ) -> None:
        self.board = catanBoardObject
        self.game = catanGameObject
        self.show_legend = show_legend
        self.show_buttons = show_buttons

        self.screen = pygame.display.set_mode(self.board.size)
        pygame.display.set_caption("Settlers of Catan")

        self.font_resource = pygame.font.SysFont("cambria", 15)
        self.font_ports = pygame.font.SysFont("cambria", 10)
        self.font_button = pygame.font.SysFont("cambria", 12)
        self.font_dice = pygame.font.SysFont("cambria", 25)
        self.font_robber = pygame.font.SysFont("arialblack", 50)
        self.font_legend = pygame.font.SysFont("cambria", 14)

    def displayInitialBoard(self) -> None:
        color_map = {
            "BRICK": (255, 51, 51),
            "ORE": (128, 128, 128),
            "WHEAT": (255, 255, 51),
            "WOOD": (0, 153, 0),
            "SHEEP": (51, 255, 51),
            "DESERT": (255, 255, 204),
        }
        pygame.draw.rect(self.screen, pygame.Color("royalblue2"), (0, 0, self.board.width, self.board.height))

        for tile in self.board.hexTileDict.values():
            corners = polygon_corners(self.board.flat, tile.hex)
            rgb = color_map[tile.resource.type]
            points = [(p.x, p.y) for p in corners]
            pygame.draw.polygon(self.screen, pygame.Color(*rgb), points, self.board.width == 0)

            tile.pixelCenter = hex_to_pixel(self.board.flat, tile.hex)
            if tile.resource.type != "DESERT":
                text = self.font_resource.render(f"{tile.resource.type} ({tile.resource.num})", False, (0, 0, 0))
                self.screen.blit(text, (tile.pixelCenter.x - 25, tile.pixelCenter.y))

        cx, cy = self.board.width / 2, self.board.height / 2
        port_offset = 38
        margin = 8
        for v_coord, v_info in self.board.boardGraph.items():
            if v_info.port:
                text = self.font_ports.render(v_info.port, False, (0, 0, 0))
                tw, th = text.get_size()
                dx = v_coord.x - cx
                dy = v_coord.y - cy
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > 1:
                    nx, ny = dx / dist, dy / dist
                    label_x = v_coord.x + nx * port_offset
                    label_y = v_coord.y + ny * port_offset
                else:
                    label_x, label_y = v_coord.x, v_coord.y
                label_x = max(margin, min(self.board.width - tw - margin, label_x - tw / 2))
                label_y = max(margin, min(self.board.height - th - margin, label_y - th / 2))
                self.screen.blit(text, (label_x, label_y))

        pygame.display.update()

    def draw_road(self, edge, color):
        a, b = edge[0], edge[1]
        pygame.draw.line(self.screen, pygame.Color(color), (a.x, a.y), (b.x, b.y), 10)

    def draw_possible_road(self, edge, color):
        a, b = edge[0], edge[1]
        rect = pygame.draw.line(self.screen, pygame.Color(color), (a.x, a.y), (b.x, b.y), 5)
        return rect

    def draw_settlement(self, vertex, color):
        rect = pygame.Rect(vertex.x - 10, vertex.y - 10, 25, 25)
        pygame.draw.rect(self.screen, pygame.Color(color), rect)

    def draw_possible_settlement(self, vertex, color):
        rect = pygame.draw.circle(self.screen, pygame.Color(color), (int(vertex.x), int(vertex.y)), 20, 3)
        return rect

    def draw_city(self, vertex, color):
        pygame.draw.circle(self.screen, pygame.Color(color), (int(vertex.x), int(vertex.y)), 24)

    def draw_possible_city(self, vertex, color):
        rect = pygame.draw.circle(self.screen, pygame.Color(color), (int(vertex.x), int(vertex.y)), 25, 5)
        return rect

    def draw_possible_robber(self, vertex):
        rect = pygame.draw.circle(self.screen, pygame.Color("black"), (int(vertex.x), int(vertex.y)), 50, 5)
        return rect

    def draw_possible_players_to_rob(self, vertex):
        rect = pygame.draw.circle(self.screen, pygame.Color("black"), (int(vertex.x), int(vertex.y)), 35, 5)
        return rect

    def displayGameButtons(self) -> None:
        dice_text = self.font_button.render("ROLL DICE", False, (0, 0, 0))
        road_text = self.font_button.render("ROAD", False, (0, 0, 0))
        settle_text = self.font_button.render("SETTLE", False, (0, 0, 0))
        city_text = self.font_button.render("CITY", False, (0, 0, 0))
        end_text = self.font_button.render("END TURN", False, (0, 0, 0))
        dev_text = self.font_button.render("DEV CARD", False, (0, 0, 0))
        play_dev_text = self.font_button.render("PLAY DEV CARD", False, (0, 0, 0))
        trade_bank_text = self.font_button.render("TRADE W/ BANK", False, (0, 0, 0))
        trade_players_text = self.font_button.render("TRADE W/ PLAYER", False, (0, 0, 0))

        self.rollDice_button = pygame.Rect(20, 10, 80, 40)
        self.buildRoad_button = pygame.Rect(20, 70, 80, 40)
        self.buildSettlement_button = pygame.Rect(20, 120, 80, 40)
        self.buildCity_button = pygame.Rect(20, 170, 80, 40)

        self.devCard_button = pygame.Rect(20, 300, 100, 40)
        self.playDevCard_button = pygame.Rect(20, 350, 100, 40)

        self.tradeBank_button = pygame.Rect(20, 470, 120, 40)
        self.tradePlayers_button = pygame.Rect(20, 520, 120, 40)

        self.endTurn_button = pygame.Rect(20, 700, 80, 40)

        pygame.draw.rect(self.screen, pygame.Color("darkgreen"), self.rollDice_button)
        pygame.draw.rect(self.screen, pygame.Color("gray33"), self.buildRoad_button)
        pygame.draw.rect(self.screen, pygame.Color("gray33"), self.buildSettlement_button)
        pygame.draw.rect(self.screen, pygame.Color("gray33"), self.buildCity_button)
        pygame.draw.rect(self.screen, pygame.Color("gold"), self.devCard_button)
        pygame.draw.rect(self.screen, pygame.Color("gold"), self.playDevCard_button)
        pygame.draw.rect(self.screen, pygame.Color("magenta"), self.tradeBank_button)
        pygame.draw.rect(self.screen, pygame.Color("magenta"), self.tradePlayers_button)
        pygame.draw.rect(self.screen, pygame.Color("burlywood"), self.endTurn_button)

        self.screen.blit(dice_text, (30, 20))
        self.screen.blit(road_text, (30, 80))
        self.screen.blit(settle_text, (30, 130))
        self.screen.blit(city_text, (30, 180))
        self.screen.blit(dev_text, (30, 310))
        self.screen.blit(play_dev_text, (30, 360))
        self.screen.blit(trade_bank_text, (30, 480))
        self.screen.blit(trade_players_text, (30, 530))
        self.screen.blit(end_text, (30, 710))

    def displayRobber(self) -> None:
        robber_text = self.font_robber.render("R", False, (0, 0, 0))
        robber_coords = None
        for tile in self.board.hexTileDict.values():
            if tile.robber:
                robber_coords = tile.pixelCenter
                break
        if robber_coords is not None:
            self.screen.blit(robber_text, (int(robber_coords.x) - 20, int(robber_coords.y) - 35))

    def displayLegend(self) -> None:
        """Draw player color legend and settlement/city/road key on the right side (AI game)."""
        legend_x = 1010
        legend_y = 20
        line_h = 20
        num_players = len(list(self.game.playerQueue.queue))
        # Dynamic height: title + players section + pieces section + padding
        box_width = 195
        content_height = (
            5 + line_h + 5           # LEGEND title + gap
            + line_h                 # "Players" label
            + num_players * line_h   # player rows
            + 5 + line_h             # gap + "Pieces" label
            + 3 * line_h             # Settlement, City, Road
            + 5                      # bottom padding
        )
        box_height = min(content_height, self.board.height - legend_y - 10)
        pygame.draw.rect(
            self.screen,
            pygame.Color("white"),
            (legend_x - 5, legend_y - 5, box_width, box_height),
            0,
        )
        pygame.draw.rect(
            self.screen,
            pygame.Color("black"),
            (legend_x - 5, legend_y - 5, box_width, box_height),
            2,
        )
        y = legend_y
        title = self.font_legend.render("LEGEND", False, (0, 0, 0))
        self.screen.blit(title, (legend_x, y))
        y += line_h + 5
        sub = self.font_legend.render("Players", False, (0, 0, 0))
        self.screen.blit(sub, (legend_x, y))
        y += line_h
        for p in list(self.game.playerQueue.queue):
            pygame.draw.rect(
                self.screen, pygame.Color(p.color), (legend_x, y, 14, 14), 0
            )
            pygame.draw.rect(
                self.screen, pygame.Color("black"), (legend_x, y, 14, 14), 1
            )
            name_text = self.font_legend.render(p.name[:12], False, (0, 0, 0))
            self.screen.blit(name_text, (legend_x + 18, y - 2))
            y += line_h
        y += 5
        sub2 = self.font_legend.render("Pieces", False, (0, 0, 0))
        self.screen.blit(sub2, (legend_x, y))
        y += line_h
        pygame.draw.rect(self.screen, pygame.Color("gray50"), (legend_x, y, 12, 12), 0)
        pygame.draw.rect(self.screen, pygame.Color("black"), (legend_x, y, 12, 12), 1)
        self.screen.blit(
            self.font_legend.render("= Settlement", False, (0, 0, 0)),
            (legend_x + 16, y - 2),
        )
        y += line_h
        pygame.draw.circle(self.screen, pygame.Color("gray50"), (legend_x + 6, y + 6), 6, 0)
        pygame.draw.circle(self.screen, pygame.Color("black"), (legend_x + 6, y + 6), 6, 1)
        self.screen.blit(
            self.font_legend.render("= City", False, (0, 0, 0)),
            (legend_x + 16, y - 2),
        )
        y += line_h
        pygame.draw.line(
            self.screen,
            pygame.Color("gray50"),
            (legend_x, y + 6),
            (legend_x + 20, y + 6),
            5,
        )
        self.screen.blit(
            self.font_legend.render("= Road", False, (0, 0, 0)),
            (legend_x + 24, y - 2),
        )

    def displayGameScreen(self) -> None:
        self.displayInitialBoard()
        if self.show_buttons:
            self.displayGameButtons()
        self.displayRobber()

        for player_i in list(self.game.playerQueue.queue):
            for road in player_i.buildGraph["ROADS"]:
                self.draw_road(road, player_i.color)
            for settlement in player_i.buildGraph["SETTLEMENTS"]:
                self.draw_settlement(settlement, player_i.color)
            for city in player_i.buildGraph["CITIES"]:
                self.draw_city(city, player_i.color)

        if self.show_legend:
            self.displayLegend()

        pygame.display.update()

    def displayDiceRoll(self, dice_num: int) -> None:
        pygame.draw.rect(self.screen, pygame.Color("royalblue2"), (100, 20, 50, 50))
        text = self.font_dice.render(str(dice_num), False, (0, 0, 0))
        self.screen.blit(text, (110, 20))

    def buildRoad_display(self, currentPlayer, roadsPossibleDict):
        for edge in roadsPossibleDict.keys():
            if roadsPossibleDict[edge]:
                roadsPossibleDict[edge] = self.draw_possible_road(edge, currentPlayer.color)

        pygame.display.update()

        mouse_clicked = False
        while not mouse_clicked:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    sys.exit(0)
                if e.type == pygame.MOUSEBUTTONDOWN:
                    for edge, rect in roadsPossibleDict.items():
                        if rect.collidepoint(e.pos):
                            return edge
                    if not self.game.gameSetup:
                        mouse_clicked = True
                        return None

    def buildSettlement_display(self, currentPlayer, verticesPossibleDict):
        for v in verticesPossibleDict.keys():
            if verticesPossibleDict[v]:
                verticesPossibleDict[v] = self.draw_possible_settlement(v, currentPlayer.color)

        pygame.display.update()

        mouse_clicked = False
        while not mouse_clicked:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    sys.exit(0)
                if e.type == pygame.MOUSEBUTTONDOWN:
                    for vertex, rect in verticesPossibleDict.items():
                        if rect.collidepoint(e.pos):
                            return vertex
                    if not self.game.gameSetup:
                        mouse_clicked = True
                        return None

    def buildCity_display(self, currentPlayer, verticesPossibleDict):
        for v in verticesPossibleDict.keys():
            if verticesPossibleDict[v]:
                verticesPossibleDict[v] = self.draw_possible_city(v, currentPlayer.color)

        pygame.display.update()

        mouse_clicked = False
        while not mouse_clicked:
            for e in pygame.event.get():
                if e.type == pygame.MOUSEBUTTONDOWN:
                    for vertex, rect in verticesPossibleDict.items():
                        if rect.collidepoint(e.pos):
                            return vertex
                    mouse_clicked = True
                    return None

    def moveRobber_display(self, currentPlayer, possibleRobberDict):
        for hex_idx in possibleRobberDict.keys():
            possibleRobberDict[hex_idx] = self.draw_possible_robber(possibleRobberDict[hex_idx].pixelCenter)

        pygame.display.update()

        mouse_clicked = False
        while not mouse_clicked:
            for e in pygame.event.get():
                if e.type == pygame.MOUSEBUTTONDOWN:
                    for hex_idx, rect in possibleRobberDict.items():
                        if rect.collidepoint(e.pos):
                            possiblePlayerDict = self.board.get_players_to_rob(hex_idx)
                            player_to_rob = self.choosePlayerToRob_display(possiblePlayerDict)
                            mouse_clicked = True
                            return hex_idx, player_to_rob

    def choosePlayerToRob_display(self, possiblePlayerDict):
        for player, vertex in possiblePlayerDict.items():
            possiblePlayerDict[player] = self.draw_possible_players_to_rob(vertex)

        pygame.display.update()

        if not possiblePlayerDict:
            return None

        mouse_clicked = False
        while not mouse_clicked:
            for e in pygame.event.get():
                if e.type == pygame.MOUSEBUTTONDOWN:
                    for player, rect in possiblePlayerDict.items():
                        if rect.collidepoint(e.pos):
                            return player
