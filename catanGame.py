"""Interactive Catan game with human players and one AI."""
from __future__ import annotations

import queue
import sys
import numpy as np
import pygame

from board import catanBoard
from gameView import catanGameView
from player import player
from heuristicAIPlayer import heuristicAIPlayer


class catanGame:
    def __init__(self) -> None:
        print("Initializing Settlers of Catan Board...")
        self.board = catanBoard()

        self.gameOver = False
        self.maxPoints = 8
        self.numPlayers = 0

        while self.numPlayers not in [3, 4]:
            try:
                self.numPlayers = int(input("Enter Number of Players (3 or 4):"))
            except ValueError:
                print("Please input a valid number")

        print(f"Initializing game with {self.numPlayers} players...")
        print("Note that Player 1 goes first, Player 2 second and so forth.")

        self.playerQueue = queue.Queue(self.numPlayers)
        self.gameSetup = True

        self.boardView = catanGameView(self.board, self)

        self.build_initial_settlements()
        self.boardView.displayGameScreen()

    def build_initial_settlements(self) -> None:
        playerColors = ["black", "darkslateblue", "magenta4", "orange1"]
        for i in range(self.numPlayers - 1):
            name = input(f"Enter Player {i + 1} name: ")
            self.playerQueue.put(player(name, playerColors[i]))

        ai_player = heuristicAIPlayer("Random-Greedy-AI", playerColors[self.numPlayers - 1])
        ai_player.updateAI()
        self.playerQueue.put(ai_player)

        playerList = list(self.playerQueue.queue)

        self.boardView.displayGameScreen()
        print("Displaying Initial GAMESCREEN!")

        for p in playerList:
            if p.isAI:
                p.initial_setup(self.board)
            else:
                self.build(p, "SETTLE")
                self.boardView.displayGameScreen()
                self.build(p, "ROAD")
                self.boardView.displayGameScreen()

        playerList.reverse()
        for p in playerList:
            if p.isAI:
                p.initial_setup(self.board)
                self.boardView.displayGameScreen()
            else:
                self.build(p, "SETTLE")
                self.boardView.displayGameScreen()
                self.build(p, "ROAD")
                self.boardView.displayGameScreen()

            for adj_hex in self.board.boardGraph[p.buildGraph["SETTLEMENTS"][-1]].adjacentHexList:
                res = self.board.hexTileDict[adj_hex].resource.type
                if res != "DESERT":
                    p.resources[res] += 1
                    print(f"{p.name} collects 1 {res} from Settlement")

        self.gameSetup = False

    def build(self, player_obj, build_flag: str) -> None:
        if build_flag == "ROAD":
            if self.gameSetup:
                potential = self.board.get_setup_roads(player_obj)
            else:
                potential = self.board.get_potential_roads(player_obj)

            choice = self.boardView.buildRoad_display(player_obj, potential)
            if choice is not None:
                player_obj.build_road(choice[0], choice[1], self.board)

        if build_flag == "SETTLE":
            if self.gameSetup:
                potential = self.board.get_setup_settlements(player_obj)
            else:
                potential = self.board.get_potential_settlements(player_obj)

            choice = self.boardView.buildSettlement_display(player_obj, potential)
            if choice is not None:
                player_obj.build_settlement(choice, self.board)

        if build_flag == "CITY":
            potential = self.board.get_potential_cities(player_obj)
            choice = self.boardView.buildSettlement_display(player_obj, potential)
            if choice is not None:
                player_obj.build_city(choice, self.board)

    def robber(self, player_obj) -> None:
        potential = self.board.get_robber_spots()
        print("Move Robber!")
        hex_idx, player_robbed = self.boardView.moveRobber_display(player_obj, potential)
        player_obj.move_robber(hex_idx, self.board, player_robbed)

    def rollDice(self) -> int:
        d1 = np.random.randint(1, 7)
        d2 = np.random.randint(1, 7)
        total = d1 + d2
        print("Dice Roll =", total, "{", d1, d2, "}")
        self.boardView.displayDiceRoll(total)
        return total

    def update_playerResources(self, dice_roll: int, currentPlayer) -> None:
        if dice_roll != 7:
            hexes = self.board.getHexResourceRolled(dice_roll)
            for p in list(self.playerQueue.queue):
                for settle in p.buildGraph["SETTLEMENTS"]:
                    for adj_hex in self.board.boardGraph[settle].adjacentHexList:
                        if adj_hex in hexes and not self.board.hexTileDict[adj_hex].robber:
                            res = self.board.hexTileDict[adj_hex].resource.type
                            p.resources[res] += 1
                            print(f"{p.name} collects 1 {res} from Settlement")

                for city in p.buildGraph["CITIES"]:
                    for adj_hex in self.board.boardGraph[city].adjacentHexList:
                        if adj_hex in hexes and not self.board.hexTileDict[adj_hex].robber:
                            res = self.board.hexTileDict[adj_hex].resource.type
                            p.resources[res] += 2
                            print(f"{p.name} collects 2 {res} from City")

                print(f"Player:{p.name}, Resources:{p.resources}, Points:{p.victoryPoints}")
                print(f"MaxRoadLength:{p.maxRoadLength}, LongestRoad:{p.longestRoadFlag}\n")
        else:
            for p in list(self.playerQueue.queue):
                if currentPlayer.isAI:
                    print("AI discarding resources...")
                else:
                    p.discardResources()

            if currentPlayer.isAI:
                print("AI using heuristic robber...")
                currentPlayer.heuristic_move_robber(self.board)
            else:
                self.robber(currentPlayer)
                self.boardView.displayGameScreen()

    def check_longest_road(self, player_i) -> None:
        if player_i.maxRoadLength >= 5:
            longest = True
            for p in list(self.playerQueue.queue):
                if p.maxRoadLength >= player_i.maxRoadLength and p is not player_i:
                    longest = False
            if longest and not player_i.longestRoadFlag:
                prev = ""
                for p in list(self.playerQueue.queue):
                    if p.longestRoadFlag:
                        p.longestRoadFlag = False
                        p.victoryPoints -= 2
                        prev = f"from Player {p.name}"
                player_i.longestRoadFlag = True
                player_i.victoryPoints += 2
                print(f"Player {player_i.name} takes Longest Road {prev}")

    def check_largest_army(self, player_i) -> None:
        if player_i.knightsPlayed >= 3:
            largest = True
            for p in list(self.playerQueue.queue):
                if p.knightsPlayed >= player_i.knightsPlayed and p is not player_i:
                    largest = False
            if largest and not player_i.largestArmyFlag:
                prev = ""
                for p in list(self.playerQueue.queue):
                    if p.largestArmyFlag:
                        p.largestArmyFlag = False
                        p.victoryPoints -= 2
                        prev = f"from Player {p.name}"
                player_i.largestArmyFlag = True
                player_i.victoryPoints += 2
                print(f"Player {player_i.name} takes Largest Army {prev}")

    def playCatan(self) -> None:
        while not self.gameOver:
            for currPlayer in self.playerQueue.queue:
                print("---------------------------------------------------------------------------")
                print("Current Player:", currPlayer.name)

                turnOver = False
                diceRolled = False

                currPlayer.updateDevCards()
                currPlayer.devCardPlayedThisTurn = False

                while not turnOver:
                    if currPlayer.isAI:
                        diceNum = self.rollDice()
                        diceRolled = True
                        self.update_playerResources(diceNum, currPlayer)

                        currPlayer.move(self.board)
                        self.check_longest_road(currPlayer)
                        self.check_largest_army(currPlayer)
                        print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")

                        self.boardView.displayGameScreen()
                        turnOver = True

                    else:
                        for e in pygame.event.get():
                            if e.type == pygame.QUIT:
                                sys.exit(0)

                            if e.type == pygame.MOUSEBUTTONDOWN:
                                if self.boardView.rollDice_button.collidepoint(e.pos):
                                    if not diceRolled:
                                        diceNum = self.rollDice()
                                        diceRolled = True
                                        self.boardView.displayDiceRoll(diceNum)
                                        self.update_playerResources(diceNum, currPlayer)

                                if self.boardView.buildRoad_button.collidepoint(e.pos):
                                    if diceRolled:
                                        self.build(currPlayer, "ROAD")
                                        self.boardView.displayGameScreen()
                                        self.check_longest_road(currPlayer)
                                        print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")

                                if self.boardView.buildSettlement_button.collidepoint(e.pos):
                                    if diceRolled:
                                        self.build(currPlayer, "SETTLE")
                                        self.boardView.displayGameScreen()
                                        print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")

                                if self.boardView.buildCity_button.collidepoint(e.pos):
                                    if diceRolled:
                                        self.build(currPlayer, "CITY")
                                        self.boardView.displayGameScreen()
                                        print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")

                                if self.boardView.devCard_button.collidepoint(e.pos):
                                    if diceRolled:
                                        currPlayer.draw_devCard(self.board)
                                        print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")
                                        print("Available Dev Cards:", currPlayer.devCards)

                                if self.boardView.playDevCard_button.collidepoint(e.pos):
                                    currPlayer.play_devCard(self)
                                    self.boardView.displayGameScreen()
                                    self.check_largest_army(currPlayer)
                                    self.check_longest_road(currPlayer)
                                    print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")
                                    print("Available Dev Cards:", currPlayer.devCards)

                                if self.boardView.tradeBank_button.collidepoint(e.pos):
                                    currPlayer.initiate_trade(self, "BANK")
                                    print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")

                                if self.boardView.tradePlayers_button.collidepoint(e.pos):
                                    currPlayer.initiate_trade(self, "PLAYER")
                                    print(f"Player:{currPlayer.name}, Resources:{currPlayer.resources}, Points:{currPlayer.victoryPoints}")

                                if self.boardView.endTurn_button.collidepoint(e.pos):
                                    if diceRolled:
                                        print("Ending Turn!")
                                        turnOver = True

                    pygame.display.update()

                    if currPlayer.victoryPoints >= self.maxPoints:
                        self.gameOver = True
                        print("====================================================")
                        print(f"PLAYER {currPlayer.name} WINS!")
                        print("Exiting game in 10 seconds...")
                        break

                if self.gameOver:
                    start = pygame.time.get_ticks()
                    while pygame.time.get_ticks() - start < 10000:
                        pass
                    break


if __name__ == "__main__":
    newGame = catanGame()
    newGame.playCatan()
