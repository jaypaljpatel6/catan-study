"""AI-only Catan simulation with dice histogram."""
from __future__ import annotations

import os
import queue
import sys
from datetime import datetime

import numpy as np
import pygame
import matplotlib.pyplot as plt

from board import catanBoard
from gameView import catanGameView
from heuristicAIPlayer import heuristicAIPlayer


class Tee:
    """Write to both stdout and a log file."""

    def __init__(self, log_path: str):
        self._file = open(log_path, "w", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, data: str) -> None:
        self._stdout.write(data)
        self._file.write(data)
        self._file.flush()

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()
        sys.stdout = self._stdout


class catanAIGame:
    def __init__(self) -> None:
        self._code_dir = os.path.dirname(os.path.abspath(__file__))
        self._outputs_dir = os.path.join(self._code_dir, "outputs")
        os.makedirs(self._outputs_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_path = os.path.join(self._outputs_dir, f"catan_ai_log_{stamp}.txt")
        self._tee = Tee(self._log_path)
        sys.stdout = self._tee
        print(f"Log file: {self._log_path}")

        print("Initializing Settlers of Catan with only AI Players...")
        self.board = catanBoard()

        self.gameOver = False
        self.maxPoints = 10
        self.numPlayers = 0

        self.diceStats = {i: 0 for i in range(2, 13)}
        self.diceStats_list = []

        while self.numPlayers not in [3, 4]:
            try:
                self.numPlayers = int(input("Enter Number of Players (3 or 4):"))
            except ValueError:
                print("Please input a valid number")

        print(f"Initializing game with {self.numPlayers} players...")
        print("Note that Player 1 goes first, Player 2 second and so forth.")

        self.playerQueue = queue.Queue(self.numPlayers)
        self.gameSetup = True

        self.boardView = catanGameView(
            self.board, self, show_legend=True, show_buttons=False
        )

        self.build_initial_settlements()
        self.playCatan()
        self._close_log()

        plt.hist(self.diceStats_list, bins=11)
        hist_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        hist_path = os.path.join(self._outputs_dir, f"dice_histogram_{hist_stamp}.png")
        plt.savefig(hist_path)
        print(f"Dice histogram saved to {hist_path}")
        plt.show()

    def build_initial_settlements(self) -> None:
        playerColors = ["black", "darkslateblue", "magenta4", "orange1"]
        for i in range(self.numPlayers):
            name = input(f"Enter AI Player {i + 1} name: ")
            p = heuristicAIPlayer(name, playerColors[i])
            p.updateAI()
            self.playerQueue.put(p)

        playerList = list(self.playerQueue.queue)

        for p in playerList:
            p.initial_setup(self.board)
            pygame.event.pump()
            self.boardView.displayGameScreen()
            pygame.time.delay(1000)

        playerList.reverse()
        for p in playerList:
            p.initial_setup(self.board)
            pygame.event.pump()
            self.boardView.displayGameScreen()
            pygame.time.delay(1000)

            print(f"Player {p.name} starts with {len(p.setupResources)} resources")
            for adj_hex in self.board.boardGraph[p.buildGraph["SETTLEMENTS"][-1]].adjacentHexList:
                res = self.board.hexTileDict[adj_hex].resource.type
                if res != "DESERT":
                    p.resources[res] += 1
                    print(f"{p.name} collects 1 {res} from Settlement")

        pygame.time.delay(5000)
        self.gameSetup = False

    def rollDice(self) -> int:
        d1 = np.random.randint(1, 7)
        d2 = np.random.randint(1, 7)
        total = d1 + d2
        print("Dice Roll =", total, "{", d1, d2, "}")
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
                print(f"MaxRoadLength:{p.maxRoadLength}, Longest Road:{p.longestRoadFlag}\n")
        else:
            print("AI using heuristic robber...")
            currentPlayer.heuristic_move_robber(self.board)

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

    def try_interplayer_trade(self, currPlayer) -> None:
        """If current AI wants to trade with another AI and they accept, execute the trade."""
        proposal = currPlayer.propose_interplayer_trade(self)
        if proposal is None:
            return
        target, r_give, amt_give, r_recv, amt_recv = proposal
        if target.would_accept_trade(currPlayer, r_give, amt_give, r_recv, amt_recv):
            currPlayer.execute_trade_with_player(target, r_give, amt_give, r_recv, amt_recv)

    def playCatan(self) -> None:
        numTurns = 0
        while not self.gameOver:
            for currPlayer in self.playerQueue.queue:
                numTurns += 1
                print("---------------------------------------------------------------------------")
                print("Current Player:", currPlayer.name)

                diceNum = self.rollDice()
                self.diceStats[diceNum] += 1
                self.diceStats_list.append(diceNum)

                self.update_playerResources(diceNum, currPlayer)
                currPlayer.move(self.board)
                self.try_interplayer_trade(currPlayer)

                self.check_longest_road(currPlayer)
                self.check_largest_army(currPlayer)

                self.boardView.displayGameScreen()

                if currPlayer.victoryPoints >= self.maxPoints:
                    self.gameOver = True
                    print("====================================================")
                    print(f"PLAYER {currPlayer.name} WINS!")
                    print(f"Game ended after {numTurns} turns")
                    self.boardView.displayGameScreen()
                    img_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self._final_board_path = os.path.join(
                        self._outputs_dir, f"final_board_{img_stamp}.png"
                    )
                    pygame.image.save(self.boardView.screen, self._final_board_path)
                    print(f"Final board saved to {self._final_board_path}")
                    break

            if self.gameOver:
                break

    def _close_log(self) -> None:
        if hasattr(self, "_tee"):
            self._tee.close()


if __name__ == "__main__":
    catanAIGame()
