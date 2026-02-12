"""Deep-learning multi-AI Catan game.

This module wires up four `deepLearningPlayer` instances so that they
play full Catan games against each other using the same clean-room
environment as the heuristic AI version, but **without** modifying the
original cleanroom project.
"""
from __future__ import annotations

import csv
import os
import queue
import random
import sys
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pygame
import matplotlib.pyplot as plt
import torch

from board import catanBoard
from gameView import catanGameView
from deepLearningPlayer import deepLearningPlayer


def set_seed(seed: Optional[int] = None) -> None:
    """Set random seeds for reproducibility.
    
    Sets seeds for Python's random, NumPy, and PyTorch.
    If seed is None, no seeds are set (random behavior).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For reproducibility, disable nondeterministic algorithms
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"Random seed set to: {seed}")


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


class catanDeepAIGame:
    """AI-only game with four deep-learning players."""

    def __init__(
        self,
        batch_mode: bool = False,
        game_id: Optional[int] = None,
        show_display: bool = True,
        batch_dir: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        self._code_dir = os.path.dirname(os.path.abspath(__file__))
        self._outputs_dir = os.path.join(self._code_dir, "outputs")
        os.makedirs(self._outputs_dir, exist_ok=True)
        
        self.batch_mode = batch_mode
        self.game_id = game_id
        self.show_display = show_display
        self._batch_dir = batch_dir if batch_mode else None
        
        if batch_mode and game_id is not None and batch_dir is not None:
            # Use the provided batch directory (all games in same batch share this)
            self._log_path = os.path.join(batch_dir, f"game_{game_id:04d}_log.txt")
            os.makedirs(batch_dir, exist_ok=True)
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._log_path = os.path.join(self._outputs_dir, f"catan_deep_ai_log_{stamp}.txt")
        
        self._tee = Tee(self._log_path)
        sys.stdout = self._tee
        print(f"Log file: {self._log_path}")

        # Set random seed if provided (for reproducibility)
        if seed is not None:
            # Use game_id as offset for batch mode to ensure each game has different seed
            actual_seed = seed + (game_id if game_id is not None else 0)
            set_seed(actual_seed)

        print("Initializing Settlers of Catan with four deep-learning AI Players...")
        self.board = catanBoard()

        self.gameOver = False
        self.maxPoints = 10
        self.numPlayers = 4  # fixed to four DL players

        self.diceStats = {i: 0 for i in range(2, 13)}
        self.diceStats_list = []

        print(f"Initializing game with {self.numPlayers} DL players...")
        print("Note: all players are deep-learning agents (no humans).")

        self.playerQueue = queue.Queue(self.numPlayers)
        self.gameSetup = True

        # Initialize pygame (needed for rendering even in batch mode)
        # In batch mode, use a more aggressive cleanup strategy
        if batch_mode:
            try:
                # Force cleanup of any existing pygame state
                if pygame.get_init():
                    pygame.display.quit()
                    pygame.quit()
                # Force garbage collection to free resources
                import gc
                gc.collect()
                # Small delay to let system fully clean up
                import time
                time.sleep(0.1)
            except:
                pass
        
        # Reinitialize pygame fresh for each game
        if not pygame.get_init():
            pygame.init()
        
        # In batch mode without display, minimize window updates
        # The display is still created but won't be shown/updated frequently
        self._batch_headless = batch_mode and not show_display
        
        self.boardView = catanGameView(
            self.board, self, show_legend=True, show_buttons=False
        )

        self.build_initial_settlements()
        
        # Game statistics to collect
        self.game_stats = {
            "winner": None,
            "num_turns": 0,
            "final_vps": {},
            "max_turn_limit_reached": False,
        }

    def _determine_starting_order(self, players: list) -> list:
        """Roll dice to determine starting order. Highest roll goes first.
        Tie-breaking: re-roll tied players until no ties remain."""
        print("Rolling dice to determine starting order...")
        rolls = {}
        for p in players:
            d1 = np.random.randint(1, 7)
            d2 = np.random.randint(1, 7)
            total = d1 + d2
            rolls[p] = total
            print(f"{p.name} rolls {total} ({d1} + {d2})")

        # Check for ties and re-roll until no ties
        while True:
            # Group players by roll value
            roll_groups = {}
            for p, roll_val in rolls.items():
                if roll_val not in roll_groups:
                    roll_groups[roll_val] = []
                roll_groups[roll_val].append(p)

            # Find ties (groups with more than one player)
            ties = {val: group for val, group in roll_groups.items() if len(group) > 1}
            if not ties:
                break

            # Re-roll all tied players
            print("Tie detected! Re-rolling tied players...")
            for roll_val, tied_players in ties.items():
                for p in tied_players:
                    d1 = np.random.randint(1, 7)
                    d2 = np.random.randint(1, 7)
                    new_total = d1 + d2
                    rolls[p] = new_total
                    print(f"{p.name} re-rolls {new_total} ({d1} + {d2})")

        # Sort players by roll (highest first)
        sorted_players = sorted(rolls.items(), key=lambda x: x[1], reverse=True)
        ordered = [p for p, _ in sorted_players]
        print("Starting order determined:")
        for idx, p in enumerate(ordered, 1):
            print(f"  {idx}. {p.name} (rolled {rolls[p]})")
        return ordered

    def build_initial_settlements(self) -> None:
        playerColors = ["black", "darkslateblue", "magenta4", "orange1"]
        players_created = []
        for i in range(self.numPlayers):
            name = f"DL-{i + 1}"
            p = deepLearningPlayer(name, playerColors[i])
            # Reuse heuristic starting resource setup
            p.updateAI()
            players_created.append(p)

        # Determine starting order by dice roll
        playerList = self._determine_starting_order(players_created)

        # Rebuild queue in the determined order
        self.playerQueue = queue.Queue(self.numPlayers)
        for p in playerList:
            self.playerQueue.put(p)
        
        # Load saved weights if in batch mode and weights exist
        if self.batch_mode and self._batch_dir:
            weights_dir = os.path.join(self._batch_dir, "model_weights")
            if os.path.exists(weights_dir):
                for p in playerList:
                    if hasattr(p, "load_weights"):
                        loaded = p.load_weights(weights_dir)
                        if loaded:
                            print(f"Loaded saved weights for {p.name}")
                        else:
                            print(f"No saved weights found for {p.name} (starting fresh)")

        # First settlement / road in player order
        for p in playerList:
            p.initial_setup(self.board)
            if self.show_display:
                pygame.event.pump()
                self.boardView.displayGameScreen()
                pygame.time.delay(500)

        # Second settlement / road in reverse order, with starting resources
        playerList.reverse()
        for p in playerList:
            p.initial_setup(self.board)
            if self.show_display:
                pygame.event.pump()
                self.boardView.displayGameScreen()
                pygame.time.delay(500)

            print(f"Player {p.name} starts with {len(p.setupResources)} resources")
            for adj_hex in self.board.boardGraph[p.buildGraph["SETTLEMENTS"][-1]].adjacentHexList:
                res = self.board.hexTileDict[adj_hex].resource.type
                if res != "DESERT":
                    p.resources[res] += 1
                    print(f"{p.name} collects 1 {res} from Settlement")

        if self.show_display:
            pygame.time.delay(2000)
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

    def playCatan(self) -> Dict:
        numTurns = 0
        maxTurns = 500  # safety cap to avoid effectively endless games
        winner = None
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

                self.check_longest_road(currPlayer)
                self.check_largest_army(currPlayer)

                # Skip all display updates during gameplay in batch mode
                # Only render final board state at the end
                if self.show_display:
                    self.boardView.displayGameScreen()
                else:
                    # In batch mode, just keep pygame responsive without rendering
                    pygame.event.pump()

                if currPlayer.victoryPoints >= self.maxPoints:
                    self.gameOver = True
                    winner = currPlayer
                    print("====================================================")
                    print(f"PLAYER {currPlayer.name} WINS!")
                    print(f"Game ended after {numTurns} turns")
                    # Don't render here - only render final board state at the end
                    break

                if numTurns >= maxTurns:
                    print("Maximum turn limit reached; ending game without a winner.")
                    self.gameOver = True
                    self.game_stats["max_turn_limit_reached"] = True
                    break

            if self.gameOver:
                break

        # Collect final statistics
        self.game_stats["num_turns"] = numTurns
        if winner is not None:
            self.game_stats["winner"] = winner.name
        for p in list(self.playerQueue.queue):
            self.game_stats["final_vps"][p.name] = p.victoryPoints

        # Render final board state (needed for image save and display)
        self.boardView.displayGameScreen()
        pygame.display.update()  # Ensure final board is visible on screen
        
        # Save final board image
        if self.batch_mode and self.game_id is not None:
            # Use the same batch_dir that was passed to __init__
            batch_dir = os.path.dirname(self._log_path)
            self._final_board_path = os.path.join(batch_dir, f"game_{self.game_id:04d}_final_board.png")
        else:
            img_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._final_board_path = os.path.join(
                self._outputs_dir, f"deep_final_board_{img_stamp}.png"
            )
        pygame.image.save(self.boardView.screen, self._final_board_path)
        print(f"Final board saved to {self._final_board_path}")

        # Simple REINFORCE-style update for each DL player
        if winner is not None:
            players = list(self.playerQueue.queue)
            for p in players:
                if hasattr(p, "on_game_end"):
                    p.on_game_end(p is winner)
            
            # Save weights after learning update (for batch mode)
            if self.batch_mode and self._batch_dir:
                weights_dir = os.path.join(self._batch_dir, "model_weights")
                for p in players:
                    if hasattr(p, "save_weights"):
                        p.save_weights(weights_dir)

        return self.game_stats

    def _run_post_game_analysis(self) -> str:
        """Save a dice histogram similar to the heuristic AI game. Returns path."""
        if not self.diceStats_list:
            return ""
        
        plt.figure(figsize=(8, 6))
        plt.hist(self.diceStats_list, bins=11, edgecolor="black")
        plt.xlabel("Dice Roll Sum")
        plt.ylabel("Frequency")
        plt.title(f"Dice Roll Distribution{' - Game ' + str(self.game_id) if self.game_id else ''}")
        plt.grid(True, alpha=0.3)
        
        if self.batch_mode and self.game_id is not None:
            # Use the same batch_dir that was passed to __init__
            batch_dir = os.path.dirname(self._log_path)
            hist_path = os.path.join(batch_dir, f"game_{self.game_id:04d}_dice_histogram.png")
        else:
            hist_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            hist_path = os.path.join(self._outputs_dir, f"deep_dice_histogram_{hist_stamp}.png")
        
        plt.savefig(hist_path, dpi=150, bbox_inches="tight")
        plt.close()  # Close figure to free memory in batch mode
        print(f"Dice histogram saved to {hist_path}")
        
        if not self.batch_mode:
            plt.show()
        
        return hist_path

    def _close_log(self) -> None:
        if hasattr(self, "_tee"):
            self._tee.close()

    def cleanup(self) -> None:
        """Clean up resources after game completion."""
        self._close_log()
        # Close any matplotlib figures
        plt.close("all")
        # Clean up pygame if in batch mode (don't quit in single game mode)
        if self.batch_mode:
            try:
                # Aggressive cleanup for batch mode
                if hasattr(self, "boardView") and hasattr(self.boardView, "screen"):
                    del self.boardView.screen
                pygame.display.quit()
                pygame.quit()
                # Force garbage collection
                import gc
                gc.collect()
            except:
                pass

    def run_single_game(self) -> Dict:
        """Run a single game and return statistics."""
        try:
            stats = self.playCatan()
            hist_path = self._run_post_game_analysis()
            stats["dice_histogram_path"] = hist_path
            stats["final_board_path"] = self._final_board_path
            return stats
        finally:
            self.cleanup()


def run_batch_simulations(num_games: int, seed: Optional[int] = None) -> None:
    """Run multiple simulations and collect data.
    
    Model weights are saved after each game and loaded at the start of the next,
    allowing learning to accumulate across games.
    
    Args:
        num_games: Number of games to simulate
        seed: Random seed for reproducibility. If provided, each game will use
              seed + game_id to ensure different but reproducible randomness.
    """
    print(f"\n{'='*60}")
    print(f"Starting batch simulation: {num_games} games")
    print("Model weights will persist across games for continuous learning.")
    if seed is not None:
        print(f"Using seed: {seed} (each game will use seed + game_id)")
    print(f"{'='*60}\n")
    
    batch_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs", f"batch_{batch_stamp}"
    )
    os.makedirs(batch_dir, exist_ok=True)
    # Create weights directory for model persistence
    weights_dir = os.path.join(batch_dir, "model_weights")
    os.makedirs(weights_dir, exist_ok=True)
    print(f"Batch directory: {batch_dir}")
    print(f"Model weights directory: {weights_dir}\n")
    
    all_stats = []
    import gc
    
    for game_num in range(1, num_games + 1):
        print(f"\n{'='*60}")
        print(f"Game {game_num}/{num_games}")
        print(f"{'='*60}\n")
        
        game = None
        try:
            # Create game instance
            game = catanDeepAIGame(
                batch_mode=True, game_id=game_num, show_display=False, batch_dir=batch_dir, seed=seed
            )
            stats = game.run_single_game()
            stats["game_id"] = game_num
            all_stats.append(stats)
            print(f"Game {game_num} completed. Winner: {stats.get('winner', 'None')}")
            
            # Ensure cleanup even on success
            if game:
                try:
                    game.cleanup()
                except:
                    pass
                # Dereference game object
                del game
                game = None
            
            # Force garbage collection every 3 games to prevent memory buildup
            if game_num % 3 == 0:
                gc.collect()
                print(f"  [Memory cleanup after game {game_num}]")
        except KeyboardInterrupt:
            print(f"\nBatch simulation interrupted at game {game_num}")
            break
        except Exception as e:
            import traceback
            error_msg = f"Error in game {game_num}: {e}\n{traceback.format_exc()}"
            print(error_msg)
            # Log error to file
            error_log_path = os.path.join(batch_dir, f"game_{game_num:04d}_error.txt")
            with open(error_log_path, "w") as f:
                f.write(error_msg)
            all_stats.append({
                "game_id": game_num,
                "winner": "ERROR",
                "num_turns": 0,
                "final_vps": {},
                "max_turn_limit_reached": False,
                "error": str(e),
            })
            # Try to clean up pygame and game instance before continuing
            if game:
                try:
                    game.cleanup()
                except:
                    pass
            try:
                pygame.display.quit()
                pygame.quit()
                gc.collect()
                # Extra delay after error
                import time
                time.sleep(0.2)
            except:
                pass
    
    # Create summary CSV
    summary_path = os.path.join(batch_dir, "simulation_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Game ID",
            "Winner",
            "Turns",
            "DL-1 VP",
            "DL-2 VP",
            "DL-3 VP",
            "DL-4 VP",
            "Max Turn Limit Reached",
        ])
        
        for stats in all_stats:
            vps = stats.get("final_vps", {})
            writer.writerow([
                stats.get("game_id", "?"),
                stats.get("winner", "None"),
                stats.get("num_turns", 0),
                vps.get("DL-1", 0),
                vps.get("DL-2", 0),
                vps.get("DL-3", 0),
                vps.get("DL-4", 0),
                stats.get("max_turn_limit_reached", False),
            ])
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print("BATCH SIMULATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total games: {num_games}")
    
    winners = [s.get("winner") for s in all_stats if s.get("winner") and s.get("winner") != "ERROR"]
    if winners:
        from collections import Counter
        win_counts = Counter(winners)
        print("\nWin counts:")
        for player, count in win_counts.most_common():
            print(f"  {player}: {count} ({count/len(winners)*100:.1f}%)")
    
    avg_turns = np.mean([s.get("num_turns", 0) for s in all_stats])
    print(f"\nAverage turns per game: {avg_turns:.1f}")
    
    max_limit_reached = sum(1 for s in all_stats if s.get("max_turn_limit_reached", False))
    print(f"Games hitting max turn limit: {max_limit_reached}")
    
    errors = sum(1 for s in all_stats if s.get("winner") == "ERROR")
    if errors > 0:
        print(f"Games with errors: {errors}")
    
    print(f"\nSummary CSV saved to: {summary_path}")
    print(f"All game data saved to: {batch_dir}")
    print(f"Model weights saved to: {weights_dir}")
    print(f"{'='*60}\n")
    
    # Final cleanup
    try:
        pygame.display.quit()
        pygame.quit()
        import gc
        gc.collect()
    except:
        pass
    plt.close("all")


if __name__ == "__main__":
    print("=" * 60)
    print("Catan Deep Learning AI Game")
    print("=" * 60)
    print("\nChoose mode:")
    print("1. Single game (with display)")
    print("2. Batch simulations (multiple games, no display)")
    
    while True:
        try:
            choice = input("\nEnter choice (1 or 2): ").strip()
            if choice == "1":
                print("\nStarting single game...")
                seed_input = input("Enter random seed (press Enter for random): ").strip()
                seed = int(seed_input) if seed_input else None
                if seed is not None:
                    print(f"Using seed: {seed}")
                game = catanDeepAIGame(batch_mode=False, show_display=True, seed=seed)
                stats = game.run_single_game()
                print("\nGame completed!")
                print(f"Winner: {stats.get('winner', 'None')}")
                print(f"Turns: {stats.get('num_turns', 0)}")
                break
            elif choice == "2":
                try:
                    num_games = int(input("Enter number of games to simulate: "))
                    if num_games > 0:
                        seed_input = input("Enter random seed (press Enter for random): ").strip()
                        seed = int(seed_input) if seed_input else None
                        if seed is not None:
                            print(f"Using seed: {seed} (each game will use seed + game_id)")
                        run_batch_simulations(num_games, seed=seed)
                        break
                    else:
                        print("Please enter a positive number.")
                except ValueError:
                    print("Please enter a valid number.")
            else:
                print("Please enter 1 or 2.")
        except ValueError:
            print("Invalid input. Please enter a number.")
        except KeyboardInterrupt:
            print("\nCancelled.")
            sys.exit(0)
