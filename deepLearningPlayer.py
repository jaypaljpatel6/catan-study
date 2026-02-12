"""Deep learning-based Catan AI player.

This player wraps the existing clean-room rules and heuristic setup logic
with a small policy network that learns (very simply) from game outcomes.

The goal is to have **four deep learning players** play against each other
in a new game variant, without touching the original cleanroom project.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from player import player
from heuristicAIPlayer import heuristicAIPlayer


# ----- Policy network -----


class PolicyNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_actions: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Discrete high-level actions the policy can choose
ACTION_PASS = 0
ACTION_BUILD_ROAD = 1
ACTION_BUILD_SETTLEMENT = 2
ACTION_BUILD_CITY = 3
ACTION_DRAW_DEV = 4
ACTION_TRADE_BANK = 5
NUM_ACTIONS = 6


class deepLearningPlayer(heuristicAIPlayer):
    """Deep-learning Catan AI player based on a simple policy network.

    We subclass `heuristicAIPlayer` so that we can reuse its initial
    settlement logic and various helper methods, but override the main
    `move` routine to be driven by a neural policy instead of heuristics.
    """

    def __init__(self, playerName: str, playerColor: str, lr: float = 1e-3) -> None:
        super().__init__(playerName, playerColor)  # type: ignore[call-arg]
        # Mark as AI and let the parent configure initial resources later
        self.isAI = True

        # Simple feature vector:
        # [BRICK, WOOD, WHEAT, SHEEP, ORE,     -> 5
        #  settlementsLeft, roadsLeft, citiesLeft,  -> 3
        #  victoryPoints, maxRoadLength,            -> 2
        #  longestRoadFlag, largestArmyFlag]        -> 2
        # Total = 12
        self._feature_dim = 12

        self._policy = PolicyNet(self._feature_dim, hidden_dim=64, num_actions=NUM_ACTIONS)
        self._optimizer = optim.Adam(self._policy.parameters(), lr=lr)

        # (state, action_index) for the current game
        self._trajectory: List[Tuple[torch.Tensor, int]] = []
        
        # Track if this player has been initialized from saved weights
        self._weights_loaded = False

    # We still call heuristicAIPlayer.updateAI() from the game code to set
    # starting resources and any heuristic-specific fields like setupResources.

    # ----- State encoding and action selection -----

    def _encode_state(self) -> torch.Tensor:
        """Encode a coarse-grained view of this player's state."""
        # Fixed resource order for features
        res_order = ["BRICK", "WOOD", "WHEAT", "SHEEP", "ORE"]
        res_vals = [float(self.resources.get(r, 0)) for r in res_order]
        piece_vals = [
            float(self.settlementsLeft),
            float(self.roadsLeft),
            float(self.citiesLeft),
        ]
        misc_vals = [
            float(self.victoryPoints),
            float(self.maxRoadLength),
            1.0 if self.longestRoadFlag else 0.0,
            1.0 if self.largestArmyFlag else 0.0,
        ]
        feats = res_vals + piece_vals + misc_vals
        x = torch.tensor(feats, dtype=torch.float32)
        return x

    def _sample_action(self, state: torch.Tensor) -> int:
        """Sample an action index from the policy network."""
        with torch.no_grad():
            logits = self._policy(state)
            probs = torch.softmax(logits, dim=-1)
            # Guard against numerical issues
            if torch.isnan(probs).any():
                return ACTION_PASS
            action_idx = torch.multinomial(probs, num_samples=1).item()
        return int(action_idx)

    # ----- High-level move -----

    def move(self, board) -> None:  # type: ignore[override]
        """Choose and execute a high-level action using the policy network."""
        print(f"DL Player {self.name} playing...")

        # Encode state and sample an action
        state = self._encode_state()
        action_idx = self._sample_action(state)
        # Store a detached copy of the state for training later
        self._trajectory.append((state.detach(), action_idx))

        # Execute the chosen action using existing rule helpers
        self._execute_action(action_idx, board)

    def _execute_action(self, action_idx: int, board) -> None:
        """Map an abstract action index to concrete game operations."""
        if action_idx == ACTION_PASS:
            # Fall back to the original heuristic behavior so the game progresses
            super().move(board)
            return

        if action_idx == ACTION_BUILD_SETTLEMENT:
            possible = board.get_potential_settlements(self)
            if possible:
                choice_idx = np.random.randint(0, len(possible))
                v = list(possible.keys())[choice_idx]
                self.build_settlement(v, board)
            else:
                # If the policy asked for a settlement but none are legal,
                # delegate to the heuristic move for a meaningful action.
                super().move(board)
            return

        if action_idx == ACTION_BUILD_CITY:
            possible = board.get_potential_cities(self)
            if possible and self.resources["WHEAT"] >= 2 and self.resources["ORE"] >= 3:
                choice_idx = np.random.randint(0, len(possible))
                v = list(possible.keys())[choice_idx]
                self.build_city(v, board)
            else:
                super().move(board)
            return

        if action_idx == ACTION_BUILD_ROAD:
            if self.resources["BRICK"] > 0 and self.resources["WOOD"] > 0:
                possible_roads = board.get_potential_roads(self)
                if possible_roads:
                    choice_idx = np.random.randint(0, len(possible_roads))
                    edge = list(possible_roads.keys())[choice_idx]
                    self.build_road(edge[0], edge[1], board)
                else:
                    super().move(board)
            else:
                super().move(board)
            return

        if action_idx == ACTION_DRAW_DEV:
            self.draw_devCard(board)
            return

        if action_idx == ACTION_TRADE_BANK:
            # Very simple: if we have 4+ of some resource and 0 of another,
            # perform a 4:1 bank trade using existing helper.
            for r1, amount in self.resources.items():
                if amount >= 4:
                    for r2, amt2 in self.resources.items():
                        if r2 != r1 and amt2 == 0:
                            self.trade_with_bank(r1, r2)
                            return
            # If no sensible bank trade, fall back to heuristic behavior
            super().move(board)

    # ----- Training after a game -----

    def on_game_end(self, won: bool) -> None:
        """Very simple REINFORCE-style update after each game.

        If this player won, we push the policy towards the actions taken;
        otherwise we make a small negative update. This is intentionally
        lightweight and meant as a demonstration, not a tuned RL agent.
        """
        if not self._trajectory:
            return

        reward = 1.0 if won else 0.0
        if reward == 0.0:
            # You can choose to skip updates on losses, but here we still
            # apply a small signal so that exploration slowly improves.
            reward = -0.1

        self._policy.train()
        loss = torch.tensor(0.0, dtype=torch.float32)

        for state, action_idx in self._trajectory:
            logits = self._policy(state)
            log_probs = torch.log_softmax(logits, dim=-1)
            log_p = log_probs[action_idx]
            loss = loss - reward * log_p

        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        # Clear trajectory for next game
        self._trajectory = []

    def save_weights(self, save_dir: str) -> str:
        """Save the policy network weights to disk. Returns path to saved file."""
        import os
        os.makedirs(save_dir, exist_ok=True)
        weight_path = os.path.join(save_dir, f"{self.name}_policy_weights.pt")
        torch.save(
            {
                "policy_state_dict": self._policy.state_dict(),
                "optimizer_state_dict": self._optimizer.state_dict(),
                "feature_dim": self._feature_dim,
            },
            weight_path,
        )
        return weight_path

    def load_weights(self, save_dir: str) -> bool:
        """Load policy network weights from disk. Returns True if loaded, False if not found."""
        import os
        weight_path = os.path.join(save_dir, f"{self.name}_policy_weights.pt")
        if not os.path.exists(weight_path):
            return False
        try:
            checkpoint = torch.load(weight_path, map_location="cpu")
            self._policy.load_state_dict(checkpoint["policy_state_dict"])
            self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self._weights_loaded = True
            return True
        except Exception as e:
            print(f"Warning: Failed to load weights for {self.name}: {e}")
            return False
