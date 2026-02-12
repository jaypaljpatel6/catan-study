"""State container for future RL experiments."""
from __future__ import annotations


class modelState:
    def __init__(self, catan_game=None) -> None:
        # Placeholder structures to be expanded for RL training
        self.vertexState = [0] * 54
        self.edgeState = []
        self.actionList = []

        self.game = catan_game
