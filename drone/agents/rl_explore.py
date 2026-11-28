"""Agent 1.b (RL exploration) : se déplace, cherche la cible et s'en rapproche.

Brique du composite explore_approach : prend les features déjà calculées (drone.features.Features)
et renvoie l'action brute du réseau. Poids : FPV_EXPLORER, sinon drone/explorer.pt.
"""

import sys

import numpy as np

from drone.policy import Policy
from drone.policy_net import load_actor
from drone.weights import weight_path

EXPLORER = weight_path("FPV_EXPLORER", "explorer.pt")


class RLExplore:
    def __init__(self, path=EXPLORER):
        self.policy = None
        if path.exists():
            self.policy = Policy(load_actor(path))
        else:
            print(f"[agent] {path} absent", file=sys.stderr)

    @property
    def available(self):
        return self.policy is not None

    @staticmethod
    def obs(x):
        return {k: np.nan_to_num(v, nan=0., posinf=1., neginf=0.).astype(np.float32) for k, v in x.items()}

    def act(self, x):
        return self.policy(self.obs(x))
