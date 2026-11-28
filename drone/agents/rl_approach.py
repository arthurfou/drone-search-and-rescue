"""Agent 1.c (RL approche) : voit la cible et fonce dessus.

Brique du composite explore_approach. Contrairement à 1.a et 1.b, il reçoit en plus la position
attendue de la cible `rel` = (dx, dy, dz) en repère drone horizontal, fournie par le Kalman cible.
Poids : FPV_APPROACH, sinon drone/approach.pt.
"""

import sys

import numpy as np

from drone.approach_net import load_approach_actor
from drone.policy import Policy
from drone.weights import weight_path

APPROACH = weight_path("FPV_APPROACH", "approach.pt")


class RLApproach:
    def __init__(self, path=APPROACH):
        self.policy, self.use_local = None, False
        if path.exists():
            net = load_approach_actor(path)
            self.policy, self.use_local = Policy(net), net.extractor.use_local
        else:
            print(f"[agent] {path} absent", file=sys.stderr)

    @property
    def available(self):
        return self.policy is not None

    def obs(self, x, rel):
        """Identique à train.approach.env.ApproachEnv._obs (vec + position attendue de la cible)."""
        dx, dy, dz = rel
        extra = np.array([np.clip(dz / 50, -2, 2), np.arctan2(dy, dx) / np.pi,
                          np.arctan2(dz, np.hypot(dx, dy)) / (np.pi / 2)], np.float32)
        vec = np.concatenate([x["vec"], extra]).astype(np.float32)
        depth = np.clip(np.nan_to_num(x["depth"], nan=1., posinf=1., neginf=0.), 0., 1.)
        out = {"depth": depth.astype(np.float32), "vec": np.nan_to_num(vec, nan=0., posinf=3., neginf=-3.)}
        if self.use_local:
            out["local"] = np.clip(np.nan_to_num(x["local"], nan=0.), 0., 1.).astype(np.float32)
        return out

    def act(self, x, rel):
        return self.policy(self.obs(x, rel))
