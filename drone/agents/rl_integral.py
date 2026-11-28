"""Agent 1.a (RL intégral) : un seul réseau cherche et fonce sur la cible. features -> réseau -> sticks RC.

Dépend uniquement de numpy, torch et des modules de drone/. Poids : FPV_WEIGHTS, sinon drone/policy.pt ;
s'ils manquent, ou en cas d'erreur, l'agent renvoie un hover valide.
"""

import sys

import numpy as np

from drone.safe_agent import SafeAgent
from drone.weights import weight_path

WEIGHTS = weight_path("FPV_WEIGHTS", "policy.pt")   # FPV_WEIGHTS : évaluer un autre checkpoint sans copier de fichier


class Agent(SafeAgent):
    def __init__(self):
        super().__init__()
        self.feat = self.policy = None
        try:
            from drone.features import Features
            from drone.policy import Policy, init_torch
            from drone.policy_net import load_actor
            init_torch()
            self.feat = Features()
            if WEIGHTS.exists():
                self.policy = Policy(load_actor(WEIGHTS))
            else:
                print(f"[agent] {WEIGHTS} absent : hover", file=sys.stderr)
        except Exception as exc:
            print(f"[agent] initialisation impossible, hover : {exc!r}", file=sys.stderr)

    def _reset(self):
        if self.feat is not None:
            self.feat.reset()

    def _act(self, observation):
        if self.policy is None or self.feat is None:
            return np.zeros(4, dtype=np.float32)
        return self.policy(self.feat(observation, self.last))
