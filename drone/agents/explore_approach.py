"""Agent composite 1.b + 1.c : l'explorateur cherche, l'agent d'approche fonce, et l'explorateur reprend si la cible est perdue.

    EXPLORE  --(cible détectée, Kalman cible initialisé, distance estimée <= HANDOFF_M)-->  APPROACH
    APPROACH --(cible invisible depuis plus de LOST_S secondes)----------------------->  EXPLORE

Un seul drone.features.Features, mis à jour à chaque pas quel que soit le mode : les cartes, l'estimateur
d'état et le Kalman cible sont déjà convergés au moment du relais (c'est l'hypothèse d'entraînement de
l'agent d'approche, voir train/approach/env.py). En repassant en EXPLORE, l'explorateur voit encore la
cible dans sa carte globale (canal blob) et sait où revenir.

Briques : drone.agents.rl_explore (poids FPV_EXPLORER) et drone.agents.rl_approach (poids FPV_APPROACH).
    FPV_LOST_S     secondes sans détection avant de rendre la main (déf. 4)
    FPV_HANDOFF_M  distance estimée (m) en dessous de laquelle on passe la main (déf. inf : dès la détection)
Sans poids d'approche : explorateur seul. Sans explorateur : hover tant que la cible n'est pas vue.
Dépend uniquement de numpy, torch et des modules de drone/.
"""

import os
import sys

import numpy as np

from drone.safe_agent import SafeAgent

LOST_STEPS = int(30 * float(os.environ.get("FPV_LOST_S", 4.)))
HANDOFF_M = float(os.environ.get("FPV_HANDOFF_M", "inf"))
EXPLORE, APPROACH_MODE = "explore", "approach"


class Agent(SafeAgent):
    def __init__(self):
        super().__init__()
        self.feat = self.explorer = self.approach = None
        self.mode, self.lost, self.switches = EXPLORE, 0, []   # switches : (pas, nouveau mode), pour le debug
        try:
            from drone.agents.rl_approach import RLApproach
            from drone.agents.rl_explore import RLExplore
            from drone.features import Features
            from drone.policy import init_torch
            init_torch()
            self.feat = Features()
            self.explorer, self.approach = RLExplore(), RLApproach()
        except Exception as exc:
            print(f"[agent] initialisation impossible, hover : {exc!r}", file=sys.stderr)

    def _reset(self):
        self.mode, self.lost, self.switches = EXPLORE, 0, []
        if self.feat is not None:
            self.feat.reset()

    # ------------------------------------------------------------ relais
    def _target_rel(self):
        """(dx, dy, dz) cible - drone en repère drone horizontal, ou None si le Kalman cible est vide."""
        from drone.features import BOX_HALF_H
        est, tf = self.feat.est, self.feat.target
        if tf.x is None:
            return None
        fwd, left = self.feat._heading()
        rel = tf.x - est.pos[:2]
        return float(rel @ fwd), float(rel @ left), float(BOX_HALF_H - est.pos[2])

    def _update_mode(self, detected, rel):
        if self.mode == EXPLORE:
            if detected and rel is not None and np.hypot(rel[0], rel[1]) <= HANDOFF_M and self.approach.available:
                self.mode, self.lost = APPROACH_MODE, 0
                self.switches.append((self.t, self.mode))
        else:
            self.lost = 0 if detected else self.lost + 1
            if rel is None or self.lost > LOST_STEPS:
                self.mode = EXPLORE
                self.switches.append((self.t, self.mode))

    # ------------------------------------------------------------ API évaluateur
    def _act(self, observation):
        if self.feat is None:
            return np.zeros(4, dtype=np.float32)
        x = self.feat(observation, self.last)
        rel = self._target_rel()
        self._update_mode(bool(observation["detected"]), rel)
        if self.mode == APPROACH_MODE:
            return self.approach.act(x, rel)
        if self.explorer.available:
            return self.explorer.act(x)
        return np.zeros(4, dtype=np.float32)
