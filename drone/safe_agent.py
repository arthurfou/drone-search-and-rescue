"""Classe de base des agents : un bug ponctuel ne doit pas coûter le vol entier.

L'évaluateur compte une exception dans `act` comme une défaite. SafeAgent enveloppe donc `_act` et `_reset` :
en cas d'erreur, elle renvoie un hover (action nulle) et affiche les trois premières erreurs sur stderr.
Elle nettoie aussi l'action (NaN, bornes [-1, 1]) et garde la dernière action (`last`) et le pas courant (`t`).

Une sous-classe écrit `_act(observation) -> action brute` et, si besoin, `_reset()`.
"""

import sys

import numpy as np

MAX_REPORTS = 3


class SafeAgent:
    def __init__(self):
        self.errors = 0
        self.last = np.zeros(4, dtype=np.float32)
        self.t = 0

    def reset(self):
        self.last = np.zeros(4, dtype=np.float32)
        self.t = 0
        try:
            self._reset()
        except Exception as exc:
            self._report(exc)

    def act(self, observation):
        try:
            out = self._act(observation)
            action = np.clip(np.nan_to_num(out, nan=0., posinf=1., neginf=-1.), -1., 1.).astype(np.float32)
        except Exception as exc:
            self._report(exc)
            action = np.zeros(4, dtype=np.float32)
        self.last = action
        self.t += 1
        return action

    def _reset(self):
        pass

    def _act(self, observation):
        return np.zeros(4, dtype=np.float32)

    def _report(self, exc):
        self.errors += 1
        if self.errors <= MAX_REPORTS:
            print(f"[agent] erreur {self.errors} : {exc!r}", file=sys.stderr)
