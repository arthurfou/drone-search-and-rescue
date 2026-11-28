"""Réseau des agents 1.a et 1.b (entrée complète de drone.features.Features).

    FPVNet     encodeur : dict d'observations (drone.features.SHAPES, avec dimension batch) -> (B, 256)
    ActorNet   FPVNet + 2x256 (tanh) + sortie 4 sticks (moyenne, non bornée : l'appelant coupe à [-1, 1])

Entraînement : train/train.py enveloppe FPVNet comme extracteur de features SB3 ; les couches
`pi` et `action` ont exactement la structure de mlp_extractor.policy_net et action_net
de SB3, ce qui permet d'exporter les poids tels quels (voir drone.nets.EXPORT_KEYS).
"""

import torch
from torch import nn

from drone.features import SHAPES
from drone.nets import (  # noqa: F401  (réexportés pour train/)
    FEATURES_DIM, N_ACTIONS, PI_HIDDEN, Actor, depth_cnn, fuse_mlp, glob_cnn, load_state, local_cnn, out_size, vec_mlp)


class FPVNet(nn.Module):
    """Un petit CNN par carte, un MLP pour le vecteur, puis fusion."""

    def __init__(self):
        super().__init__()
        self.depth, self.local, self.glob = depth_cnn(), local_cnn(), glob_cnn()
        self.vec = vec_mlp(SHAPES["vec"][0])
        self.fuse = fuse_mlp(sum(out_size(getattr(self, k), SHAPES[k]) for k in SHAPES if k != "vec") + 128)

    def forward(self, obs):
        return self.fuse(torch.cat([getattr(self, k)(obs[k]) for k in ("depth", "local", "glob", "vec")], dim=1))


class ActorNet(Actor):
    def __init__(self):
        super().__init__(FPVNet())


def load_actor(path):
    return ActorNet().load_exported(load_state(path))
