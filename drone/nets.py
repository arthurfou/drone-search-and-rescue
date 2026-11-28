"""Briques de réseaux communes à tous les agents RL, en PyTorch pur (aucune dépendance à stable-baselines3).

    conv, depth_cnn, local_cnn, glob_cnn, vec_mlp, fuse_mlp    couches des encodeurs
    make_pi                                                    2x256 (tanh), identique à mlp_extractor.policy_net de SB3
    Actor                                                      encodeur + pi + 4 sticks (moyenne non bornée)

Les noms des sous-modules (extractor, pi, action, depth, local, glob, vec, fuse) fixent les clés des fichiers .pt :
ne pas les renommer sans convertir les poids.
"""

import torch
from torch import nn

FEATURES_DIM = 256
PI_HIDDEN = (256, 256)
N_ACTIONS = 4
EXPORT_KEYS = ("extractor", "pi", "action")      # clés du fichier .pt : state_dict de chaque sous-réseau


def conv(cin, cout, k, stride):
    return [nn.Conv2d(cin, cout, k, stride, k // 2), nn.ReLU()]


def depth_cnn():
    return nn.Sequential(*conv(2, 16, 5, 2), *conv(16, 32, 3, 2), *conv(32, 32, 3, 2), nn.Flatten())


def local_cnn():
    return nn.Sequential(*conv(5, 16, 5, 2), *conv(16, 32, 3, 2), *conv(32, 64, 3, 2), *conv(64, 64, 3, 2), nn.Flatten())


def glob_cnn():
    return nn.Sequential(*conv(4, 16, 3, 1), *conv(16, 32, 3, 2), *conv(32, 32, 3, 2), *conv(32, 32, 3, 2), nn.Flatten())


def vec_mlp(dim):
    return nn.Sequential(nn.Linear(dim, 128), nn.ReLU())


def fuse_mlp(n):
    return nn.Sequential(nn.Linear(n, FEATURES_DIM), nn.ReLU())


def out_size(module, shape):
    """Taille de sortie aplatie d'une branche pour une entrée de forme `shape` (sans batch)."""
    with torch.no_grad():
        return module(torch.zeros(1, *shape)).shape[1]


def make_pi():
    layers, last = [], FEATURES_DIM
    for h in PI_HIDDEN:
        layers += [nn.Linear(last, h), nn.Tanh()]
        last = h
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Encodeur + 2x256 (tanh) + 4 sticks. L'appelant coupe la sortie à [-1, 1]."""

    def __init__(self, extractor):
        super().__init__()
        self.extractor = extractor
        self.pi = make_pi()
        self.action = nn.Linear(PI_HIDDEN[-1], N_ACTIONS)

    def forward(self, obs):
        return self.action(self.pi(self.extractor(obs)))

    def load_exported(self, state):
        for key in EXPORT_KEYS:
            getattr(self, key).load_state_dict(state[key])
        return self.eval()


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)
