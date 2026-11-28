"""Réseau de l'agent d'approche 1.c.

    ApproachNet    encodeur : {"depth": (B, 2, 32, 56), "vec": (B, vec_dim)[, "local": (B, 5, 64, 64)]} -> (B, 256)
    ApproachActor  encodeur + 2x256 (tanh) + 4 sticks (moyenne non bornée : l'appelant coupe à [-1, 1])

Même CNN depth et même MLP vec que drone.policy_net.FPVNet ; la branche "local" (carte d'occupation
égocentrée, même CNN que FPVNet.local) est optionnelle. Ordre de concaténation : depth, vec, local, pour
qu'un réseau sans local se prolonge en réseau avec local (colonnes de fusion ajoutées à la fin, à zéro).
L'export (train.sb3_policy.export_policy) écrit les clés extractor / pi / action, chargées par load_approach_actor.
"""

import torch
from torch import nn

from drone.features import SHAPES, VEC_DIM
from drone.nets import Actor, depth_cnn, fuse_mlp, load_state, local_cnn, out_size, vec_mlp

APPROACH_VEC_DIM = VEC_DIM + 3          # + position attendue (dz_rel, bearing, elev), voir train.approach.env


class ApproachNet(nn.Module):
    def __init__(self, vec_dim=APPROACH_VEC_DIM, use_local=False):
        super().__init__()
        self.use_local = use_local
        self.depth = depth_cnn()
        self.vec = vec_mlp(vec_dim)
        self.n_base = out_size(self.depth, SHAPES["depth"]) + 128
        n = self.n_base
        if use_local:
            self.local = local_cnn()
            n += out_size(self.local, SHAPES["local"])
        self.fuse = fuse_mlp(n)

    def forward(self, obs):
        parts = [self.depth(obs["depth"]), self.vec(obs["vec"])]
        if self.use_local:
            parts.append(self.local(obs["local"]))
        return self.fuse(torch.cat(parts, dim=1))


class ApproachActor(Actor):
    def __init__(self, vec_dim=APPROACH_VEC_DIM, use_local=False):
        super().__init__(ApproachNet(vec_dim, use_local))


def load_approach_actor(path):
    state = load_state(path)
    ext = state["extractor"]
    net = ApproachActor(ext["vec.0.weight"].shape[1], use_local=any(k.startswith("local.") for k in ext))
    return net.load_exported(state)
