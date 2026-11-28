"""Inférence d'un réseau acteur : dict d'observations numpy (sans batch) -> action brute (non bornée)."""

import torch


def init_torch():
    torch.set_num_threads(2)             # l'évaluation lance un processus par cœur


class Policy:
    def __init__(self, net):
        self.net = net

    def __call__(self, obs):
        with torch.no_grad():
            batch = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
            return self.net(batch)[0].numpy()
