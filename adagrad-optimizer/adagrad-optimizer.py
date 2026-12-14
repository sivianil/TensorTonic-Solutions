import numpy as np

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    new_w, new_G = [], [] 
    for i, acc in enumerate(G):
        G_i = G[i] + g[i] ** 2
        new_G.append(G_i)
        lr_i = lr / (G_i + eps) ** 0.5

        w_i = w[i] - lr_i * g[i]
        new_w.append(w_i)

    return {"new_w": new_w, "new_G": new_G}
    