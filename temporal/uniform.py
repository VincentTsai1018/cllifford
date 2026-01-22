import numpy as np

def select_uniform(T: int, K: int):
    if K >= T:
        return list(range(T))
    return np.linspace(0, T - 1, K).astype(int).tolist()
