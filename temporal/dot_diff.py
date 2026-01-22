import torch
import numpy as np

def score_dot_diff(E: torch.Tensor):
    T = E.shape[0]
    score = torch.zeros(T, device=E.device)
    if T <= 1:
        return score
    cos = torch.sum(E[1:] * E[:-1], dim=-1).clamp(-1, 1)
    score[1:] = 1.0 - cos
    return score

def temporal_nms_select(scores: torch.Tensor, K: int, window: int = 1):
    T = scores.shape[0]
    scores_np = scores.detach().cpu().numpy()
    order = np.argsort(-scores_np)

    selected = []
    blocked = np.zeros(T, dtype=bool)

    for idx in order:
        if blocked[idx]:
            continue
        selected.append(idx)
        if len(selected) >= K:
            break
        left = max(0, idx - window)
        right = min(T, idx + window + 1)
        blocked[left:right] = True

    if len(selected) < K:
        for idx in order:
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= K:
                break

    return sorted(selected)
