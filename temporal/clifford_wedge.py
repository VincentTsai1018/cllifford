import torch
import numpy as np

def score_wedge_proxy(E: torch.Tensor):
    """
    Clifford/GA-inspired wedge magnitude proxy:
      wedge = sqrt(1 - cos^2)
    """
    T = E.shape[0]
    score = torch.zeros(T, device=E.device)
    if T <= 1:
        return score

    cos = torch.sum(E[1:] * E[:-1], dim=-1).clamp(-1, 1)
    wedge = torch.sqrt(torch.clamp(1.0 - cos**2, min=0.0))

    # curvature (2nd diff) helps event boundaries
    if wedge.shape[0] >= 2:
        curv = torch.abs(wedge[1:] - wedge[:-1])
        curv = torch.cat([torch.zeros(1, device=E.device), curv])
    else:
        curv = wedge.clone()

    score[1:] = 0.7 * wedge + 0.3 * curv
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
