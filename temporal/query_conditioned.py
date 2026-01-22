import torch
import numpy as np

def get_query_alpha(q_emb: torch.Tensor, p_change: torch.Tensor, p_static: torch.Tensor):
    """
    alpha in [0,1], higher => more "event/change" query
    alpha = sigmoid(<q, p_change> - <q, p_static>)
    """
    # all normalized, so dot is cosine
    d_change = torch.dot(q_emb, p_change)
    d_static = torch.dot(q_emb, p_static)
    alpha = torch.sigmoid(20.0 * (d_change - d_static))  # sharper gate
    return alpha

def temporal_features(E: torch.Tensor):
    """
    Compute temporal change / stability from consecutive frame embeddings.

    E: (T,D) normalized
    Return:
      cos_pair: (T-1,) <e_t, e_{t-1}>
      dot_change: (T-1,) 1 - cos
      wedge_change: (T-1,) sqrt(1 - cos^2)
    """
    cos_pair = torch.sum(E[1:] * E[:-1], dim=-1).clamp(-1, 1)
    dot_change = 1.0 - cos_pair
    wedge_change = torch.sqrt(torch.clamp(1.0 - cos_pair**2, min=0.0))
    return cos_pair, dot_change, wedge_change

def score_relevance_topk(E: torch.Tensor, q: torch.Tensor):
    """
    relevance-only score: sim(t)=<e_t,q>
    """
    sim = (E @ q).clamp(-1, 1)
    return sim

def score_query_conditioned(E: torch.Tensor, q: torch.Tensor, alpha: torch.Tensor, change_type: str = "wedge"):
    """
    Query-conditioned temporal score.

    alpha ~ 1 => event/change query
    alpha ~ 0 => static/state query

    stable(t) = cos(e_t, e_{t-1})  (high => stable)
    change(t) = dot_change or wedge_change

    gate by relevance so we don't pick irrelevant motion:
      sim_pair(t)=max(sim(t), sim(t-1))
      relu(sim_pair) keeps only positive relevance

    score(t) for t>=1:
      score = relu(sim_pair) * ( alpha*change + (1-alpha)*stable )
    """
    T = E.shape[0]
    score = torch.zeros(T, device=E.device)
    if T <= 1:
        return score

    sim = (E @ q).clamp(-1, 1)                     # (T,)
    sim_pair = torch.maximum(sim[1:], sim[:-1])    # (T-1,)
    sim_gate = torch.relu(sim_pair)                # (T-1,)

    cos_pair, dot_change, wedge_change = temporal_features(E)

    if change_type == "dot":
        change = dot_change
    elif change_type == "wedge":
        change = wedge_change
    else:
        raise ValueError("change_type must be 'dot' or 'wedge'")

    stable = cos_pair  # (T-1,), high means stable

    # mix: event query -> emphasize change, static query -> emphasize stable
    mixed = alpha * change + (1.0 - alpha) * stable

    score[1:] = sim_gate * mixed
    return score

def temporal_nms_select(scores: torch.Tensor, K: int, window: int = 1):
    """
    Top-K selection with temporal NMS to avoid picking neighbors repeatedly.
    """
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

    # backfill if too few
    if len(selected) < K:
        for idx in order:
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= K:
                break

    return sorted(selected)
