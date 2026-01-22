import os
import numpy as np
import argparse
from tqdm import tqdm
import torch

from configs.default import Config
from data.didemo_dataset import DiDeMoDataset
from data.decode_video import read_frames_uniform
from encoders.clip_encoder import CLIPFrameEncoder
from eval.didemo_metrics import best_gt_iou
from temporal.uniform import select_uniform

def build_video_index(root_dir: str):
    didemo_dir = os.path.join(root_dir, "didemo")
    idx = {}
    for r, _, files in os.walk(didemo_dir):
        for f in files:
            if f.endswith(".mp4") or f.endswith(".webm"):
                stem = os.path.splitext(f)[0]
                idx[stem] = os.path.join(r, f)
    return idx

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

def pick_best_interval_by_query_sim(selected_idx, sim, T: int, num_seg: int = 6):
    seg_sum = np.zeros(num_seg, dtype=float)
    seg_cnt = np.zeros(num_seg, dtype=int)

    for t in selected_idx:
        if t < 0 or t >= T:
            continue
        seg = int(np.floor(num_seg * (t / max(1, T - 1))))
        seg = min(max(seg, 0), num_seg - 1)
        seg_sum[seg] += float(sim[t])
        seg_cnt[seg] += 1

    best_score = -1e18
    best_s, best_e = 0, 0

    for s in range(num_seg):
        run_sum = 0.0
        run_cnt = 0
        for e in range(s, num_seg):
            run_sum += seg_sum[e]
            run_cnt += seg_cnt[e]
            if run_cnt == 0:
                continue
            score = run_sum / run_cnt
            if score > best_score:
                best_score = score
                best_s, best_e = s, e
    return [best_s, best_e]

def make_prototypes(enc):
    # same ensemble you used
    change_prompts = [
        "a person starts doing an action",
        "a sudden movement happens",
        "someone begins to move",
        "an action begins",
        "a person changes what they are doing"
    ]
    static_prompts = [
        "a person stays still without moving",
        "nothing changes in the scene",
        "a person remains in the same position",
        "a static scene with no movement",
        "the person is sitting still"
    ]
    p_change = enc.encode_text(" ".join(change_prompts))
    p_static = enc.encode_text(" ".join(static_prompts))
    return p_change, p_static

def alpha_from_query(q, p_change, p_static, temp: float):
    d_change = torch.dot(q, p_change)
    d_static = torch.dot(q, p_static)
    return torch.sigmoid(temp * (d_change - d_static))

def compute_scores(E, q, alpha, change_type: str, stable_type: str, combine: str, beta: float):
    """
    E: (T,D), q:(D,)
    change_type: dot / wedge
    stable_type: cos / one_minus_change
    combine:
      - add:        sim + beta * bonus
      - mul:        relu(sim_pair) * bonus  (like你之前那種會傷relevance)
      - add_gated:  sim + beta*relu(sim_pair)*bonus (折衷)
    """
    T = E.shape[0]
    sim = (E @ q).clamp(-1, 1)  # (T,)

    if T <= 1:
        return sim

    cos_pair = torch.sum(E[1:] * E[:-1], dim=-1).clamp(-1, 1)  # (T-1,)
    dot_change = 1.0 - cos_pair
    wedge_change = torch.sqrt(torch.clamp(1.0 - cos_pair**2, min=0.0))

    if change_type == "dot":
        change = dot_change
    else:
        change = wedge_change

    if stable_type == "cos":
        stable = cos_pair
    else:
        stable = 1.0 - change  # "not changing" proxy

    bonus = alpha * change + (1.0 - alpha) * stable  # (T-1,)

    sim_pair = torch.maximum(sim[1:], sim[:-1])
    gate = torch.relu(sim_pair)

    if combine == "add":
        scores = sim.clone()
        scores[1:] = scores[1:] + beta * bonus
        return scores

    if combine == "add_gated":
        scores = sim.clone()
        scores[1:] = scores[1:] + beta * gate * bonus
        return scores

    # mul (最容易變爛，但偶爾對event query有效)
    scores = torch.zeros_like(sim)
    scores[1:] = gate * bonus
    return scores

def eval_one(max_samples: int, K_select: int, T_candidate: int,
             temp: float, beta: float,
             change_type: str, stable_type: str, combine: str,
             nms_window: int,
             seed: int = 0):

    cfg = Config()
    cfg.T_candidate = T_candidate
    cfg.K_select = K_select

    ds = DiDeMoDataset(cfg.root_dir, cfg.split)
    enc = CLIPFrameEncoder(cfg.clip_model_id, cfg.device)
    vid_index = build_video_index(cfg.root_dir)

    p_change, p_static = make_prototypes(enc)

    rng = np.random.default_rng(seed)
    idxs = np.arange(len(ds))
    rng.shuffle(idxs)
    idxs = idxs[:max_samples]

    ious = []
    used = 0

    for ii in tqdm(idxs, desc=f"{combine}|{change_type}|{stable_type}|T{temp}|b{beta}|w{nms_window}", leave=False):
        sample = ds[int(ii)]
        key = os.path.splitext(sample.video_id)[0]
        video_path = vid_index.get(key, None)
        if video_path is None:
            continue

        frames, _ = read_frames_uniform(video_path, cfg.T_candidate)
        q = enc.encode_text(sample.query)
        E = enc.encode_image(frames)
        T = E.shape[0]
        K = min(cfg.K_select, T)

        sim_np = (E @ q).detach().cpu().numpy()

        # baseline relevance selection
        if combine == "baseline_relevance":
            scores = (E @ q).clamp(-1, 1)
            sel = temporal_nms_select(scores, K, window=nms_window)
        elif combine == "baseline_uniform":
            sel = select_uniform(T, K)
        else:
            alpha = alpha_from_query(q, p_change, p_static, temp=temp)
            scores = compute_scores(E, q, alpha, change_type, stable_type, combine, beta)
            sel = temporal_nms_select(scores, K, window=nms_window)

        pred_seg = pick_best_interval_by_query_sim(sel, sim_np, T, num_seg=6)
        iou = best_gt_iou(pred_seg, sample.times)
        ious.append(iou)
        used += 1

    return float(np.mean(ious)) if used else 0.0, used

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_samples", type=int, default=100)
    ap.add_argument("--K_select", type=int, default=64)
    ap.add_argument("--T_candidate", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # sweep space
    temps = [20.0, 30.0]
    betas = [0.1, 0.4, 0.8]
    change_types = ["dot", "wedge"]
    stable_types = ["cos", "one_minus_change"]
    combines = ["add", "add_gated", "mul"]
    windows = [1, 2]

    # baselines
    for base in ["baseline_uniform", "baseline_relevance"]:
        miou, n = eval_one(args.max_samples, args.K_select, args.T_candidate,
                          temp=20.0, beta=0.2,
                          change_type="wedge", stable_type="cos",
                          combine=base, nms_window=2, seed=args.seed)
        print(f"{base:18s} mean_iou={miou:.4f} n={n}")

    best = (-1, None)
    results = []

    for combine in combines:
        for change_type in change_types:
            for stable_type in stable_types:
                for temp in temps:
                    for beta in betas:
                        for w in windows:
                            miou, n = eval_one(args.max_samples, args.K_select, args.T_candidate,
                                               temp=temp, beta=beta,
                                               change_type=change_type, stable_type=stable_type,
                                               combine=combine, nms_window=w, seed=args.seed)
                            results.append((miou, n, combine, change_type, stable_type, temp, beta, w))
                            if miou > best[0] and n > 0:
                                best = (miou, (combine, change_type, stable_type, temp, beta, w))
    results.sort(reverse=True, key=lambda x: x[0])
    print("\nTop 10 configs:")
    for r in results[:10]:
        miou, n, combine, change_type, stable_type, temp, beta, w = r
        print(f"mean_iou={miou:.4f} n={n} | {combine:9s} {change_type:5s} {stable_type:15s} T={temp:<4} beta={beta:<4} win={w}")

    print("\nBest:", best)
