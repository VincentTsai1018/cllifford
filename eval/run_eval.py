import os
import numpy as np
from tqdm import tqdm

from configs.default import Config
from data.didemo_dataset import DiDeMoDataset
from data.decode_video import read_frames_uniform
from encoders.clip_encoder import CLIPFrameEncoder

from temporal.uniform import select_uniform
from eval.didemo_metrics import best_gt_iou

from temporal.query_conditioned import (
    get_query_alpha,
    score_relevance_topk,
    score_query_conditioned,
    temporal_nms_select,
)

def build_video_index(root_dir: str):
    didemo_dir = os.path.join(root_dir, "didemo")
    idx = {}
    for r, _, files in os.walk(didemo_dir):
        for f in files:
            if f.endswith(".mp4") or f.endswith(".webm"):
                stem = os.path.splitext(f)[0]
                idx[stem] = os.path.join(r, f)
    return idx

def pick_best_interval_by_query_sim(selected_idx, sim, T: int, num_seg: int = 6):
    """
    Build segment-level sums/cnts from selected frames and brute-force best [s,e].
    Return: [best_s, best_e]
    """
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

def run(method: str, max_samples: int = 30):
    cfg = Config()
    ds = DiDeMoDataset(cfg.root_dir, cfg.split)
    enc = CLIPFrameEncoder(cfg.clip_model_id, cfg.device)
    vid_index = build_video_index(cfg.root_dir)

    # Query intent prototypes (CLIP text)
    # change/event prototype vs static/state prototype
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

    ious = []
    used = 0

    for i in tqdm(range(min(len(ds), max_samples)), desc=f"eval:{method}"):
        sample = ds[i]
        key = os.path.splitext(sample.video_id)[0]
        video_path = vid_index.get(key, None)
        if video_path is None:
            continue

        frames, _ = read_frames_uniform(video_path, cfg.T_candidate)

        # encode query & frames
        q = enc.encode_text(sample.query)          # (D,)
        E = enc.encode_image(frames)               # (T,D)
        T = E.shape[0]
        K = min(cfg.K_select, T)

        # frame-query similarity curve
        sim = (E @ q).detach().cpu().numpy()       # (T,)

        if method == "uniform":
            sel = select_uniform(T, K)

        elif method == "relevance":
            # pick frames with highest sim(t)
            scores = score_relevance_topk(E, q)
            sel = temporal_nms_select(scores, K, window=cfg.nms_window)

        elif method == "dot_qc":
            # query-conditioned: mix(stable vs change) + relevance gating
            alpha = get_query_alpha(q, p_change, p_static)
            scores = score_query_conditioned(E, q, alpha, change_type="dot")
            sel = temporal_nms_select(scores, K, window=cfg.nms_window)

        elif method == "wedge_qc":
            alpha = get_query_alpha(q, p_change, p_static)
            scores = score_query_conditioned(E, q, alpha, change_type="wedge")
            sel = temporal_nms_select(scores, K, window=cfg.nms_window)

        else:
            raise ValueError("unknown method")

        pred_seg = pick_best_interval_by_query_sim(sel, sim, T, num_seg=6)
        iou = best_gt_iou(pred_seg, sample.times)

        ious.append(iou)
        used += 1

    mean_iou = float(np.mean(ious)) if len(ious) > 0 else 0.0
    return {"method": method, "mean_iou": mean_iou, "n": used}

if __name__ == "__main__":
    methods = ["uniform", "relevance", "dot_qc", "wedge_qc"]
    for m in methods:
        print(run(m, max_samples=30))
