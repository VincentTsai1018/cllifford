from typing import List, Tuple

def iou_1d(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    s1,e1 = a
    s2,e2 = b
    inter = max(0.0, min(e1,e2) - max(s1,s2))
    union = max(e1,e2) - min(s1,s2)
    return 0.0 if union <= 0 else inter / union

def segment_to_seconds(seg: List[int], clip_len_sec: float = 5.0) -> Tuple[float,float]:
    s, e = seg
    return (s * clip_len_sec, (e + 1) * clip_len_sec)

def best_gt_iou(pred_seg: List[int], gt_times: List[List[int]]) -> float:
    pred = segment_to_seconds(pred_seg)
    best = 0.0
    for gt in gt_times:
        gt_sec = segment_to_seconds(gt)
        best = max(best, iou_1d(pred, gt_sec))
    return best
