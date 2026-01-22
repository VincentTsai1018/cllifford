import av
import numpy as np

def uniform_indices(total: int, n: int):
    if total <= n:
        return np.arange(total)
    return np.linspace(0, total - 1, n).astype(int)

def read_frames_uniform(video_path: str, n_frames: int):
    """
    return:
      frames: (T,H,W,3) RGB uint8
      sampled_idx: (T,) original frame idx in decoded stream
    """
    container = av.open(video_path)
    stream = container.streams.video[0]
    total = stream.frames if stream.frames and stream.frames > 0 else None

    # if unknown total frames, decode all (OK for ~25-30s @3fps)
    if total is None:
        all_frames = []
        for frame in container.decode(video=0):
            all_frames.append(frame.to_ndarray(format="rgb24"))
        all_frames = np.stack(all_frames)
        idx = uniform_indices(all_frames.shape[0], n_frames)
        return all_frames[idx], idx

    idx = uniform_indices(total, n_frames)
    want = set(idx.tolist())
    last = idx[-1]

    frames = []
    container.seek(0)
    for i, frame in enumerate(container.decode(video=0)):
        if i > last:
            break
        if i in want:
            frames.append(frame.to_ndarray(format="rgb24"))

    frames = np.stack(frames)
    return frames, idx
