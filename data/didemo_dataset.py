import json
import os
from dataclasses import dataclass
from typing import List

@dataclass
class DiDeMoSample:
    video_id: str
    query: str
    times: List[List[int]]

class DiDeMoDataset:
    def __init__(self, root_dir: str, split: str):
        didemo_dir = os.path.join(root_dir, "didemo")
        file_map = {"train":"train_data.json", "val":"val_data.json", "test":"test_data.json"}
        if split not in file_map:
            raise ValueError(f"split must be one of {list(file_map.keys())}")

        path = os.path.join(didemo_dir, file_map[split])
        with open(path, "r") as f:
            raw = json.load(f)

        self.samples: List[DiDeMoSample] = []
        for item in raw:
            video_id = item.get("video") or item.get("video_id") or item.get("vid")
            query = item.get("description") or item.get("query") or item.get("sentence")
            times = item.get("times") or item.get("timestamps") or []
            if video_id is None or query is None:
                continue
            self.samples.append(DiDeMoSample(str(video_id), str(query), times))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]
