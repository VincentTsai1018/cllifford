from dataclasses import dataclass

@dataclass
class Config:
    # dataset root (will contain didemo/...)
    root_dir: str = "./datasets/VideoMind-DiDeMo"
    split: str = "val"  # train/val/test

    # temporal selection
    T_candidate: int = 128
    K_select: int = 64
    nms_window: int = 1

    # encoder
    clip_model_id: str = "openai/clip-vit-large-patch14"
    device: str = "cuda"  # auto fallback in code
