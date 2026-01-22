import os
from huggingface_hub import snapshot_download

def download_didemo(root_dir: str):
    """
    Download DiDeMo annotations + 3fps videos tar from:
    HuggingFace dataset: yeliudev/VideoMind-Dataset
    """
    os.makedirs(root_dir, exist_ok=True)

    # annotations
    snapshot_download(
        repo_id="yeliudev/VideoMind-Dataset",
        repo_type="dataset",
        local_dir=root_dir,
        allow_patterns=[
            "didemo/train_data.json",
            "didemo/val_data.json",
            "didemo/test_data.json",
            "didemo/durations.json",
        ],
    )

    # videos tar (recommended, smaller & convenient)
    snapshot_download(
        repo_id="yeliudev/VideoMind-Dataset",
        repo_type="dataset",
        local_dir=root_dir,
        allow_patterns=["didemo/videos_3fps_480_noaudio.tar.gz"],
    )

    print("✅ Downloaded DiDeMo into:", root_dir)
    print("Next: extract videos tar -> python scripts/extract_videos.py")

if __name__ == "__main__":
    download_didemo("./datasets/VideoMind-DiDeMo")
