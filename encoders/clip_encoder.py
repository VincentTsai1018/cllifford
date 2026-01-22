import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

class CLIPFrameEncoder:
    def __init__(self, model_id: str, device: str = "cuda"):
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def encode_image(self, frames_rgb_np):
        """
        frames_rgb_np: (T,H,W,3) uint8
        return: (T,D) normalized
        """
        images = [Image.fromarray(frames_rgb_np[i]) for i in range(frames_rgb_np.shape[0])]
        inputs = self.proc(images=images, return_tensors="pt", padding=True).to(self.device)
        feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    @torch.no_grad()
    def encode_text(self, text: str):
        """
        text: str
        return: (D,) normalized
        """
        inputs = self.proc(text=[text], return_tensors="pt", padding=True).to(self.device)
        feats = self.model.get_text_features(**inputs)  # (1,D)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0]
