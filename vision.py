"""CPU photo classification over a fixed vocabulary or a trained custom head."""
import io
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch

LABELS = ("cat", "dog", "bird", "horse", "cow", "elephant", "butterfly", "fish",
          "flower", "tree", "mountain", "beach", "waterfall", "car", "bus",
          "bicycle", "motorcycle", "airplane", "train", "boat", "building",
          "person", "food", "laptop", "chair")
MODEL_ID = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
INFERENCE_LOCK = Lock()


def read_photo(raw):
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as im:
            if im.width * im.height > 12000000:
                raise ValueError("Choose an image under 12 megapixels.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a readable JPEG, PNG or WebP photo.") from exc


@lru_cache(maxsize=1)
def encoder(quantized=False):
    os.environ.setdefault("USE_TF", "0")
    from transformers import CLIPModel, CLIPProcessor
    from huggingface_hub import snapshot_download
    path = os.getenv("VISION_MODEL_DIR") or snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    model = CLIPModel.from_pretrained(path, local_files_only=True).eval()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    if quantized and torch.backends.quantized.engine != "none":
        model.vision_model = torch.ao.quantization.quantize_dynamic(
            model.vision_model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
    return model, CLIPProcessor.from_pretrained(path, local_files_only=True)


@torch.inference_mode()
def embedding(image, quantized=False):
    model, processor = encoder(quantized)
    pixels = processor(images=image, return_tensors="pt").pixel_values
    return torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels))


@lru_cache(maxsize=1)
@torch.inference_mode()
def vocabulary():
    model, processor = encoder(True)
    inputs = processor(text=[f"a photo of a {name}" for name in LABELS], padding=True, return_tensors="pt")
    return torch.nn.functional.normalize(model.get_text_features(**inputs))


@lru_cache(maxsize=1)
def custom_head(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


@torch.inference_mode()
def classify(image):
    path = os.getenv("VISION_HEAD")
    vector = embedding(image, quantized=not path)
    if path:
        head = custom_head(path)
        labels = head["labels"]
        logits = torch.nn.functional.linear(vector, head["weight"], head["bias"])
    else:
        labels = LABELS
        logits = encoder(True)[0].logit_scale.exp() * (vector @ vocabulary().T)
    scores, indices = logits.softmax(-1)[0].topk(min(3, len(labels)))
    return [{"label": labels[i], "score": float(s)} for s, i in zip(scores, indices)]
