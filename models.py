"""Small CPU inference pipeline. No API key, fine-tuning, or external inference."""
import os
from pathlib import Path
from threading import Lock

BLIP_ID = "Salesforce/blip-image-captioning-base"
BLIP_REV = "82a37760796d32b1411fe092ab5d4e227313294b"
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

# English phrases for CLIP, Russian labels for the interface.
CATEGORIES = (
    ("a dog", "собака"),
    ("a cat", "кошка"),
    ("a sofa", "диван"),
    ("a chair", "стул"),
    ("a dining table", "стол"),
    ("a bed", "кровать"),
    ("a refrigerator", "холодильник"),
    ("a microwave oven", "микроволновка"),
    ("a television", "телевизор"),
    ("a laptop computer", "ноутбук"),
    ("a smartphone", "смартфон"),
    ("a bicycle", "велосипед"),
    ("a car", "машина"),
    ("a shoe", "обувь"),
    ("a backpack", "рюкзак"),
    ("a mug", "кружка"),
    ("a bottle", "бутылка"),
    ("a book", "книга"),
    ("a banana", "банан"),
    ("an apple", "яблоко"),
)


def _source(repo, revision, override):
    local = os.environ.get(override)
    if local:
        return str(Path(local).resolve()), {"local_files_only": True}
    return repo, {"revision": revision}


class VisionModels:
    def __init__(self):
        self._lock = Lock()
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor, CLIPModel, CLIPProcessor

        threads = int(os.environ.get("PHOTO_CPU_THREADS", min(4, os.cpu_count() or 1)))
        torch.set_num_threads(max(1, threads))
        blip, bk = _source(BLIP_ID, BLIP_REV, "PHOTO_BLIP_DIR")
        clip, ck = _source(CLIP_ID, CLIP_REV, "PHOTO_CLIP_DIR")
        self.blip_processor = BlipProcessor.from_pretrained(blip, use_fast=False, **bk)
        self.blip = BlipForConditionalGeneration.from_pretrained(blip, **bk).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(clip, use_fast=False, **ck)
        self.clip = CLIPModel.from_pretrained(clip, **ck).eval()
        self.torch = torch
        with torch.inference_mode():
            self.category_features = self._encode_text(
                [f"a photo of {phrase}" for phrase, _ in CATEGORIES]
            )
        self._loaded = True

    def warmup(self):
        with self._lock:
            self._load()

    def _encode_text(self, text):
        inputs = self.clip_processor(
            text=text, return_tensors="pt", padding=True, truncation=True, max_length=77,
        )
        return self.torch.nn.functional.normalize(self.clip.get_text_features(**inputs), dim=-1)

    def classify(self, image):
        with self._lock:
            self._load()
            with self.torch.inference_mode():
                blip_inputs = self.blip_processor(images=image, return_tensors="pt")
                generated = self.blip.generate(**blip_inputs, max_new_tokens=24)
                caption = self.blip_processor.decode(generated[0], skip_special_tokens=True).strip()

                clip_inputs = self.clip_processor(images=image, return_tensors="pt")
                image_features = self.torch.nn.functional.normalize(
                    self.clip.get_image_features(**clip_inputs), dim=-1,
                )
                image_scores = image_features @ self.category_features.T

                # Use BLIP as an additional signal, not as the main classifier.
                caption_scores = self._encode_text([caption]) @ self.category_features.T
                scores = 0.9 * image_scores + 0.1 * caption_scores
                return CATEGORIES[int(scores.argmax().item())][1]
