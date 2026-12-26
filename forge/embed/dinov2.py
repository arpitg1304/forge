"""Image-only DINOv2 encoders. Use pinned revisions and the final CLS vector."""

from __future__ import annotations

import numpy as np

from forge.core.exceptions import MissingDependencyError
from forge.embed.base import EmbeddingModel, l2_normalize, select_device
from forge.embed.registry import register_model
from forge.embed.siglip import _to_uint8_rgb

REVISIONS = {
    "dinov2-small": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    "dinov2-base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
}


class DinoModel(EmbeddingModel):
    def __init__(self, name: str, *, device: str = "auto"):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise MissingDependencyError(
                dependency="torch, transformers",
                feature="DINOv2 vision embeddings",
                install_hint="pip install forge-robotics[embed]",
            ) from exc
        self.name = name
        self.device = select_device(device)
        self._torch = torch
        repo = f"facebook/{name}"
        revision = REVISIONS[name]
        self._processor = AutoImageProcessor.from_pretrained(repo, revision=revision)
        self._model = (
            AutoModel.from_pretrained(repo, revision=revision, use_safetensors=True)
            .eval()
            .to(self.device)
        )

    @property
    def dim(self):
        return self._model.config.hidden_size

    @property
    def checkpoint_hash(self):
        return REVISIONS[self.name][:12]

    def embed_images(self, images):
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        from PIL import Image

        frames = [Image.fromarray(_to_uint8_rgb(im)) for im in images]
        inputs = self._processor(images=frames, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            vectors = self._model(**inputs).last_hidden_state[:, 0]
        return l2_normalize(vectors.float().cpu().numpy())


for _name in REVISIONS:
    register_model(_name, lambda name=_name, **kwargs: DinoModel(name, **kwargs))
