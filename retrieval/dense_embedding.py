"""
Dense retrieval via SigLIP embeddings + a flat cosine-similarity index.

QUERY MODE MATTERS A LOT HERE. Two modes are supported:

  - query_mode="text" (the original implementation): embeds the QUESTION TEXT
    and matches against image embeddings. On MRAG-Bench this performs badly
    (recall ~0.01-0.02) because MRAG-Bench questions are deliberately generic
    ("Can you identify this animal?") and never describe the image's specific
    content -- there's nothing discriminative for a text embedding to match
    against corpus images on.

  - query_mode="image" (the corrected approach): embeds the QUERY IMAGE
    itself (the ambiguous/transformed photo MRAG-Bench gives you per
    question) and matches against corpus image embeddings -- i.e. genuine
    image-to-image visual similarity search. This is the standard approach
    for this kind of benchmark and what MRAG-Bench's own design assumes.

Both modes are kept (rather than just replacing text-mode) so you can report
"naive text-query retrieval measurably hurts accuracy" as one finding and
"corrected image-query retrieval does X" as a second, comparable finding --
see configs/retrieval/dense.yaml (text, unchanged) vs.
configs/retrieval/dense_image.yaml (image, new).
"""
from __future__ import annotations

import numpy as np
import torch

from retrieval.base import RetrievedDoc


def _extract_features(output):
    """SigLIP's get_image_features/get_text_features return a raw tensor in
    older `transformers` versions, but a BaseModelOutputWithPooling object in
    newer ones -- handle both so this doesn't silently break on a version bump."""
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    return output


class SiglipDenseRetriever:
    def __init__(
        self,
        hf_id: str = "google/siglip-so400m-patch14-384",
        device: str = "cuda",
        embed_batch_size: int = 32,
        dtype: str = "float16",
        query_mode: str = "text",
    ):
        from transformers import AutoModel, AutoProcessor

        if query_mode not in ("text", "image"):
            raise ValueError(f"query_mode must be 'text' or 'image', got {query_mode!r}")

        self.device = device if torch.cuda.is_available() else "cpu"
        torch_dtype = getattr(torch, dtype)
        self.model = AutoModel.from_pretrained(hf_id, dtype=torch_dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(hf_id)
        self.embed_batch_size = embed_batch_size
        self.query_mode = query_mode
        self.index: np.ndarray | None = None  # [N, D], L2-normalized
        self.doc_ids: list[str] = []

    @torch.no_grad()
    def _embed_images(self, images: list) -> np.ndarray:
        """Shared batched image-encoding path, used both to build the corpus
        index and (in query_mode="image") to embed the query image itself."""
        all_feats = []
        for start in range(0, len(images), self.embed_batch_size):
            batch = images[start : start + self.embed_batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device, dtype=self.model.dtype)
            feats = _extract_features(self.model.get_image_features(**inputs))
            feats = torch.nn.functional.normalize(feats, dim=-1)
            all_feats.append(feats.float().cpu().numpy())
            del inputs, feats
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return np.concatenate(all_feats, axis=0).astype("float32")

    @torch.no_grad()
    def _embed_text(self, query_text: str) -> np.ndarray:
        inputs = self.processor(text=[query_text], return_tensors="pt", padding=True).to(self.device)
        text_feat = _extract_features(self.model.get_text_features(**inputs))
        text_feat = torch.nn.functional.normalize(text_feat, dim=-1).float().cpu().numpy().astype("float32")
        return text_feat[0]

    def build_index(self, doc_ids: list[str], images: list) -> None:
        """images: list of PIL.Image, aligned 1:1 with doc_ids. Always
        image-embedded regardless of query_mode -- the CORPUS is always
        images; only the QUERY side changes between modes."""
        self.doc_ids = doc_ids
        self.index = self._embed_images(images)

    def retrieve(self, query_text: str | None = None, query_image=None, top_k: int = 5) -> list[RetrievedDoc]:
        """Unified entry point for both modes -- callers (run_experiment.py,
        HybridRRFRetriever) don't need to know which mode this instance was
        built with; just pass both query_text and query_image and this picks
        the one it actually needs based on self.query_mode."""
        if self.index is None:
            raise RuntimeError("Call build_index() before retrieve().")

        if self.query_mode == "text":
            if query_text is None:
                raise ValueError("query_mode='text' requires query_text")
            query_feat = self._embed_text(query_text)
        else:
            if query_image is None:
                raise ValueError("query_mode='image' requires query_image")
            query_feat = self._embed_images([query_image])[0]

        sims = self.index @ query_feat  # [N], cosine similarity since both sides normalized
        ranked_idx = np.argsort(-sims)[:top_k]
        return [
            RetrievedDoc(doc_id=self.doc_ids[i], score=float(sims[i]), rank=rank + 1)
            for rank, i in enumerate(ranked_idx)
        ]
