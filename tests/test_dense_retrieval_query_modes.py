"""
Tests the query_mode="text" vs query_mode="image" logic in
retrieval/dense_embedding.py, plus HybridRRFRetriever's updated
query_text/query_image interface -- using a fake SigLIP model/processor so no
real weights are needed, just real torch tensor math.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
import torch

from retrieval.base import RetrievedDoc
from retrieval.dense_embedding import SiglipDenseRetriever
from retrieval.hybrid_rrf import HybridRRFRetriever
from retrieval.sparse_bm25 import BM25Retriever


class FakeBatchFeature(dict):
    """Real HF processors return a BatchFeature/BatchEncoding supporting
    .to(device, dtype=...) -- mimic that here since our earlier plain-dict
    fake didn't support it and the actual code (correctly) calls .to()."""

    def to(self, *_args, **_kwargs):
        return self


class FakeProcessor:
    """Stands in for SigLIP's AutoProcessor. Encodes each distinct string/
    image (by identity) into a small fixed lookup so we can control exactly
    what embedding comes out the other end."""

    def __call__(self, images=None, text=None, return_tensors="pt", padding=False):
        if images is not None:
            return FakeBatchFeature({"pixel_values": torch.zeros(len(images), 3, 4, 4)})
        return FakeBatchFeature({"input_ids": torch.zeros(len(text), 4, dtype=torch.long)})


def _make_fake_model(image_embedding_map: dict, text_embedding_map: dict):
    """image_embedding_map / text_embedding_map: identity-keyed dicts mapping
    a PIL Image object or string to its fake embedding vector (as a list)."""

    class FakeModel:
        dtype = torch.float32

        def to(self, *_a, **_kw):
            return self

        def eval(self):
            return self

        def get_image_features(self, pixel_values=None, **_kw):
            # We can't recover which image each pixel_values row came from
            # generically, so tests below use one-image-at-a-time calls and
            # rely on a mutable "next" pointer set by the test.
            return torch.tensor([FakeModel._next_image_embedding], dtype=torch.float32)

        def get_text_features(self, input_ids=None, **_kw):
            return torch.tensor([FakeModel._next_text_embedding], dtype=torch.float32)

    return FakeModel


def _build_retriever_with_fixed_embeddings(doc_ids, doc_image_embeddings, query_mode):
    """Builds a SiglipDenseRetriever without calling __init__ (avoids loading
    real weights), then manually installs a fake model whose get_image_features
    always returns whatever FakeModel._next_image_embedding is set to at call time."""
    retriever = SiglipDenseRetriever.__new__(SiglipDenseRetriever)
    retriever.device = "cpu"
    retriever.embed_batch_size = 32
    retriever.query_mode = query_mode
    retriever.doc_ids = doc_ids
    retriever.processor = FakeProcessor()

    FakeModelClass = _make_fake_model({}, {})
    retriever.model = FakeModelClass()

    # Directly install a normalized index (skip build_index/_embed_images,
    # since we want full control over exactly what's in the index for the test).
    index = np.array(doc_image_embeddings, dtype="float32")
    index = index / np.linalg.norm(index, axis=1, keepdims=True)
    retriever.index = index
    return retriever, FakeModelClass


def test_dense_retriever_text_mode_uses_query_text():
    doc_ids = ["a", "b", "c"]
    # doc "b" embedding is closest to what we'll set as the fake text embedding
    doc_embeddings = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    retriever, FakeModelClass = _build_retriever_with_fixed_embeddings(doc_ids, doc_embeddings, query_mode="text")

    FakeModelClass._next_text_embedding = [0.0, 1.0]  # should match doc "b"
    results = retriever.retrieve(query_text="some question", query_image=None, top_k=1)
    assert results[0].doc_id == "b"


def test_dense_retriever_image_mode_uses_query_image_not_text():
    doc_ids = ["a", "b", "c"]
    doc_embeddings = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    retriever, FakeModelClass = _build_retriever_with_fixed_embeddings(doc_ids, doc_embeddings, query_mode="image")

    # Set text embedding to something that WOULD match "a" if used (it shouldn't be)
    FakeModelClass._next_text_embedding = [1.0, 0.0]
    # Set image embedding to match "c" -- this is the one that should actually be used
    FakeModelClass._next_image_embedding = [-1.0, 0.0]

    fake_query_image = object()  # identity is all that matters for this fake
    results = retriever.retrieve(query_text="irrelevant text", query_image=fake_query_image, top_k=1)
    assert results[0].doc_id == "c", "image_mode must use the image embedding, not the text embedding"


def test_dense_retriever_image_mode_requires_query_image():
    retriever, _ = _build_retriever_with_fixed_embeddings(["a"], [[1.0, 0.0]], query_mode="image")
    with pytest.raises(ValueError, match="query_image"):
        retriever.retrieve(query_text="text only", query_image=None, top_k=1)


def test_dense_retriever_text_mode_requires_query_text():
    retriever, _ = _build_retriever_with_fixed_embeddings(["a"], [[1.0, 0.0]], query_mode="text")
    with pytest.raises(ValueError, match="query_text"):
        retriever.retrieve(query_text=None, query_image=object(), top_k=1)


def test_invalid_query_mode_rejected_at_construction():
    with pytest.raises(ValueError, match="query_mode"):
        SiglipDenseRetriever.__new__(SiglipDenseRetriever).__init__(query_mode="not_a_real_mode")


def test_hybrid_retriever_passes_query_image_through_to_dense_arm():
    """Confirms HybridRRFRetriever's updated interface correctly forwards
    query_image to the dense arm while sparse still only sees query_text."""
    doc_ids = ["a", "b"]
    doc_texts = ["a caption about cats", "a caption about dogs"]
    sparse = BM25Retriever(doc_ids, doc_texts)

    dense, FakeModelClass = _build_retriever_with_fixed_embeddings(
        doc_ids, [[1.0, 0.0], [0.0, 1.0]], query_mode="image"
    )
    FakeModelClass._next_image_embedding = [0.0, 1.0]  # matches "b"

    hybrid = HybridRRFRetriever(sparse, dense, rrf_k=60)
    results = hybrid.retrieve(query_text="cats", query_image=object(), top_k=2, arm_top_k=2)

    # "a" wins on sparse (lexical "cats" match), "b" wins on dense (fake image
    # embedding match) -- both should appear, confirming both arms actually ran.
    result_ids = {r.doc_id for r in results}
    assert result_ids == {"a", "b"}
