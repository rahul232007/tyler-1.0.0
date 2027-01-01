"""Centralized dense embedding service with lazy CPU-compatible loading."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Iterable

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class DenseEmbeddingService:
    _model = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.model_name = settings.embedding_model
        self.device = settings.embedding_device
        self.dimension = settings.embedding_dimension
        self.enabled = settings.embedding_enabled

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
                return self._model
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Dense embedding model unavailable; TF fallback remains active: %s",
                    type(exc).__name__,
                )
                return None

    def preprocess_query(self, text: str) -> str:
        cleaned = " ".join((text or "").split()).strip()
        return f"Represent this sentence for searching relevant passages: {cleaned}"

    def preprocess_document(self, text: str) -> str:
        cleaned = " ".join((text or "").split()).strip()
        return f"passage: {cleaned}"

    def _encode_sync(
        self,
        texts: list[str],
        *,
        query: bool,
        batch_size: int,
    ) -> list[list[float]] | None:
        model = self._get_model()
        if model is None or not self.enabled:
            return None
        try:
            prepared = [
                self.preprocess_query(text) if query else self.preprocess_document(text)
                for text in texts
            ]
            arrays = model.encode(
                prepared,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = np.asarray(arrays, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
                logger.warning(
                    "Dense embedding dimension mismatch: expected %d, got %s",
                    self.dimension,
                    vectors.shape,
                )
                return None
            return [vector.tolist() for vector in vectors]
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Dense embedding generation failed; TF fallback remains active: %s",
                type(exc).__name__,
            )
            return None

    async def embed_batch(
        self,
        texts: Iterable[str],
        *,
        query: bool = False,
        batch_size: int = 16,
    ) -> list[list[float]] | None:
        prepared_texts = [text for text in texts if text and text.strip()]
        if not prepared_texts:
            return []
        return await asyncio.to_thread(
            self._encode_sync,
            prepared_texts,
            query=query,
            batch_size=max(1, min(batch_size, 64)),
        )

    async def embed_one(
        self,
        text: str,
        *,
        query: bool = False,
    ) -> list[float] | None:
        vectors = await self.embed_batch([text], query=query)
        return vectors[0] if vectors else None


dense_embedding_service = DenseEmbeddingService()
