from sentence_transformers import CrossEncoder

from backend.app.reranking.interfaces import IReranker
from backend.app.retrieval.schemas import RetrievalResult


class CrossEncoderReranker(IReranker):
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cpu", batch_size: int = 32) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non empty string.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non empty string.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self._model_name = model_name.strip()
        self._device = device.strip()
        self._batch_size = batch_size

        try:
            self._model = CrossEncoder(self._model_name, device=self._device)
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize CrossEncoder model '{self._model_name}': {exc}") from exc

    @property
    def model_name(self) -> str:
        """Return the configured cross-encoder model name."""
        return self._model_name

    @property
    def batch_size(self) -> int:
        """Return the configured prediction batch size."""
        return self._batch_size

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score query-document pairs in their input order."""
        if not isinstance(pairs, list):
            raise TypeError("pairs must be a list of (query, document) tuples.")
        if not pairs:
            return []

        for index, pair in enumerate(pairs):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(f"pairs[{index}] must be a two-item tuple.")
            query, document = pair
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"pairs[{index}][0] must be a non-empty string.")
            if not isinstance(document, str) or not document.strip():
                raise ValueError(f"pairs[{index}][1] must be a non-empty string.")

        try:
            raw_scores = self._model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False)
            converted_scores = raw_scores.tolist() if hasattr(raw_scores, "tolist") else raw_scores
            scores = [float(score) for score in converted_scores]
        except Exception as exc:
            raise RuntimeError(f"Failed to score {len(pairs)} query-document pairs.") from exc

        if len(scores) != len(pairs):
            raise RuntimeError(
                f"Cross-encoder returned {len(scores)} scores for {len(pairs)} pairs."
            )
        return scores

    def rerank(self, query: str, results: list[RetrievalResult], top_k: int,) -> list[RetrievalResult]:
        """Assign cross-encoder scores, sort results, and return final top-K."""
        
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not results:
            return []

        pairs = [(query, result.content) for result in results]
        scores = self.score_pairs(pairs)
        scored_results = [
            result.model_copy(update={"score": score, "rerank_score": score})
            for result, score in zip(results, scores, strict=True)
        ]
        scored_results.sort(
            key=lambda result: result.rerank_score
            if result.rerank_score is not None
            else float("-inf"),
            reverse=True,
        )
        return scored_results[:top_k]
