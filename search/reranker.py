"""Lazy BGE reranker pinned to the search GPU."""
import gc
from typing import List, Dict, Any, Optional

try:
    import torch
except Exception:
    torch = None

from search.device_detector import configured_devices, release_cuda


class CrossEncoderReranker:
    MODEL_NAME = "BAAI/bge-reranker-v2-m3"

    def __init__(self, device: Optional[str] = None, autoload: bool = False):
        self.device = device or configured_devices()["search"]
        self.model = None
        self.tokenizer = None
        if autoload:
            self.load_model()

    def load_model(self):
        if self.model is not None:
            return self
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForSequenceClassification,
            )
            print(f"[Reranker] Loading BGE reranker on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            kwargs = {"low_cpu_mem_usage": True}
            if torch is not None and self.device.startswith("cuda"):
                kwargs["torch_dtype"] = torch.float16
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.MODEL_NAME,
                **kwargs,
            ).to(self.device)
            self.model.eval()
            print("[Reranker]  Loaded")
        except Exception as exc:
            print(f"[Reranker] Retrieval-score fallback: {exc}")
            self.model = None
        return self

    def release_model(self):
        for name in ("model", "tokenizer"):
            obj = getattr(self, name, None)
            if obj is not None:
                try:
                    del obj
                except Exception:
                    pass
            setattr(self, name, None)
        gc.collect()
        release_cuda(self.device)
        print(f"[Reranker]  Released from {self.device}")

    @staticmethod
    def _text(candidate):
        payload = candidate.get("payload", {}) or {}
        parts = [
            payload.get("transcript", ""),
            payload.get("ocr_text", ""),
        ]
        return "\n".join(part for part in parts if part).strip()

    @staticmethod
    def _visual_scores(candidates: List[Dict[str, Any]]) -> List[float]:
        raw = [
            max(
                0.0,
                float(candidate.get("fine_visual_score", 0.0)),
                float((candidate.get("per_modality_scores") or {}).get("visual", 0.0)),
            )
            for candidate in candidates
        ]
        positive = [score for score in raw if score > 0.0]
        if not positive:
            return [0.0 for _ in raw]
        low, high = min(positive), max(positive)
        span = high - low
        normalized = []
        for score in raw:
            if score <= 0.0:
                normalized.append(0.0)
            elif span <= 1e-6:
                normalized.append(min(1.0, max(score, 0.75)))
            else:
                normalized.append(min(1.0, 0.35 + 0.65 * ((score - low) / span)))
        return normalized

    @staticmethod
    def _blend_cross_score(
        text: str,
        model_score: float,
        lexical_score: float,
        visual_score: float,
        retrieval_similarity: float,
        plan: Any = None,
    ) -> float:
        text_score = min(1.0, 0.80 * model_score + 0.20 * lexical_score) if text.strip() else 0.0
        if plan is None:
            return max(text_score, 0.75 * visual_score) if not text.strip() else text_score

        modalities = getattr(plan, "modalities", None) or []
        weights = getattr(plan, "modality_weights", None) or {}
        if "visual" not in modalities:
            return text_score

        visual_weight = float(weights.get("visual", 0.0))
        if "speech" not in modalities and "ocr" not in modalities:
            visual_weight = 1.0
        elif visual_weight <= 0.0:
            visual_weight = 1.0 / max(len(modalities), 1)

        if not text.strip():
            return max(visual_score, min(1.0, float(retrieval_similarity)))

        blended = (1.0 - 0.50 * visual_weight) * text_score + 0.50 * visual_weight * visual_score
        return min(1.0, max(text_score, blended))

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 30,
        plan: Any = None,
    ):
        if not candidates:
            return candidates
        self.load_model()

        selected = candidates[:top_k]
        visual_scores = self._visual_scores(selected)

        if self.model is None or self.tokenizer is None:
            for candidate, visual_score in zip(candidates, self._visual_scores(candidates)):
                retrieval_sim = max(
                    0.0,
                    min(float(candidate.get("retrieval_similarity", 0.0)), 1.0),
                )
                candidate["cross_score"] = max(retrieval_sim, 0.75 * visual_score) if plan and "visual" in (getattr(plan, "modalities", None) or []) else retrieval_sim
            return sorted(
                candidates,
                key=lambda item: item["cross_score"],
                reverse=True,
            )

        texts = [self._text(candidate) for candidate in selected]
        pairs = [[query, text] for text in texts]
        inputs = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits
        if logits.ndim == 2 and logits.shape[-1] > 1:
            scores = torch.softmax(logits.float(), dim=-1)[:, -1]
        else:
            scores = torch.sigmoid(logits.float().reshape(-1))

        for candidate, score, text, visual_score in zip(
            selected,
            scores.detach().cpu().tolist(),
            texts,
            visual_scores,
        ):
            model_score = float(score) if text.strip() else 0.0
            lexical_score = float(
                candidate.get("ocr_lexical_score", 0.0)
            )
            candidate["cross_model_score"] = model_score
            candidate["cross_score"] = self._blend_cross_score(
                text=text,
                model_score=model_score,
                lexical_score=lexical_score,
                visual_score=visual_score,
                retrieval_similarity=float(candidate.get("retrieval_similarity", 0.0)),
                plan=plan,
            )
        for candidate in candidates[top_k:]:
            candidate["cross_score"] = 0.0
        return sorted(
            candidates,
            key=lambda item: item.get("cross_score", 0.0),
            reverse=True,
        )
