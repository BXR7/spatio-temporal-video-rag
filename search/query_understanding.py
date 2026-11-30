import ast, gc, json, os, re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
try:
    import torch
except Exception:
    torch = None
from search.device_detector import configured_devices, release_cuda
from search.text_utils import normalize_multilingual_text

VALID_MODALITIES = {"visual", "speech", "ocr"}

@dataclass
class QueryIntent:
    original_query: str
    intent: str = "content_search"
    entities: List[str] = field(default_factory=list)
    temporal_selector: str = "any"
    temporal_relation: str = "none"
    visual_query: str = ""
    speech_query: str = ""
    ocr_query: str = ""
    primary_modality: str = "visual"
    relation_left_modality: str = "visual"
    relation_right_modality: str = "speech"
    needs_visual: bool = True
    needs_speech: bool = True
    needs_ocr: bool = False
    requires_spatial_grounding: bool = True
    modality_weights: Dict[str, float] = field(default_factory=dict)
    expanded_queries: List[str] = field(default_factory=list)

class FastQueryUnderstander:
    MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

    def __init__(self, device: Optional[str] = None, autoload: bool = False, use_llm: Optional[bool] = None):
        self.device = device or configured_devices()["search"]
        self.use_llm = bool(use_llm) if use_llm is not None else os.environ.get("VIDEO_RAG_USE_LLM_PLANNER", "1") == "1"
        self.model = None
        self.tokenizer = None
        if autoload and self.use_llm:
            self.load_model()

    def load_model(self):
        if not self.use_llm or self.model is not None or torch is None or not self.device.startswith("cuda"):
            return self
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                      bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.MODEL_NAME, quantization_config=q, device_map={"": self.device},
                low_cpu_mem_usage=True).eval()
        except Exception as exc:
            print(f"[QueryUnderstander] deterministic fallback: {exc}")
            self.model = None
        return self

    def release_model(self):
        for name in ("model", "tokenizer"):
            obj = getattr(self, name, None)
            if obj is not None:
                try: del obj
                except Exception: pass
            setattr(self, name, None)
        gc.collect()
        release_cuda(self.device)

    @staticmethod
    def _validate_relation(value) -> str:
        rel = str(value or "none").strip().casefold()
        return rel if rel in {"while", "before", "after", "none"} else "none"

    @staticmethod
    def _validate_selector(value) -> str:
        sel = str(value or "any").strip().casefold()
        return sel if sel in {"first", "last", "any"} else "any"

    @staticmethod
    def _modality(value, default):
        text = str(value or "").strip().casefold()
        if text in VALID_MODALITIES:
            return text
        if "speech" in text:
            return "speech"
        if "ocr" in text:
            return "ocr"
        if "visual" in text:
            return "visual"
        return default

    @staticmethod
    def _weights(raw, active):
        vals = {}
        for m in active:
            try: vals[m] = max(float((raw or {}).get(m, 0)), 0)
            except Exception: vals[m] = 0
        if sum(vals.values()) <= 0: vals = {m: 1 for m in active}
        total = sum(vals.values())
        return {k: v / total for k, v in vals.items()}

    def analyze(self, query):
        query = str(query).strip()
        deterministic = self._fallback(query)
        if not self.use_llm:
            print("[QueryUnderstander] deterministic strict parser")
            return deterministic
        self.load_model()
        if self.model is None: return deterministic
        try:
            data = self._llm(query)
            return self._repair_llm(query, data, deterministic)
        except Exception as exc:
            print(f"[QueryUnderstander] invalid LLM output, fallback: {exc}")
            return deterministic

    @staticmethod
    def _extract_balanced_objects(text: str) -> List[str]:
        objects = []
        n = len(text)
        for start in range(n):
            if text[start] != "{":
                continue
            depth = 0
            in_str = False
            quote_char = ""
            escaped = False
            for idx in range(start, n):
                ch = text[idx]
                if in_str:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == quote_char:
                        in_str = False
                else:
                    if ch in ('"', "'"):
                        in_str = True
                        quote_char = ch
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            objects.append(text[start:idx + 1])
                            break
        return objects

    @classmethod
    def _parse_llm_json(cls, text: str) -> Dict[str, Any]:
        cleaned = re.sub(r"```(?:json)?", "", str(text or "")).replace("```", "")
        cleaned = (
            cleaned.replace("\uff0c", ",")
            .replace("\u3001", ",")
            .replace("\uff1b", ",")
            .replace("\uff1a", ":")
            .strip()
        )
        candidates = cls._extract_balanced_objects(cleaned)
        if not candidates:
            a, b = cleaned.find("{"), cleaned.rfind("}")
            if a < 0 or b <= a:
                raise ValueError("no JSON")
            candidates = [cleaned[a:b + 1]]

        last_err: Exception = ValueError("invalid JSON")
        for raw_obj in candidates:
            snippet = re.sub(r",\s*([}\]])", r"\1", raw_obj)
            for variant in (snippet, snippet.replace("“", '"').replace("”", '"')):
                try:
                    data = json.loads(variant)
                    if isinstance(data, dict):
                        return data
                except Exception as exc:
                    last_err = exc
                try:
                    py_safe = re.sub(r"\btrue\b", "True", variant, flags=re.IGNORECASE)
                    py_safe = re.sub(r"\bfalse\b", "False", py_safe, flags=re.IGNORECASE)
                    py_safe = re.sub(r"\bnull\b", "None", py_safe, flags=re.IGNORECASE)
                    data = ast.literal_eval(py_safe)
                    if isinstance(data, dict):
                        return data
                except Exception as exc:
                    last_err = exc
        raise last_err

    def _llm(self, query):
        system = (
            'You are a multimodal video query planner. Return ONLY one valid JSON object with double quotes and no markdown. '
            'Never include unescaped double quotes inside JSON string values. '
            'Keys and semantics: '
            '"temporal_selector" ("first" | "last" | "any": ordinal occurrence requested); '
            '"temporal_relation" ("while" if two events/modalities must co-occur simultaneously, "before" if first precedes second, "after" if first follows second, "none" for a single-condition query); '
            '"visual_query" (short clause for visual scene/objects; include English description if query is non-English); '
            '"speech_query" (short clause for spoken words/narration); '
            '"ocr_query" (short clause for on-screen text, code, numbers, or quoted tokens); '
            '"primary_modality" ("visual" | "speech" | "ocr"); '
            '"relation_left_modality" ("visual" | "speech" | "ocr": modality of the main/first clause); '
            '"relation_right_modality" ("visual" | "speech" | "ocr": modality of the second/reference clause); '
            '"needs_visual" (boolean), "needs_speech" (boolean), "needs_ocr" (boolean); '
            '"requires_spatial_grounding" (boolean); '
            '"modality_weights" (object mapping active modalities to weights summing to 1.0); '
            '"expanded_queries" (array of 1-2 short query strings).'
        )
        messages = [{"role":"system","content":system},{"role":"user","content":query}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=384, do_sample=False)
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return self._parse_llm_json(text)

    @staticmethod
    def _clean_str_list(raw, fallback=None):
        items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, str) else [])
        out = []
        for item in items:
            if isinstance(item, dict):
                val = next((v for v in item.values() if isinstance(v, str) and v.strip()), "")
            else:
                val = str(item or "").strip()
            if val and val not in out:
                out.append(val)
        return out or list(fallback or [])

    def _repair_llm(self, query, data, base):
        relation = self._validate_relation(data.get("temporal_relation"))
        selector = self._validate_selector(data.get("temporal_selector"))
        nv = bool(data.get("needs_visual", base.needs_visual))
        ns = bool(data.get("needs_speech", base.needs_speech))
        no = bool(data.get("needs_ocr", base.needs_ocr))
        if not (nv or ns or no):
            nv = ns = no = True
        active = [m for m, ok in (("visual",nv),("speech",ns),("ocr",no)) if ok] or ["visual","speech","ocr"]
        expanded = self._clean_str_list(data.get("expanded_queries"))
        merged_expanded = list(dict.fromkeys([query] + expanded))[:3]
        primary_mod = self._modality(data.get("primary_modality"), base.primary_modality)
        left_mod = self._modality(data.get("relation_left_modality"), base.relation_left_modality)
        right_mod = self._modality(data.get("relation_right_modality"), base.relation_right_modality)
        if relation != "none" and left_mod == right_mod:
            distinct = [m for m in active if m != left_mod]
            if distinct:
                right_mod = distinct[0]
            else:
                right_mod = "speech" if left_mod != "speech" else "visual"
        return QueryIntent(
            original_query=query,
            intent=(
                "temporal_search"
                if relation != "none" or selector != "any"
                else "content_search"
            ),
            entities=self._clean_str_list(data.get("entities"), base.entities),
            temporal_selector=selector,
            temporal_relation=relation,
            visual_query=str(data.get("visual_query") or base.visual_query),
            speech_query=str(data.get("speech_query") or base.speech_query),
            ocr_query=str(data.get("ocr_query") or base.ocr_query),
            primary_modality=primary_mod,
            relation_left_modality=left_mod,
            relation_right_modality=right_mod,
            needs_visual=nv, needs_speech=ns, needs_ocr=no,
            requires_spatial_grounding=base.requires_spatial_grounding or bool(data.get("requires_spatial_grounding", False)),
            modality_weights=self._weights(data.get("modality_weights"), active),
            expanded_queries=merged_expanded,
        )

    def _fallback(self, query):
        active = ["visual", "speech", "ocr"]
        weights = {m: 1.0 / len(active) for m in active}

        return QueryIntent(
            original_query=query,
            intent="content_search",
            entities=[x for x in re.findall(r"[\w.-]+", query) if len(x) > 2][:16],
            temporal_selector="any",
            temporal_relation="none",
            visual_query=query,
            speech_query=query,
            ocr_query=query,
            primary_modality="visual",
            relation_left_modality="visual",
            relation_right_modality="speech",
            needs_visual=True,
            needs_speech=True,
            needs_ocr=True,
            requires_spatial_grounding=True,
            modality_weights=weights,
            expanded_queries=[query],
        )
