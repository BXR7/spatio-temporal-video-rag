import re
from pathlib import Path

import pytest

from api.schemas import IngestRequest, SearchQueryRequest, StrictSearchResponse
from evaluation.metrics import evaluate_predictions, temporal_iou
from search.confidence import ConfidenceCalculator
from search.query_understanding import FastQueryUnderstander
from search.refiner import TimestampRefiner
from search.reranker import CrossEncoderReranker
from search.retrieval_planner import RetrievalPlan
from search.retriever import MultimodalRetriever
from search.temporal_reasoner import TemporalReasoner
from search.verification import VideoVerificationLayer


def candidate(start, confidence=0.5, relation="none", satisfied=True):
    return {
        "refined": {
            "refined_start": start,
            "temporal_relation": relation,
            "relation_satisfied": satisfied,
        },
        "final_confidence": confidence,
    }


def test_temporal_iou_and_evaluation():
    assert temporal_iou((1, 3), (2, 4)) == pytest.approx(1 / 3)
    result = evaluate_predictions([
        {"id": "a", "predicted": [1, 3], "truth": [1, 3]},
        {"id": "b", "predicted": [0, 1], "truth": [2, 3]},
    ])
    assert result["mean_temporal_iou"] == pytest.approx(0.5)
    assert result["recall_at_iou_0_5"] == pytest.approx(0.5)


def test_temporal_selector_respects_relations():
    reasoner = TemporalReasoner()
    candidates = [candidate(4, 0.9), candidate(2, 0.4)]
    assert reasoner.select(candidates, "first")[0]["refined"]["refined_start"] == 2
    assert reasoner.select(candidates, "last")[0]["refined"]["refined_start"] == 4
    assert reasoner.select([candidate(1, relation="while", satisfied=False)], "any") == []


def test_confidence_clips_inputs_and_rejects_failed_relation():
    calculator = ConfidenceCalculator()
    score, values = calculator.calculate(2, -1, 0.5, 0.5, 0.5)
    assert score == pytest.approx(0.50)
    assert values["retrieval_similarity"] == 1.0
    failed, _ = calculator.calculate(1, 1, 1, 1, 1, relation_required=True, relation_satisfied=False)
    assert failed == 0.30


def test_deterministic_query_parser():
    intent = FastQueryUnderstander(use_llm=False).analyze(
        "Show screen text EXPOSE 8080 while the speaker says port forwarding"
    )
    assert intent.temporal_relation == "none"
    assert intent.temporal_selector == "any"
    assert intent.needs_visual is True
    assert intent.needs_ocr is True
    assert intent.needs_speech is True
    assert intent.intent == "content_search"

    llm_intent = FastQueryUnderstander(use_llm=False)._repair_llm(
        "زاول يواجه المستقبل",
        {
            "temporal_relation": "while",
            "temporal_selector": "first",
            "needs_visual": True,
            "needs_speech": True,
            "needs_ocr": False,
            "relation_left_modality": "speech",
            "relation_right_modality": "speech",
            "entities": [{"name": "زاول"}],
            "expanded_queries": [{"query": "person facing camera"}],
        },
        intent,
    )
    assert llm_intent.temporal_relation == "while"
    assert llm_intent.temporal_selector == "first"
    assert llm_intent.intent == "temporal_search"
    assert llm_intent.relation_left_modality != llm_intent.relation_right_modality
    assert llm_intent.entities == ["زاول"]
    assert "person facing camera" in llm_intent.expanded_queries


def test_schema_validation():
    request = SearchQueryRequest(query="find the first command", video_id="demo")
    assert request.video_id == "demo"
    assert IngestRequest(video_path="clip.mp4").video_id == "default_video"
    with pytest.raises(Exception):
        StrictSearchResponse(start_timestamp="bad", end_timestamp="bad")


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (12.3456, "00:00:12.346"),
        (59.9996, "00:01:00.000"),
        (3599.9996, "01:00:00.000"),
        (0.0, "00:00:00.000"),
        (-2.5, "00:00:00.000"),
    ],
)
def test_timestamp_formatting_normalizes_rounding_carries(seconds, expected):
    assert TimestampRefiner.format_timestamp(seconds) == expected


def test_api_and_package_versions_are_consistent():
    import api.main

    project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project_section = re.search(
        r"(?ms)^\[project\]\s+(.*?)(?=^\[|\Z)",
        project_file.read_text(encoding="utf-8"),
    )
    assert project_section is not None
    project_version = re.search(
        r'^version\s*=\s*["\']([^"\']+)["\']\s*$',
        project_section.group(1),
        re.MULTILINE,
    )
    assert project_version is not None
    assert api.main.app.version == project_version.group(1)


def test_arabic_ocr_normalization_and_verification():
    norm = MultimodalRetriever._normalize_ocr_text("أَهْلاً بِكُمْ في EXPOSE 8080")
    assert "اهلا بكم في expose 8080" == norm
    score = MultimodalRetriever._ocr_lexical_score("أين يظهر النص العربي", "النص العربي يظهر هنا")
    assert score >= 0.75

    match = VideoVerificationLayer._match_ocr_region("أين مكتوب الذكاء الاصطناعي", "الذكاء الإصطناعي")
    assert match["score"] >= 0.70


def test_arabic_query_parser_and_speech_refinement():
    intent = FastQueryUnderstander(use_llm=False).analyze(
        "أين تظهر صورة الخادم بينما يتحدث المحاضر عن الحاويات"
    )
    assert intent.temporal_relation == "none"
    assert intent.needs_visual is True
    assert intent.needs_speech is True
    assert intent.needs_ocr is True

    refiner = TimestampRefiner()
    span = refiner.find_speech_span(
        [{"word": "الحَاوِيَات", "start": 10.0, "end": 11.2}],
        "الحاويات",
    )
    assert span == (10.0, 11.2)


def test_reranker_preserves_silent_visual_candidates():
    plan = RetrievalPlan(
        queries=["show the terminal diagram"],
        modalities=["visual", "speech"],
        modality_weights={"visual": 0.6, "speech": 0.4},
    )
    score = CrossEncoderReranker._blend_cross_score(
        text="",
        model_score=0.0,
        lexical_score=0.0,
        visual_score=0.9,
        retrieval_similarity=0.5,
        plan=plan,
    )
    assert score >= 0.85

    unrelated_speech_score = CrossEncoderReranker._blend_cross_score(
        text="hello everyone welcome back",
        model_score=0.05,
        lexical_score=0.0,
        visual_score=1.0,
        retrieval_similarity=0.4,
        plan=plan,
    )
    assert unrelated_speech_score > 0.30


def test_transcriber_loads_pcm16_mono_wav_without_pyav(tmp_path):
    import wave
    import numpy as np
    from ingestion.transcriber import AudioTranscriber

    wav_path = tmp_path / "sample.wav"
    samples = (np.sin(np.linspace(0, 10, 1600)) * 16000).astype(np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    loaded = AudioTranscriber._load_pcm16_mono(str(wav_path))
    assert loaded is not None
    assert loaded.dtype == np.float32
    assert loaded.shape == (1600,)
    assert float(np.max(np.abs(loaded))) <= 1.0


def test_arabic_indic_digits_and_llm_json_repair():
    assert MultimodalRetriever._normalize_ocr_text("منفذ ٨٠٨٠") == "منفذ 8080"
    parsed = FastQueryUnderstander._parse_llm_json(
        "```json\n{'temporal_relation'： 'none'， 'needs_visual': True、 'needs_ocr': False；}\n```"
    )
    assert parsed["temporal_relation"] == "none"
    assert parsed["needs_visual"] is True
    assert parsed["needs_ocr"] is False

    parsed_inner_quotes = FastQueryUnderstander._parse_llm_json(
        '{"visual_query": "man holding “plate”", "temporal_relation": "while"}'
    )
    assert parsed_inner_quotes["temporal_relation"] == "while"
    assert "plate" in parsed_inner_quotes["visual_query"]

    parsed_double_brace = FastQueryUnderstander._parse_llm_json(
        '{{"temporal_relation": "while", "needs_ocr": true}}}'
    )
    assert parsed_double_brace["temporal_relation"] == "while"
    assert parsed_double_brace["needs_ocr"] is True

    intent = FastQueryUnderstander(use_llm=False).analyze("زاول يواجه المستقبل في الاخير")
    assert intent.temporal_selector == "any"
    assert intent.temporal_relation == "none"



