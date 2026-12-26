"""Typing error taxonomy, alignment and correction trace tests."""

from __future__ import annotations

from hcsd.errors import align_texts, analyze_errors, character_labels, summarize_errors
from tests.conftest import make_events


def test_align_texts_exact_match():
    ops, distance = align_texts("abc", "abc")
    assert distance == 0
    assert all(op["type"] == "match" for op in ops)


def test_transposition_is_merged():
    analysis = analyze_errors("the cat", "the cta")
    assert analysis.edit_distance == 2
    assert len(analysis.records) == 1
    record = analysis.records[0]
    assert record.category == "transposition"
    assert record.operation == "transposition"
    assert record.reference_text == "at"
    assert record.typed_text == "ta"
    assert record.correction_status == "uncorrected"


def test_case_spacing_punctuation_and_word_level():
    assert analyze_errors("the cat", "The cat").records[0].category == "capitalization"
    assert analyze_errors("the cat", "thecat").records[0].category == "spacing"
    assert analyze_errors("the cat", "the cat.").records[0].category == "punctuation"
    word_analysis = analyze_errors("the cat sat", "the sat")
    word_records = [record for record in word_analysis.records if record.category == "word_level"]
    assert word_records
    assert all(record.operation == "deletion" for record in word_records)
    assert all("word_level" in record.attributes for record in word_records)
    assert word_analysis.summary()["attribute_counts"]["word_level"] == len(word_records)


def test_substitution_and_insertion_categories():
    sub = analyze_errors("abc", "axc").records[0]
    assert sub.operation == "substitution"
    assert sub.category == "substitution"
    ins = analyze_errors("abc", "abxc").records[0]
    assert ins.operation == "insertion"
    assert ins.category == "insertion"


def test_corrected_error_trace_measures_latency():
    events = make_events("te", start_ms=0, interval_ms=200)
    events.append({"key": "Backspace", "event_type": "keydown", "timestamp_ms": 550})
    events.extend(make_events("he cat", start_ms=600, interval_ms=150))
    analysis = analyze_errors("the cat", "the cat", events)
    corrected = [record for record in analysis.records if record.correction_status == "corrected"]
    assert len(corrected) == 1
    assert corrected[0].operation == "substitution"
    assert corrected[0].reference_text == "h"
    assert corrected[0].typed_text == "e"
    assert corrected[0].correction_latency_ms == 350.0
    summary = analysis.summary()
    assert summary["corrected_error_count"] == 1
    assert summary["error_correction_latency_mean_ms"] == 350.0


def test_free_typing_is_provisional_without_correctness_labels():
    analysis = analyze_errors(None, "whatever")
    assert analysis.provisional is True
    assert analysis.reference_available is False
    assert analysis.records == []
    assert analysis.char_accuracy is None


def test_character_labels_align_to_keydowns_and_do_not_label_deletions():
    events = make_events("teh cat", interval_ms=150)
    labels = character_labels("the cat", events)
    assert len(labels) == 7
    by_char = {label["char"]: label for label in labels}
    assert by_char["e"]["label"] == "transposition"
    assert by_char["h"]["label"] == "transposition"
    assert by_char["t"]["label"] == "correct"

    deletion_labels = character_labels("the cat", make_events("the ct", interval_ms=150))
    assert len(deletion_labels) == 6
    assert all(label["label"] == "correct" for label in deletion_labels)


def test_summary_counts_and_clustering():
    analysis = analyze_errors("abcdef", "abXdeY")
    summary = analysis.summary()
    assert summary["error_count"] == 2
    assert summary["substitution_count"] == 2
    assert summary["uncorrected_error_count"] == 2
    assert summary["error_clustering_max"] >= 1
