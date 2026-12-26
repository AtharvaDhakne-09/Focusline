"""Typing-error taxonomy, sequence alignment and correction tracing.

Errors are derived from two complementary sources:

1. **Reference alignment** (:func:`align_texts`): character-level Levenshtein
   alignment between a controlled reference passage and the submitted text.
   Adjacent swapped character pairs are merged into transpositions. Errors
   remaining in the submitted text are ``uncorrected``.
2. **Correction trace** (:func:`analyze_errors`): replaying the keydown stream
   in linear typing order. A Backspace that removes a character that did not
   match the reference at that position is recorded as a ``corrected`` error,
   giving both the error timestamp and the correction timestamp.

Edit distance is never by itself evidence that an interruption caused an error.
"""

from __future__ import annotations

import string
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from statistics import median
from typing import Any, Iterable, Sequence

from .keystrokes import KeyEvent, is_character_key, parse_events

PUNCTUATION = set(string.punctuation)
WHITESPACE = set(" \t\n\r")


@dataclass
class ErrorRecord:
    """One annotated typing error (corrected or uncorrected)."""

    error_id: str
    category: str
    operation: str
    attributes: list[str]
    position: int
    reference_text: str
    typed_text: str
    correction_status: str
    detection_timestamp_ms: float | None = None
    correction_timestamp_ms: float | None = None
    correction_latency_ms: float | None = None
    participant_id: str | None = None
    session_id: str | None = None
    condition: str | None = None
    source: str = "alignment"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ErrorAnalysis:
    """All error records and aggregates for one typing session."""

    records: list[ErrorRecord] = field(default_factory=list)
    alignment_ops: list[dict[str, Any]] = field(default_factory=list)
    edit_distance: int = 0
    char_accuracy: float | None = None
    word_accuracy: float | None = None
    word_edit_distance: int = 0
    reference_words: int = 0
    provisional: bool = False
    reference_available: bool = True

    def summary(self) -> dict[str, Any]:
        return summarize_errors(self.records)


def _levenshtein_ops(reference: str, typed: str) -> list[dict[str, Any]]:
    """Compute a Levenshtein alignment with deterministic traceback.

    Traceback preference for equal costs: match, substitution, deletion,
    insertion. Positions refer to reference (i) and typed (j) indices.
    """
    n, m = len(reference), len(typed)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = reference[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, m + 1):
            if ri == typed[j - 1]:
                row[j] = prev_row[j - 1]
            else:
                row[j] = 1 + min(prev_row[j - 1], prev_row[j], row[j - 1])

    ops_rev: list[dict[str, Any]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == typed[j - 1]:
            ops_rev.append(
                {
                    "type": "match",
                    "ref_index": i - 1,
                    "typed_index": j - 1,
                    "ref": reference[i - 1],
                    "typed": typed[j - 1],
                }
            )
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops_rev.append(
                {
                    "type": "substitute",
                    "ref_index": i - 1,
                    "typed_index": j - 1,
                    "ref": reference[i - 1],
                    "typed": typed[j - 1],
                }
            )
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops_rev.append(
                {
                    "type": "delete",
                    "ref_index": i - 1,
                    "typed_index": j,
                    "ref": reference[i - 1],
                    "typed": "",
                }
            )
            i -= 1
        else:
            ops_rev.append(
                {
                    "type": "insert",
                    "ref_index": i,
                    "typed_index": j - 1,
                    "ref": "",
                    "typed": typed[j - 1],
                }
            )
            j -= 1
    ops_rev.reverse()
    return ops_rev


def _merge_transpositions(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent swapped characters into transposition operations.

    Handles two equivalent alignments of an adjacent swap:

    * two consecutive substitutions whose characters are swapped;
    * ``delete, match, insert`` (or reverse) where the deleted/inserted
      characters match the swapped pair and the middle character is an
      unchanged match.
    """
    merged: list[dict[str, Any]] = []
    index = 0
    while index < len(ops):
        op = ops[index]
        nxt = ops[index + 1] if index + 1 < len(ops) else None
        if (
            op["type"] == "substitute"
            and nxt is not None
            and nxt["type"] == "substitute"
            and op["ref"] == nxt["typed"]
            and op["typed"] == nxt["ref"]
            and op["ref"] != op["typed"]
            and op["ref_index"] + 1 == nxt["ref_index"]
            and op["typed_index"] + 1 == nxt["typed_index"]
        ):
            merged.append(
                {
                    "type": "transposition",
                    "ref_index": op["ref_index"],
                    "typed_index": op["typed_index"],
                    "ref": op["ref"] + nxt["ref"],
                    "typed": op["typed"] + nxt["typed"],
                    "span": 2,
                }
            )
            index += 2
            continue

        third = ops[index + 2] if index + 2 < len(ops) else None
        if nxt is not None and third is not None and nxt["type"] == "match":
            if (
                op["type"] == "delete"
                and third["type"] == "insert"
                and op["ref"] == third["typed"]
                and nxt["ref"] == nxt["typed"]
                and nxt["ref_index"] == op["ref_index"] + 1
                and nxt["typed_index"] == op["typed_index"]
                and third["typed_index"] == nxt["typed_index"] + 1
            ):
                merged.append(
                    {
                        "type": "transposition",
                        "ref_index": op["ref_index"],
                        "typed_index": op["typed_index"],
                        "ref": op["ref"] + nxt["ref"],
                        "typed": nxt["typed"] + third["typed"],
                        "span": 2,
                    }
                )
                index += 3
                continue
            if (
                op["type"] == "insert"
                and third["type"] == "delete"
                and third["ref"] == op["typed"]
                and nxt["ref"] == nxt["typed"]
                and nxt["ref_index"] == third["ref_index"] + 1
                and nxt["typed_index"] == op["typed_index"] + 1
                and third["typed_index"] == nxt["typed_index"]
            ):
                merged.append(
                    {
                        "type": "transposition",
                        "ref_index": third["ref_index"],
                        "typed_index": op["typed_index"],
                        "ref": third["ref"] + nxt["ref"],
                        "typed": op["typed"] + nxt["typed"],
                        "span": 2,
                    }
                )
                index += 3
                continue

        merged.append(op)
        index += 1
    return merged


def align_texts(reference: str, typed: str) -> tuple[list[dict[str, Any]], int]:
    """Return alignment operations and edit distance (reference -> typed)."""
    if not isinstance(reference, str) or not isinstance(typed, str):
        raise TypeError("reference and typed must be strings")
    ops = _levenshtein_ops(reference, typed)
    distance = sum(0 if op["type"] == "match" else 1 for op in ops)
    ops = _merge_transpositions(ops)
    return ops, distance


def _word_edit_distance(ref_words: Sequence[str], typ_words: Sequence[str]) -> int:
    n, m = len(ref_words), len(typ_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == typ_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    return dp[n][m]


def _token_char_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, char in enumerate(text):
        if not char.isspace():
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(text)))
    return spans


def _word_span_ops(reference: str, typed: str) -> list[tuple[str, int, int, int, int]]:
    """Word-level opcodes mapped to character spans.

    Returns tuples ``(tag, ref_start, ref_end, typed_start, typed_end)`` where
    ``tag`` is one of ``insert``, ``delete``, ``replace`` and spans are
    character offsets in reference/typed text (start==end when empty).
    """
    ref_words = reference.split()
    typ_words = typed.split()
    ref_spans = _token_char_spans(reference)
    typ_spans = _token_char_spans(typed)

    def span_for(spans: list[tuple[int, int]], start: int, end: int, total: int) -> tuple[int, int]:
        if start >= end:
            boundary = spans[start][0] if start < len(spans) else total
            return boundary, boundary
        return spans[start][0], spans[end - 1][1]

    matcher = SequenceMatcher(a=ref_words, b=typ_words, autojunk=False)
    out: list[tuple[str, int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        rs, re_ = span_for(ref_spans, i1, i2, len(reference))
        ts, te = span_for(typ_spans, j1, j2, len(typed))
        out.append((tag, rs, re_, ts, te))
    return out


def _classify_operation(
    operation: str,
    ref_chars: str,
    typed_chars: str,
    word_level: bool,
    word_level_category: bool = False,
) -> tuple[str, list[str]]:
    """Return (category, attributes) for a non-transposition operation.

    Category priority: spacing -> capitalization -> punctuation -> word_level
    (only for whole-token insertions/deletions) -> bare
    insertion/deletion/substitution. All applicable labels are kept in
    ``attributes`` so no information is lost.
    """
    attributes: list[str] = []
    combined = ref_chars + typed_chars
    has_whitespace = any(char in WHITESPACE for char in combined)
    case_only = (
        len(ref_chars) == len(typed_chars) > 0
        and ref_chars.isalpha()
        and typed_chars.isalpha()
        and ref_chars.lower() == typed_chars.lower()
        and ref_chars != typed_chars
    )
    has_punctuation = any(char in PUNCTUATION for char in combined if char not in WHITESPACE)

    if has_whitespace:
        attributes.append("spacing")
    if case_only:
        attributes.append("capitalization")
    if has_punctuation:
        attributes.append("punctuation")
    if word_level:
        attributes.append("word_level")

    if has_whitespace:
        category = "spacing"
    elif case_only:
        category = "capitalization"
    elif has_punctuation and operation in ("insertion", "deletion", "substitution"):
        category = "punctuation"
    elif word_level_category:
        category = "word_level"
    else:
        category = operation
    return category, attributes


def _in_span(index: int, start: int, end: int, inclusive_end: bool = False) -> bool:
    if inclusive_end:
        return start <= index <= end
    return start <= index < end


def _build_alignment_records(
    reference: str,
    typed: str,
    ops: Sequence[dict[str, Any]],
    *,
    char_timestamps_ms: Sequence[float] | None = None,
    session_id: str | None = None,
    participant_id: str | None = None,
    condition: str | None = None,
) -> list[ErrorRecord]:
    span_ops = _word_span_ops(reference, typed)
    records: list[ErrorRecord] = []
    counter = 0

    def word_level_for(ref_index: int, typed_index: int) -> tuple[bool, bool]:
        """Return (word_level_attribute, whole_token_op)."""
        flag = False
        whole = False
        for tag, rs, re_, ts, te in span_ops:
            ref_hit = rs <= ref_index < re_ if re_ > rs else ref_index == rs
            typ_hit = ts <= typed_index < te if te > ts else typed_index == ts
            if ref_hit or typ_hit:
                flag = True
                if tag in ("insert", "delete"):
                    whole = True
        return flag, whole

    for op in ops:
        if op["type"] == "match":
            continue
        counter += 1
        timestamp = None
        if char_timestamps_ms:
            typed_index = int(op.get("typed_index", -1))
            if 0 <= typed_index < len(char_timestamps_ms):
                timestamp = float(char_timestamps_ms[typed_index])
            elif char_timestamps_ms:
                timestamp = float(char_timestamps_ms[min(typed_index, len(char_timestamps_ms) - 1)])

        if op["type"] == "transposition":
            category = "transposition"
            attributes: list[str] = []
            operation = "transposition"
            position = int(op["ref_index"])
        elif op["type"] == "substitute":
            operation = "substitution"
            word_flag, whole_token = word_level_for(int(op["ref_index"]), int(op["typed_index"]))
            category, attributes = _classify_operation(
                operation, str(op["ref"]), str(op["typed"]), word_flag, whole_token
            )
            if whole_token and "word_level" not in attributes:
                attributes.append("word_level")
            position = int(op["ref_index"])
        elif op["type"] == "delete":
            operation = "deletion"
            word_flag, whole_token = word_level_for(int(op["ref_index"]), int(op["typed_index"]))
            category, attributes = _classify_operation(
                operation, str(op["ref"]), "", word_flag, whole_token
            )
            if whole_token and "word_level" not in attributes:
                attributes.append("word_level")
            position = int(op["ref_index"])
        else:  # insert
            operation = "insertion"
            word_flag, whole_token = word_level_for(int(op["ref_index"]), int(op["typed_index"]))
            category, attributes = _classify_operation(
                operation, "", str(op["typed"]), word_flag, whole_token
            )
            if whole_token and "word_level" not in attributes:
                attributes.append("word_level")
            position = int(op["ref_index"])

        records.append(
            ErrorRecord(
                error_id=f"{session_id or 'session'}-E{counter:04d}",
                category=category,
                operation=operation,
                attributes=attributes,
                position=position,
                reference_text=str(op.get("ref", "")),
                typed_text=str(op.get("typed", "")),
                correction_status="uncorrected",
                detection_timestamp_ms=timestamp,
                correction_timestamp_ms=None,
                correction_latency_ms=None,
                participant_id=participant_id,
                session_id=session_id,
                condition=condition,
                source="alignment",
            )
        )
    return records


def trace_corrections(
    reference: str | None,
    events: Sequence[KeyEvent],
    *,
    session_id: str | None = None,
    participant_id: str | None = None,
    condition: str | None = None,
) -> tuple[list[ErrorRecord], str, list[float], list[int]]:
    """Replay keydowns and record errors that were removed by Backspace.

    Returns corrected error records, final reconstructed text, final character
    timestamps (ms) and final character event indices.
    """
    records: list[ErrorRecord] = []
    stack: list[tuple[str, float, int]] = []
    counter = 0

    for index, event in enumerate(events):
        if event.event_type != "keydown":
            continue
        if event.key == "Backspace":
            if not stack:
                continue
            removed_char, typed_ts, removed_event_index = stack.pop()
            position = len(stack)
            if reference is None:
                continue
            expected = reference[position] if position < len(reference) else ""
            if removed_char == expected:
                # Correct character removed (revision) - not an error.
                continue
            counter += 1
            if expected == "":
                operation = "insertion"
                ref_chars, typed_chars = "", removed_char
            else:
                operation = "substitution"
                ref_chars, typed_chars = expected, removed_char
            category, attributes = _classify_operation(operation, ref_chars, typed_chars, False)
            latency = max(0.0, float(event.timestamp_ms - typed_ts))
            records.append(
                ErrorRecord(
                    error_id=f"{session_id or 'session'}-C{counter:04d}",
                    category=category,
                    operation=operation,
                    attributes=attributes,
                    position=position,
                    reference_text=ref_chars,
                    typed_text=typed_chars,
                    correction_status="corrected",
                    detection_timestamp_ms=float(typed_ts),
                    correction_timestamp_ms=float(event.timestamp_ms),
                    correction_latency_ms=latency,
                    participant_id=participant_id,
                    session_id=session_id,
                    condition=condition,
                    source="correction_trace",
                )
            )
        elif event.key == "Delete":
            continue
        elif is_character_key(event.key):
            char = "\n" if event.key == "Enter" else event.key
            stack.append((char, float(event.timestamp_ms), index))

    text = "".join(item[0] for item in stack)
    timestamps = [item[1] for item in stack]
    event_indices = [item[2] for item in stack]
    return records, text, timestamps, event_indices


def summarize_errors(records: Sequence[ErrorRecord]) -> dict[str, Any]:
    """Aggregate counts and correction statistics over error records."""
    from .config import ERROR_CATEGORIES, ERROR_OPERATIONS

    by_category = {category: 0 for category in ERROR_CATEGORIES}
    by_operation = {operation: 0 for operation in ERROR_OPERATIONS}
    attributes: dict[str, int] = {
        "spacing": 0,
        "capitalization": 0,
        "punctuation": 0,
        "word_level": 0,
    }
    corrected = [record for record in records if record.correction_status == "corrected"]
    uncorrected = [record for record in records if record.correction_status == "uncorrected"]

    for record in records:
        if record.category in by_category:
            by_category[record.category] += 1
        if record.operation in by_operation:
            by_operation[record.operation] += 1
        for attribute in record.attributes:
            if attribute in attributes:
                attributes[attribute] += 1
        # Specific categories also contribute to attribute counts.
        if record.category in attributes:
            if record.category not in record.attributes:
                attributes[record.category] += 1
        if record.category == "word_level" and "word_level" not in record.attributes:
            attributes["word_level"] += 1

    latencies = [
        record.correction_latency_ms
        for record in corrected
        if record.correction_latency_ms is not None
    ]
    positions = sorted(record.position for record in uncorrected)
    consecutive_pairs = sum(
        1 for i in range(1, len(positions)) if positions[i] - positions[i - 1] <= 1
    )
    consecutive_frequency = consecutive_pairs / max(1, len(positions) - 1) if len(positions) > 1 else 0.0

    # Max errors inside any character span of ERROR_CLUSTER_SPAN_CHARS.
    from .config import ERROR_CLUSTER_SPAN_CHARS

    cluster_max = 0
    for i, start in enumerate(positions):
        count = 0
        for j in range(i, len(positions)):
            if positions[j] - start < ERROR_CLUSTER_SPAN_CHARS:
                count += 1
            else:
                break
        cluster_max = max(cluster_max, count)

    return {
        "error_count": len(records),
        "corrected_error_count": len(corrected),
        "uncorrected_error_count": len(uncorrected),
        "by_category": by_category,
        "by_operation": by_operation,
        "attribute_counts": attributes,
        "insertion_count": by_operation["insertion"],
        "deletion_count": by_operation["deletion"],
        "substitution_count": by_operation["substitution"],
        "transposition_count": by_operation["transposition"],
        "spacing_count": attributes["spacing"],
        "capitalization_count": attributes["capitalization"],
        "punctuation_count": attributes["punctuation"],
        "word_level_count": attributes["word_level"],
        "error_correction_latency_mean_ms": (
            float(sum(latencies) / len(latencies)) if latencies else 0.0
        ),
        "error_correction_latency_median_ms": (float(median(latencies)) if latencies else 0.0),
        "corrected_uncorrected_ratio": len(corrected) / max(1, len(uncorrected)),
        "consecutive_error_frequency": consecutive_frequency,
        "error_clustering_max": int(cluster_max),
    }


def analyze_errors(
    reference: str | None,
    typed: str | None,
    raw_events: Iterable[dict[str, Any]] | Sequence[KeyEvent] | None = None,
    *,
    session_id: str | None = None,
    participant_id: str | None = None,
    condition: str | None = None,
) -> ErrorAnalysis:
    """Run alignment and correction tracing for one typing session.

    If ``reference`` is ``None`` (free typing), correctness labels are not
    produced; the result is marked ``provisional`` and only correction actions
    are observable from the stream.
    """
    analysis = ErrorAnalysis()
    if raw_events is None:
        events: list[KeyEvent] = []
    elif raw_events and isinstance(raw_events[0], KeyEvent):
        events = list(raw_events)  # type: ignore[arg-type]
    else:
        events, _ = parse_events(raw_events)  # type: ignore[arg-type]

    if reference is None:
        analysis.reference_available = False
        analysis.provisional = True
        return analysis

    if typed is None:
        _, typed, _, _ = trace_corrections(reference, events)

    corrected_records, reconstructed, char_timestamps, _ = trace_corrections(
        reference,
        events,
        session_id=session_id,
        participant_id=participant_id,
        condition=condition,
    )
    # Prefer the submitted text when supplied (matches what the participant saw),
    # otherwise fall back to the reconstructed text from events.
    final_text = typed
    if not char_timestamps and typed:
        char_timestamps = []
    ops, distance = align_texts(reference, final_text)
    uncorrected = _build_alignment_records(
        reference,
        final_text,
        ops,
        char_timestamps_ms=char_timestamps if final_text == reconstructed else None,
        session_id=session_id,
        participant_id=participant_id,
        condition=condition,
    )
    analysis.alignment_ops = ops
    analysis.edit_distance = distance
    ref_len = max(1, len(reference))
    analysis.char_accuracy = max(0.0, 1.0 - distance / ref_len)

    ref_words = reference.split()
    typ_words = final_text.split()
    word_distance = _word_edit_distance(ref_words, typ_words)
    analysis.word_edit_distance = word_distance
    analysis.reference_words = len(ref_words)
    analysis.word_accuracy = (
        max(0.0, 1.0 - word_distance / max(1, len(ref_words))) if ref_words else 1.0
    )
    analysis.records = sorted(
        corrected_records + uncorrected,
        key=lambda record: (
            record.detection_timestamp_ms
            if record.detection_timestamp_ms is not None
            else float("inf"),
            record.position,
        ),
    )
    return analysis


def character_labels(
    reference: str | None,
    raw_events: Iterable[dict[str, Any]] | Sequence[KeyEvent],
) -> list[dict[str, Any]]:
    """Build per-character-keydown labels for Model A from alignment/tracing.

    Returns one entry per character-producing keydown (printable or Enter) with
    the event index in the parsed event list, its aligned label, and whether the
    character was later corrected. Deletions (missing reference characters) have
    no keydown and are therefore not represented here; they remain in the
    alignment error table.
    """
    if isinstance(raw_events, Sequence) and raw_events and isinstance(raw_events[0], KeyEvent):
        events = list(raw_events)  # type: ignore[arg-type]
    else:
        events, _ = parse_events(raw_events)  # type: ignore[arg-type]

    if reference is None:
        return []

    labels: dict[int, dict[str, Any]] = {}
    stack: list[tuple[str, float, int]] = []
    for index, event in enumerate(events):
        if event.event_type != "keydown":
            continue
        if event.key == "Backspace":
            if not stack:
                continue
            removed_char, typed_ts, removed_event_index = stack.pop()
            position = len(stack)
            expected = reference[position] if position < len(reference) else ""
            if removed_char == expected:
                labels[removed_event_index] = {
                    "event_index": removed_event_index,
                    "char": removed_char,
                    "label": "correct",
                    "operation": "correct",
                    "corrected": False,
                    "position": position,
                    "corrected_later": True,
                }
            else:
                operation = "insertion" if expected == "" else "substitution"
                category, _ = _classify_operation(operation, expected, removed_char, False)
                labels[removed_event_index] = {
                    "event_index": removed_event_index,
                    "char": removed_char,
                    "label": category,
                    "operation": operation,
                    "corrected": True,
                    "position": position,
                    "corrected_later": True,
                }
        elif is_character_key(event.key):
            char = "\n" if event.key == "Enter" else event.key
            stack.append((char, float(event.timestamp_ms), index))

    final_text = "".join(item[0] for item in stack)
    ops, _ = align_texts(reference, final_text)
    for op in ops:
        if op["type"] == "match":
            event_index = stack[op["typed_index"]][2]
            labels[event_index] = {
                "event_index": event_index,
                "char": stack[op["typed_index"]][0],
                "label": "correct",
                "operation": "correct",
                "corrected": False,
                "position": op["ref_index"],
                "corrected_later": False,
            }
        elif op["type"] == "delete":
            continue
        elif op["type"] == "transposition":
            for offset in range(2):
                typed_index = op["typed_index"] + offset
                if typed_index < len(stack):
                    event_index = stack[typed_index][2]
                    labels[event_index] = {
                        "event_index": event_index,
                        "char": stack[typed_index][0],
                        "label": "transposition",
                        "operation": "transposition",
                        "corrected": False,
                        "position": op["ref_index"] + offset,
                        "corrected_later": False,
                    }
        else:
            typed_index = op["typed_index"]
            event_index = stack[typed_index][2]
            operation = "insertion" if op["type"] == "insert" else "substitution"
            word_flag = False
            category, _ = _classify_operation(
                operation, str(op["ref"]), str(op["typed"]), word_flag
            )
            labels[event_index] = {
                "event_index": event_index,
                "char": stack[typed_index][0],
                "label": category,
                "operation": operation,
                "corrected": False,
                "position": op["ref_index"],
                "corrected_later": False,
            }

    return [labels[key] for key in sorted(labels)]


def error_to_dict(record: ErrorRecord) -> dict[str, Any]:
    return record.to_dict()
