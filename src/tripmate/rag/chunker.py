"""Section-aware document chunking for the destination knowledge base."""

from __future__ import annotations

import json
import re
from pathlib import Path

from tripmate.models import DestinationChunk

TOPIC_LABELS: dict[str, str] = {
    "visa_and_entry": "Visa & Entry",
    "best_time_to_visit": "Best Time to Visit",
    "local_customs": "Local Customs",
    "packing_tips": "Packing Tips",
    "safety_notes": "Safety Notes",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_section(text: str, max_chars: int) -> list[str]:
    """Split a long section at sentence boundaries with 1-sentence overlap."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        projected = current_len + len(sentence) + (1 if current else 0)
        if current and projected > max_chars:
            parts.append(" ".join(current))
            # Retain the trailing sentence for continuity across split chunks.
            overlap = [current[-1]] if len(current[-1]) < max_chars // 2 else []
            current = overlap + [sentence]
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
        else:
            current.append(sentence)
            current_len = projected

    if current:
        parts.append(" ".join(current))

    return parts


def chunk_destinations_file(
    data_path: Path,
    max_chars: int = 550,
) -> list[DestinationChunk]:
    """Load and chunk a destination JSON data pack into contextual DestinationChunks."""
    if not data_path.exists():
        raise FileNotFoundError(f"Destination data pack not found: {data_path}")

    raw = json.loads(data_path.read_text(encoding="utf-8"))
    destinations = raw.get("destinations")
    if not isinstance(destinations, list) or not destinations:
        raise ValueError(f"Invalid destination data pack format in {data_path}")

    chunks: list[DestinationChunk] = []
    for entry in destinations:
        city = str(entry.get("city", "")).strip()
        country = str(entry.get("country", "")).strip()
        sections = entry.get("sections", {})
        if not city or not isinstance(sections, dict):
            continue

        for section_key, content in sections.items():
            if not isinstance(content, str) or not content.strip():
                continue
            topic = TOPIC_LABELS.get(section_key, section_key.replace("_", " ").title())
            parts = _split_long_section(content.strip(), max_chars=max_chars)
            for idx, part in enumerate(parts, start=1):
                contextual_text = f"[Destination: {city}, {country} | Topic: {topic}] {part}"
                chunk_id = f"{city.lower()}_{section_key}_{idx}"
                chunks.append(
                    DestinationChunk(
                        chunk_id=chunk_id,
                        city=city,
                        country=country,
                        category=section_key,
                        topic=topic,
                        text=contextual_text,
                    )
                )

    return chunks
