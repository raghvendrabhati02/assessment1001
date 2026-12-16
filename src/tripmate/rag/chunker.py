"""Section-aware document loader and chunker for the destination knowledge base."""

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
    "safety_and_health": "Safety & Health",
    "safety_notes": "Safety Notes",
}

_TXT_HEADING_TO_KEY: dict[str, str] = {
    "VISA & ENTRY": "visa_and_entry",
    "BEST TIME TO VISIT": "best_time_to_visit",
    "LOCAL CUSTOMS": "local_customs",
    "PACKING TIPS": "packing_tips",
    "SAFETY & HEALTH": "safety_and_health",
    "SAFETY NOTES": "safety_notes",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_HEADER_RE = re.compile(r"^DESTINATION GUIDE:\s*(.+?),\s*(.+?)\s*$", re.IGNORECASE)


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


def _parse_destination_txt(file_path: Path) -> dict[str, object]:
    """Parse a plain-text destination guide document into city, country, and sections."""
    lines = file_path.read_text(encoding="utf-8").splitlines()
    city = ""
    country = ""
    sections: dict[str, str] = {}
    current_key: str | None = None
    buffer: list[str] = []

    def flush_section() -> None:
        if current_key and buffer:
            sections[current_key] = " ".join(buffer).strip()
        buffer.clear()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        header_match = _HEADER_RE.match(line)
        if header_match:
            city = header_match.group(1).strip().title()
            country = header_match.group(2).strip().title()
            continue

        if line.lower().startswith("note:") and current_key is None:
            # Provenance note is preserved as a global dataset disclaimer rather than a topic body.
            continue

        heading_key = _TXT_HEADING_TO_KEY.get(line.upper())
        if heading_key is not None:
            flush_section()
            current_key = heading_key
            continue

        if current_key is not None:
            buffer.append(line)

    flush_section()

    if not city:
        city = file_path.stem.replace("_", " ").strip().title()
    return {"city": city, "country": country, "sections": sections}


def _chunk_entries(
    entries: list[dict[str, object]],
    max_chars: int,
) -> list[DestinationChunk]:
    chunks: list[DestinationChunk] = []
    for entry in entries:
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
                header = f"[Destination: {city}, {country} | Topic: {topic}]" if country else f"[Destination: {city} | Topic: {topic}]"
                contextual_text = f"{header} {part}"
                chunk_id = f"{city.lower().replace(' ', '_')}_{section_key}_{idx}"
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


def chunk_destinations_file(
    data_path: Path,
    max_chars: int = 550,
) -> list[DestinationChunk]:
    """Load and chunk a destination data pack directory (.txt) or JSON file."""
    if not data_path.exists():
        raise FileNotFoundError(f"Destination data pack not found: {data_path}")

    entries: list[dict[str, object]] = []
    if data_path.is_dir():
        txt_files = sorted(
            p for p in data_path.glob("*.txt") if p.name.lower() != "readme.txt"
        )
        if not txt_files:
            raise ValueError(f"No destination .txt files found in directory: {data_path}")
        for txt_path in txt_files:
            entries.append(_parse_destination_txt(txt_path))
    elif data_path.suffix.lower() == ".txt":
        entries.append(_parse_destination_txt(data_path))
    else:
        raw = json.loads(data_path.read_text(encoding="utf-8"))
        destinations = raw.get("destinations")
        if not isinstance(destinations, list) or not destinations:
            raise ValueError(f"Invalid destination data pack format in {data_path}")
        entries = destinations

    chunks = _chunk_entries(entries, max_chars=max_chars)
    if not chunks:
        raise ValueError(f"No valid destination sections found in {data_path}")
    return chunks
