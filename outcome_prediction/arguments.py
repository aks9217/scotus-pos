"""Cache Oyez JSON and verify dates before extracting whole-speaker turns.

Only oral-argument media are extracted. Oyez case conclusions and written opinions
may occur in cached responses, but never enter the returned text units.
Oyez content: https://www.oyez.org/views/static/license.html (CC BY-NC 4.0).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.error
import urllib.request


LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
ATTRIBUTION = "Oyez (https://www.oyez.org/), licensed under CC BY-NC 4.0"


class RetrievalError(Exception):
    """An ordinary HTTP, cache, or JSON retrieval failure."""


class ArgumentValidationError(Exception):
    """Citation/date evidence does not support using this argument text."""


class CachedOyez:
    """Store exact response bytes and their original retrieval metadata."""

    def __init__(self, cache_dir: Path, offline: bool = False, timeout: float = 20):
        self.cache_dir = cache_dir
        self.offline = offline
        self.timeout = timeout
        self.entries: dict[str, dict] = {}

    def get(self, url: str) -> tuple[dict, dict]:
        if not (url.startswith("https://api.oyez.org/cases/") or
                url.startswith("https://api.oyez.org/case_media/oral_argument_audio/")):
            raise RetrievalError("URL is outside the bounded Oyez case/oral-media endpoints")
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()
        body_path = self.cache_dir / f"{key}.json"
        metadata_path = self.cache_dir / f"{key}.meta.json"
        try:
            if body_path.exists() and metadata_path.exists():
                body = body_path.read_bytes()
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata["url"] != url or metadata["sha256"] != hashlib.sha256(body).hexdigest():
                    raise RetrievalError("Cached response URL/hash mismatch")
            else:
                if self.offline:
                    raise RetrievalError("Response is not present in the offline cache")
                request = urllib.request.Request(url, headers={"User-Agent": "NLP-final-project academic data preparation"})
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read()
                    metadata = {
                        "url": url,
                        "retrieved_at": datetime.now(timezone.utc).isoformat(),
                        "sha256": hashlib.sha256(body).hexdigest(),
                        "bytes": len(body),
                        "http_status": response.status,
                        "cache_path": str(body_path.resolve()),
                        "attribution": ATTRIBUTION,
                        "license_url": LICENSE_URL,
                    }
                # Parse before caching: an error page is not a usable JSON source.
                json.loads(body)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                body_path.write_bytes(body)
                metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            payload = json.loads(body)
        except RetrievalError:
            raise
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RetrievalError(f"{type(exc).__name__}: {exc}") from exc
        self.entries[url] = metadata
        return payload, metadata


def scdb_date(raw: str | None) -> date:
    if not raw:
        raise ArgumentValidationError("missing_SCDB_date")
    try:
        return datetime.strptime(raw, "%m/%d/%Y").date()
    except ValueError as exc:
        raise ArgumentValidationError("invalid_SCDB_date") from exc


def timeline_dates(case: dict, events: set[str]) -> set[date]:
    return {
        datetime.fromtimestamp(value, timezone.utc).date()
        for entry in case.get("timeline") or []
        if entry.get("event", "").lower() in events
        for value in entry.get("dates") or []
    }


def validate_case(case: dict, outcome: dict) -> tuple[set[date], dict]:
    """Require exact citation, decision-date and argument/reargument agreement."""
    citation = case.get("citation") or {}
    observed = f"{citation.get('volume')} U.S. {citation.get('page')}"
    if observed != outcome["us_citation"]:
        raise ArgumentValidationError("citation_mismatch")
    decision = scdb_date(outcome["date_decision_raw"])
    if timeline_dates(case, {"decided"}) != {decision}:
        raise ArgumentValidationError("decision_date_mismatch")
    expected = {scdb_date(outcome["date_argument_raw"])}
    if outcome.get("date_reargument_raw"):
        expected.add(scdb_date(outcome["date_reargument_raw"]))
    actual = timeline_dates(case, {"argued", "reargued"})
    if actual != expected:
        raise ArgumentValidationError("argument_date_mismatch")
    if any(value >= decision for value in actual):
        raise ArgumentValidationError("argument_not_verified_before_decision")
    return actual, {
        "citation_verified": observed,
        "decision_date_verified": decision.isoformat(),
        "argument_dates_verified": sorted(value.isoformat() for value in actual),
    }


def extract_session(media: dict, session_id: str) -> tuple[list[dict], str]:
    """Keep complete turns in source order, without inferring advocate sides."""
    title = media.get("title") or ""
    match = re.search(r"([A-Za-z]+ \d{1,2}, \d{4})", title)
    if not match:
        raise ArgumentValidationError("missing_session_title_date")
    try:
        session_date = datetime.strptime(match.group(1), "%B %d, %Y").date().isoformat()
    except ValueError as exc:
        raise ArgumentValidationError("invalid_session_title_date") from exc
    units = []
    transcript = media.get("transcript") or {}
    for section_index, section in enumerate(transcript.get("sections") or []):
        for turn_index, turn in enumerate(section.get("turns") or []):
            blocks = [block["text"] for block in turn.get("text_blocks") or []
                      if isinstance(block.get("text"), str) and block["text"].strip()]
            if not blocks:
                continue
            speaker = turn.get("speaker") or {}
            units.append({
                "unit_id": f"{session_id}-s{section_index:03d}-t{turn_index:04d}",
                "text": "\n".join(blocks),
                "speaker_id": speaker.get("identifier"),
                "session_id": session_id,
            })
    return units, session_date
