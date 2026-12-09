"""Deterministic inference post-processing, validation, and safe redaction for Head 3 (PII & Secrets NER)."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from models._config import load_config
from models.pii_ner_head import PII_IO_ID2LABEL


BENIGN_IPS = {"127.0.0.1","0.0.0.0","8.8.8.8","8.8.4.4","1.1.1.1","1.0.0.1"} # remember to add pass filter for local ips :pray_emoji:

_OUTER_STRIP_CHARS = " \t\r\n<>\"'(),.;:[]{}"
_EMAIL_REGEX = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)
_IPV4_REGEX = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
_HOST_PORT_REGEX = re.compile(r"^([^:]+):(\d{1,5})$")
_PHONE_CHARS_REGEX = re.compile(r"^\+?[\d\s\-().]+$")
_PHONE_EXT_SUFFIX_REGEX = re.compile(r"(?:\s*(?:ext\.?|x)\s*\d{1,6})$", re.IGNORECASE)
_DATE_LIKE_REGEX = re.compile(r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})$")
_INDIAN_PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_GOV_PREFIX_REGEX = re.compile(r"^(?:UID|SSN|PAN|AADHAAR|PASSPORT)\s*[:#\-]?\s*", re.IGNORECASE)

# Verhoeff dihedral D5 tables for 12-digit Indian Aadhaar validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

DEFAULT_MIN_CONFIDENCE: dict[str, float] = {
    "PERSON": 0.70,
    "ADDRESS": 0.70,
    "PASSWORD": 0.70,
    "API_KEY": 0.60,
    "FINANCIAL_ID": 0.60,
    "DOB": 0.60,
    "GOV_ID": 0.55,
    "PHONE": 0.50,
    "EMAIL": 0.50,
    "CREDIT_CARD": 0.50,
    "IP_ADDRESS": 0.50,
}


def is_valid_luhn(text: str) -> bool:
    """Validate 13-19 digit payment card number using the Luhn mod-10 checksum."""
    cleaned = text.strip(_OUTER_STRIP_CHARS)
    if not cleaned or any(ch.isalpha() for ch in cleaned):
        return False
    digits = [int(ch) for ch in cleaned if ch.isdigit()]
    if not (13 <= len(digits) <= 19) or len(set(digits)) <= 1:
        return False

    total = 0
    for idx, val in enumerate(reversed(digits)):
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def is_valid_verhoeff(digits_str: str) -> bool:
    """Validate 12-digit numeric string (Indian Aadhaar) via the Verhoeff checksum."""
    if len(digits_str) != 12 or not digits_str.isdigit() or len(set(digits_str)) <= 1:
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(digits_str)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def _strip_outer(text: str) -> str:
    return text.strip(_OUTER_STRIP_CHARS)


def extract_pii_entities(
    text: str,
    offset_mapping: Sequence[Sequence[int]],
    attention_mask: Sequence[int],
    pred_ids: Sequence[int],
    probs: Sequence[Sequence[float]],
    id2label: Mapping[int, str] = PII_IO_ID2LABEL,
) -> list[dict[str, Any]]:
    """Decode IO/BIO token predictions + fast tokenizer offsets into character-aligned entity spans."""
    entities: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None

    def _flush() -> None:
        nonlocal active
        if active is not None:
            scores: list[float] = active["scores"]
            s = int(active["start"])
            e = int(active["end"])
            entities.append(
                {
                    "label": str(active["label"]),
                    "start": s,
                    "end": e,
                    "text": text[s:e],
                    "score": sum(scores) / max(1, len(scores)),
                    "_cnt": len(scores),
                }
            )
            active = None

    for tok_id, mask, (tok_start, tok_end), tok_probs in zip(
        pred_ids, attention_mask, offset_mapping, probs
    ):
        if mask == 0 or (tok_start == 0 and tok_end == 0):
            _flush()
            continue

        s = int(tok_start)
        e = int(tok_end)
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s == e:
            _flush()
            continue

        tag = id2label.get(int(tok_id), "O")
        if tag == "O":
            _flush()
            continue

        bio, ent_type = tag.split("-", 1)
        conf = float(tok_probs[int(tok_id)])
        if bio == "B" or active is None or active["label"] != ent_type:
            _flush()
            active = {"label": ent_type, "start": s, "end": e, "scores": [conf]}
        else:
            active["end"] = e
            active["scores"].append(conf)

    _flush()
    if not entities:
        return entities

    # Merge adjacent same-label spans separated only by whitespace (e.g. standalone SentencePiece spaces before numbers)
    merged: list[dict[str, Any]] = [entities[0]]
    for curr in entities[1:]:
        prev = merged[-1]
        if (
            prev["label"] == curr["label"]
            and text[int(prev["end"]) : int(curr["start"])].strip() == ""
        ):
            prev_cnt = int(prev.pop("_cnt", 1))
            curr_cnt = int(curr.get("_cnt", 1))
            tot_cnt = prev_cnt + curr_cnt
            prev["end"] = int(curr["end"])
            prev["text"] = text[int(prev["start"]) : int(prev["end"])]
            prev["score"] = (float(prev["score"]) * prev_cnt + float(curr["score"]) * curr_cnt) / tot_cnt
            prev["_cnt"] = tot_cnt
        else:
            prev.pop("_cnt", None)
            merged.append(curr)
    merged[-1].pop("_cnt", None)
    return merged


def redact_pii_text(text: str, entities: Sequence[Mapping[str, Any]]) -> str:
    """Replace non-overlapping entity spans with `[LABEL]` placeholders."""
    if not entities:
        return text
    ordered = sorted(entities, key=lambda e: (int(e["start"]), int(e["end"])))
    parts: list[str] = []
    cursor = 0
    for ent in ordered:
        s = int(ent["start"])
        e = int(ent["end"])
        if s < cursor or s >= e:
            continue
        parts.append(text[cursor:s])
        parts.append(f"[{ent['label']}]")
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


@dataclass
class PIIValidator:
    """Deterministic regex/checksum/confidence post-processor guarding Head 3 redaction."""

    enabled: bool = True
    strict_gov_id: bool = False
    default_min_confidence: float = 0.50
    min_confidence: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_MIN_CONFIDENCE)
    )

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> "PIIValidator":
        cfg = load_config(config_path)
        val_cfg = cfg.get("pii_validation", {})
        merged_conf = dict(DEFAULT_MIN_CONFIDENCE)
        for k, v in (val_cfg.get("min_confidence") or {}).items():
            merged_conf[str(k).upper()] = float(v)
        return cls(
            enabled=bool(val_cfg.get("enabled", True)),
            strict_gov_id=bool(val_cfg.get("strict_gov_id", False)),
            default_min_confidence=float(val_cfg.get("default_min_confidence", 0.50)),
            min_confidence=merged_conf,
        )

    def threshold_for(self, label: str) -> float:
        return self.min_confidence.get(label.upper(), self.default_min_confidence)

    def validate_span(
        self,
        label: str,
        text: str,
        score: float = 1.0,
    ) -> tuple[bool, str]:
        """Validate a single predicted entity span; returns `(is_valid, reason)`."""
        if not self.enabled:
            return True, "validation_disabled"

        lbl = label.strip().upper()
        min_conf = self.threshold_for(lbl)
        if score < min_conf:
            return False, f"low_confidence({score:.2f}<{min_conf:.2f})"

        stripped = _strip_outer(text)
        if not stripped:
            return False, "empty_span"

        if lbl == "CREDIT_CARD":
            digits = [ch for ch in stripped if ch.isdigit()]
            if any(ch.isalpha() for ch in stripped):
                return False, "credit_card_contains_letters"
            if not (13 <= len(digits) <= 19):
                return False, f"credit_card_digit_len({len(digits)})"
            if not is_valid_luhn(stripped):
                return False, "failed_luhn_checksum"
            return True, "valid_luhn"

        if lbl == "IP_ADDRESS":
            return self._validate_ip(stripped)

        if lbl == "PHONE":
            return self._validate_phone(stripped)

        if lbl == "EMAIL":
            if _EMAIL_REGEX.match(stripped):
                return True, "valid_email"
            return False, "invalid_email_format"

        if lbl == "GOV_ID":
            return self._validate_gov_id(stripped)

        if lbl in {"PERSON", "ADDRESS", "PASSWORD"}:
            if not any(ch.isalnum() for ch in stripped):
                return False, "punctuation_only"
            return True, f"confidence_ok({score:.2f}>={min_conf:.2f})"

        if lbl == "API_KEY":
            if len(stripped) < 6 or not any(ch.isalnum() for ch in stripped):
                return False, "api_key_too_short"
            return True, "valid_api_key"

        if lbl == "FINANCIAL_ID":
            alnum_cnt = sum(ch.isalnum() for ch in stripped)
            if alnum_cnt < 5:
                return False, f"financial_id_too_short({alnum_cnt})"
            return True, "valid_financial_id"

        if lbl == "DOB":
            if len(stripped) < 4 or not any(ch.isdigit() for ch in stripped):
                return False, "dob_missing_digits"
            return True, "valid_dob"

        return True, "unconstrained_label"

    def _validate_ip(self, stripped: str) -> tuple[bool, str]:
        candidate = stripped
        host_port = _HOST_PORT_REGEX.match(candidate)
        if host_port and candidate.count(":") == 1:
            port = int(host_port.group(2))
            if not (0 <= port <= 65535):
                return False, f"invalid_port({port})"
            candidate = host_port.group(1)

        if candidate in BENIGN_IPS:
            return False, "Safe IPs"
        m = _IPV4_REGEX.match(candidate)
        if m:
            octets = m.groups()
            for oct_str in octets:
                if len(oct_str) > 1 and oct_str.startswith("0"):
                    return False, "ipv4_leading_zero"
                if int(oct_str) > 255:
                    return False, f"ipv4_octet_out_of_range({oct_str})"
            return True, "valid_ipv4"

        if ":" in candidate:
            try:
                ipaddress.IPv6Address(candidate)
                return True, "valid_ipv6"
            except ValueError:
                return False, "invalid_ipv6"

        return False, "invalid_ip_format"

    def _validate_phone(self, stripped: str) -> tuple[bool, str]:
        cleaned = _PHONE_EXT_SUFFIX_REGEX.sub("", stripped).strip()
        if not cleaned or not _PHONE_CHARS_REGEX.match(cleaned):
            return False, "invalid_phone_chars"
        if _DATE_LIKE_REGEX.match(cleaned):
            return False, "phone_looks_like_date"
        digits = [ch for ch in cleaned if ch.isdigit()]
        if not (7 <= len(digits) <= 15):
            return False, f"phone_digit_len({len(digits)})"
        if len(set(digits)) <= 1:
            return False, "phone_repeated_digits"
        return True, "valid_phone"

    def _validate_gov_id(self, stripped: str) -> tuple[bool, str]:
        body = _GOV_PREFIX_REGEX.sub("", stripped).strip()
        if re.match(r"^\d+\.\d+$", body):
            return False, "gov_id_decimal_number"
        alnum = [ch for ch in body if ch.isalnum()]
        digits = [ch for ch in body if ch.isdigit()]
        if len(alnum) < 5 or not digits:
            return False, "gov_id_too_short_or_no_digits"
        if len(digits) == len(alnum) and len(digits) <= 4:
            return False, f"gov_id_short_digits({len(digits)})"

        if self.strict_gov_id:
            compact = "".join(alnum).upper()
            if len(compact) == 10 and sum(c.isalpha() for c in compact) >= 5:
                if not _INDIAN_PAN_REGEX.match(compact):
                    return False, "invalid_indian_pan"
            elif len(digits) == 12 and len(digits) == len(alnum):
                if not is_valid_verhoeff("".join(digits)):
                    return False, "failed_aadhaar_verhoeff"
        return True, "valid_gov_id"

    def filter_entities(
        self, entities: Sequence[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split candidate entities into `(accepted, rejected)` with validation reasons."""
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for ent in entities:
            ent_copy = dict(ent)
            ok, reason = self.validate_span(
                label=str(ent_copy["label"]),
                text=str(ent_copy["text"]),
                score=float(ent_copy.get("score", 1.0)),
            )
            ent_copy["validation_reason"] = reason
            if ok:
                accepted.append(ent_copy)
            else:
                rejected.append(ent_copy)
        return accepted, rejected

    def filter_and_redact(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        """Validate candidate entities and redact ONLY validated spans in `text`."""
        accepted, rejected = self.filter_entities(entities)
        return accepted, rejected, redact_pii_text(text, accepted)


if __name__ == "__main__":
    validator = PIIValidator(strict_gov_id=True)
    smoke_cases = [
        ("CREDIT_CARD", "4532-0192-8831-4429", 0.92),  # Luhn valid
        ("CREDIT_CARD", "4532-0192-8831-4420", 0.92),  # Luhn invalid (tracking number)
        ("IP_ADDRESS", "203.0.113.45", 0.95),          # Valid IPv4
        ("IP_ADDRESS", "2.310.4.12", 0.95),            # Invalid IPv4 (310 > 255)
        ("PHONE", "+91 98765 43210", 0.91),            # Valid Indian phone
        ("PHONE", "2026", 0.95),                       # Year -> reject
        ("EMAIL", "alice.doe@acme.co.uk", 0.90),       # Valid email
        ("EMAIL", "@admin", 0.95),                     # Stray handle -> reject
        ("GOV_ID", "ABCDE1234F", 0.90),                # Valid PAN
        ("GOV_ID", "1234", 0.95),                      # Short digits -> reject
        ("PERSON", "Alice Johnson", 0.85),             # Above 0.70 -> accept
        ("PERSON", "Alice", 0.58),                     # Below 0.70 -> reject
    ]
    for lbl, txt, sc in smoke_cases:
        ok, reason = validator.validate_span(lbl, txt, sc)
        print(f"  {lbl:<12} | {txt!r:<22} | score={sc:.2f} -> {'KEEP' if ok else 'DROP'} ({reason})")
