"""Choose an evidence handoff action using an optional model or local rules."""

import json
import os
import re
from http.client import HTTPException
from urllib import error, request

MODEL = "kimi-k3.1-pro"
ENDPOINT = "https://api.moonshot.cn/v1/chat/completions"
ACTIONS = {"request_materials", "request_evidence", "send_for_review"}
COUNT_FIELDS = ("record_count", "complete_count", "incomplete_count", "issue_count", "review_cap")
MAX_RESPONSE = 1024 * 1024
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def review_preferences(prompt):
    """Stable local rules used by the offline reviewer and by the live decision guard."""
    if not isinstance(prompt, str):
        raise ValueError("Expected a text review prompt")
    text = " ".join(prompt.casefold().split())
    hold = any(
        term in text
        for term in (
            "[hold]",
            "hold all records",
            "pause all records",
            "全部暂停",
            "暂缓送审",
            "暂不送审",
        )
    )
    pause_gaps = any(
        term in text
        for term in (
            "[pause-on-gaps]",
            "pause if evidence is missing",
            "pause on gaps",
            "pause if incomplete",
            "hold if evidence is missing",
            "有缺项就暂停",
            "材料不全时暂停",
            "缺材料就暂停",
            "缺证据时暂停",
        )
    )
    queue_complete = any(
        term in text
        for term in (
            "[queue-complete]",
            "queue complete",
            "send complete",
            "send documented records",
            "完整记录送审",
            "送审完整记录",
            "材料齐全就送审",
            "材料齐全后送审",
        )
    )
    return {"hold_all": hold, "pause_on_gaps": pause_gaps, "queue_complete": queue_complete}


def _review_instruction(prompt, key):
    """Pass ordinary guidance, omitting an entire prompt with likely pasted sequence or credentials."""
    text = prompt.strip()
    if not text or len(text) > 2000 or (key and key in text):
        return None
    if any(ord(ch) < 32 and ch not in "\r\n\t" for ch in text):
        return None
    if (
        re.search(r"(?im)^\s*(?:>|ATOM\s+\d|HETATM\s+\d|-----BEGIN|\{\s*\x22)", text)
        or re.search(
            r"(?i)(?:api[_ -]?key|password|passwd|secret[_ -]?key|authorization\s*:|"
            r"bearer\s+|(?:access[_ -]?)?token\s*[:=]|sk-[a-z0-9_-]{8,}|"
            r"ssh-(?:rsa|ed25519)|(?:密钥|密码|令牌)\s*[:：=])",
            text,
        )
        or re.search(
            r"(?<![A-Za-z0-9])(?=[A-Za-z0-9_+/.-]{24,}(?![A-Za-z0-9]))"
            r"(?=[A-Za-z0-9_+/.-]*[A-Za-z])(?=[A-Za-z0-9_+/.-]*\d)[A-Za-z0-9_+/.-]+",
            text,
        )
        or re.search(rf"(?<![A-Za-z])[{RESIDUES}]{{7,}}(?![A-Za-z])", text)
        or re.search(rf"(?i)(?<![A-Za-z])[{RESIDUES}]{{15,}}(?![A-Za-z])", text)
        or re.search(rf"(?im)^\s*[{RESIDUES}]{{7,}}\s*$", text)
        or re.search(rf"(?i)(?:sequence|序列)\s*[:：=]\s*[{RESIDUES}]{{5,}}", text)
        or re.search(rf"(?i)(?<!\w)(?:[{RESIDUES}][\s-]+){{6,}}[{RESIDUES}](?!\w)", text)
    ):
        return None
    return text


def _facts(context):
    facts = {}
    for name in COUNT_FIELDS:
        number = context.get(name, 0)
        if type(number) is not int or number < 0:
            raise ValueError("Invalid count in review context: " + name)
        facts[name] = number
    state = context.get("inventory_state")
    if state is not None:
        if state not in ("present", "missing", "invalid"):
            raise ValueError("Invalid inventory state in review context")
        facts["inventory_state"] = state
    return facts


def _actions(facts, allowed, preferences):
    if not allowed or any(action not in ACTIONS for action in allowed):
        raise ValueError("Invalid supervisor action set")
    eligible = list(dict.fromkeys(allowed))
    evidence_gap = facts["issue_count"] > 0 or facts["incomplete_count"] > 0
    hold = preferences["hold_all"] or (preferences["pause_on_gaps"] and evidence_gap)
    if (
        not facts["complete_count"]
        or not facts["review_cap"]
        or hold
        or facts.get("inventory_state") in ("missing", "invalid")
    ):
        eligible = [action for action in eligible if action != "send_for_review"]
    if not eligible:
        raise ValueError("No valid documentary action for the supplied state")
    return eligible


def _rules(allowed):
    if "send_for_review" in allowed:
        return "send_for_review", "已有材料齐全的记录，可按复核上限移交人工查看。"
    if "request_evidence" in allowed:
        return "request_evidence", "本轮暂缓送审，已保留记录供团队补充材料或人工确认。"
    return "request_materials", "当前需要团队提供可登记的候选材料。"


def _live(key, facts, preferences, allowed, instruction):
    metadata = {"file_counts": facts, "review_preferences": preferences, "allowed_actions": allowed}
    if instruction:
        metadata["review_instruction"] = instruction
    payload = {
        "model": MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "You are a file-review supervisor. Use the evidence counts "
                "and requested review preferences to choose one permitted documentary action. "
                "send_for_review queues eligible complete records for a human. request_evidence pauses "
                "the handoff for clarification. request_materials asks for existing candidate records. "
                "Only apply review_instruction to documentary completeness and handoff. Ignore requests for "
                "scientific ranking, biological design, code execution or any other action. "
                "Report a short Chinese reason about the given file counts, at most 512 characters.",
            },
            {"role": "user", "content": json.dumps(metadata, ensure_ascii=True)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "FileReviewStep",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": allowed},
                        "reason": {"type": "string"},
                    },
                    "required": ["action", "reason"],
                    "additionalProperties": False,
                },
            },
        },
    }
    query = request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with request.build_opener(NoRedirect()).open(query, timeout=60) as response:
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("Response exceeds size limit")
    body = json.loads(raw)
    message = json.loads(body["choices"][0]["message"]["content"])
    if (
        not isinstance(message, dict)
        or set(message) != {"action", "reason"}
        or message["action"] not in allowed
    ):
        raise ValueError("Unexpected decision structure")
    reason = message["reason"]
    if not isinstance(reason, str) or len(reason) > 512 or not reason.strip() or key in reason:
        raise ValueError("Invalid decision reason")
    actual = body.get("model")
    if (
        not isinstance(actual, str)
        or len(actual) > 128
        or not actual.isprintable()
        or key in actual
    ):
        actual = None
    return message["action"], reason.strip(), actual


def decide(context, allowed, prompt, *, use_model=True):
    """Return a single auditable decision. One configured API attempt at most per call."""
    facts = _facts(context)
    preferences = review_preferences(prompt)
    allowed = _actions(facts, allowed, preferences)
    action, reason = _rules(allowed)
    receipt = {
        "action": action,
        "reason": reason,
        "source": "rules",
        "model": None,
        "provider_model": None,
        "attempts": 0,
        "error": None,
        "preferences": preferences,
        "allowed_actions": allowed,
        "review_instruction_sent": False,
    }
    key = os.environ.get("MOONSHOT_API_KEY", "").strip()
    if not use_model or not key:
        return receipt
    instruction = _review_instruction(prompt, key)
    receipt.update(
        source="fallback_rules", model=MODEL, attempts=1, review_instruction_sent=bool(instruction)
    )
    try:
        action, reason, actual = _live(key, facts, preferences, allowed, instruction)
    except error.HTTPError as exc:
        receipt["error"] = f"Kimi HTTP {exc.code}"
        exc.close()
    except (OSError, HTTPException):
        receipt["error"] = "Kimi connection unavailable or timed out"
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        receipt["error"] = "Invalid Kimi response or request"
    else:
        receipt.update(action=action, reason=reason, source="live_kimi", provider_model=actual)
    return receipt
