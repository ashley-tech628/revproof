"""Inference-only, typed evidence branches for complete FRUIT sentence edits."""

import json
import re

from fruit_local import collapse
from span_editor.table_alignment_v36 import align_table_row
from span_editor.v2_augmentation import serialize_fields


NUMBER = re.compile(r"\d[\d,./-]*")
OLD_RELATION = re.compile(
    r"\bon loan from\s+[^,.;]+|\bin\s+(?:the\s+)?(?:[A-Z][\w-]*\s+){0,3}"
    r"(?:League|Liga|Division|Championship|Premiership)(?:\s+\d+)?\b", re.I)
HEADER_CONTEXT = {
    "team": r"\b(?:team|club|plays? for|joined)\b",
    "club": r"\b(?:team|club|plays? for|joined)\b",
    "party": r"\bparty\b",
    "population": r"\bpopulation\b",
    "score": r"\b(?:score|points?|goals?)\b",
    "date": r"\b(?:date|dated|on|since)\b",
    "year": r"\b(?:year|in|since)\b",
    "place": r"\b(?:place|in|at|located)\b",
    "location": r"\b(?:place|in|at|located)\b",
}


def splice_sentence(source, location, sentence, branch, plan=None):
    """Copy the article outside one sentence; no silver fields are needed."""
    i, e = location["sentence_index"], location["evidence_id"]
    sentences, evidence = source["source_sentences"], source["evidence_items"]
    if not (0 <= i < len(sentences) and 0 <= e < len(evidence) and evidence[e]
            and isinstance(sentence, str) and sentence.strip() and "\n" not in sentence
            and len(sentence) <= max(350, len(sentences[i]) + 100)):
        return None
    sentence = sentence.strip()
    if sentence == sentences[i]:
        return None
    full = collapse(" ".join([*sentences[:i], sentence, *sentences[i + 1:]]))
    return {"branch": branch, "location": {k: location[k] for k in
            ("sentence_index", "start", "end", "evidence_id")},
            "replacement": sentence, "full": full, "plan": plan or {}}


def table_candidates(source, location):
    """Copy a cell only when its column and the old span unambiguously align."""
    i, a, b, e = (location[k] for k in
                  ("sentence_index", "start", "end", "evidence_id"))
    old = source["source_sentences"][i]
    if not 0 <= a < b <= len(old):
        return []
    marked = old[a:b].strip()
    evidence = source["evidence_items"][e]
    aligned = align_table_row(evidence)
    if not marked or len(marked) > 80:
        return []
    # Transfer tables use directional From/To columns rather than a generic
    # Team column. Reuse the subject/direction checks from the audited V37 plan.
    from span_editor.evidence_plan_v37 import plan_transfer, revise_sentence
    transfer, _ = plan_transfer(old, evidence)
    if (transfer and transfer.get("origin") and
            marked.casefold() == transfer["origin"].casefold() and
            re.search(r"\b(?:plays? for|joined|with|at)\s*$", old[:a], re.I)):
        destination = transfer["destination"]
        sentence = old[:a] + destination + old[b:]
        copied = splice_sentence(source, location, sentence, "table_copy",
                                 {"column": "To", "new_value": destination,
                                  "old_fact": marked, "evidence_id": e})
        repaired, audit = revise_sentence(old, sentence, evidence)
        results = [copied] if copied else []
        if audit["status"] == "revised":
            extra = splice_sentence(source, location, repaired,
                                    "table_relation_repair", audit)
            if extra and (copied is None or extra["full"] != copied["full"]):
                results.append(extra)
        return results
    if aligned["status"] != "aligned":
        return []
    fields = aligned["fields"]
    # A title or separate subject cell must anchor the row to the old sentence.
    anchors = [aligned["title"], *[f["value"] for f in fields
                if re.search(r"\b(?:name|player|subject)\b", f["header"], re.I)]]
    if not any(x and len(x) >= 4 and x.casefold() in old.casefold()
               for x in anchors):
        return []
    context = old[:a] + " " + old[b:]
    matches = []
    for field in fields:
        header, value = field["header"].strip(), field["value"].strip()
        if not value or len(value) > 80 or value.casefold() == marked.casefold():
            continue
        header_words = set(re.findall(r"[a-z]+", header.casefold()))
        cues = [pattern for word, pattern in HEADER_CONTEXT.items()
                if word in header_words]
        if len(cues) != 1 or not re.search(cues[0], context, re.I):
            continue
        if bool(NUMBER.search(marked)) != bool(NUMBER.search(value)):
            continue
        matches.append((header, value))
    if len(matches) != 1:
        return []
    header, value = matches[0]
    sentence = old[:a] + value + old[b:]
    result = splice_sentence(source, location, sentence, "table_copy",
                             {"column": header, "new_value": value,
                              "old_fact": marked, "evidence_id": e})
    return [result] if result else []


def prose_messages(source, location):
    i, a, b, e = (location[k] for k in
                  ("sentence_index", "start", "end", "evidence_id"))
    old = source["source_sentences"][i]
    evidence = serialize_fields(source["evidence_items"][e])
    return [{"role": "system", "content":
             "Update one sentence from newer evidence. Return JSON only with keys "
             "old_relation, new_relation, new_sentence. Copy unrelated facts. "
             "old_relation must be a literal substring of the old sentence; "
             "new_relation must be a literal substring of the evidence. "
             "Remove an obsolete current relation, but preserve historical facts. "
             "If no supported update exists, use null for all three values."},
            {"role": "user", "content":
             f"Old sentence: {old[:a]}<edit>{old[a:b]}</edit>{old[b:]}\n"
             f"New evidence ({e}): {evidence}"}]


def parse_prose(source, location, raw):
    """Fail closed on malformed plans, unsupported new facts, or retained old facts."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    try:
        plan = json.loads(text)
    except (TypeError, ValueError):
        return None, "invalid_json"
    if not isinstance(plan, dict) or set(plan) != {
            "old_relation", "new_relation", "new_sentence"}:
        return None, "invalid_schema"
    if all(plan[k] is None for k in plan):
        return None, "keep"
    if not all(isinstance(plan[k], str) and plan[k].strip() for k in plan):
        return None, "invalid_plan"
    old = source["source_sentences"][location["sentence_index"]]
    evidence = serialize_fields(source["evidence_items"][location["evidence_id"]])
    stale, fresh, sentence = (plan[k].strip() for k in
                              ("old_relation", "new_relation", "new_sentence"))
    if re.search(r"</?edit>", sentence, re.I):
        return None, "markup_leaked"
    if (len(stale) < 3 or len(fresh) < 3 or len(fresh) > 100 or
            stale.casefold() not in old.casefold() or
            fresh.casefold() not in evidence.casefold() or
            fresh.casefold() not in sentence.casefold()):
        return None, "ungrounded_plan"
    if stale.casefold() in sentence.casefold() and stale.casefold() != fresh.casefold():
        return None, "old_fact_retained"
    result = splice_sentence(source, location, sentence, "prose_plan", plan)
    return (result, "valid") if result else (None, "unchanged_or_invalid")


def comparison_text(source, candidate):
    """The ranker sees old claim, cited evidence, complete edit, and old residue."""
    loc = candidate["location"]
    old = source["source_sentences"][loc["sentence_index"]]
    evidence = serialize_fields(source["evidence_items"][loc["evidence_id"]])
    stale = candidate.get("plan", {}).get("old_relation") or old[loc["start"]:loc["end"]]
    residue = bool(stale and stale.casefold() in candidate["replacement"].casefold())
    old_clauses = [match.group(0) for match in OLD_RELATION.finditer(old)]
    retained = [part for part in old_clauses
                if part.casefold() in candidate["replacement"].casefold()]
    return (f"Old sentence: {old[:300]}\nEvidence: {evidence[:650]}\n"
            f"Proposed sentence: {candidate['replacement'][:350]}\n"
            f"Old fact: {stale[:100]}\nOld fact retained: {residue}\n"
            f"Other old relation clauses retained: {retained[:3]}\n"
            f"Candidate origin: {candidate['branch']}")


def choose_with_margin(scores, margin):
    """Index zero is always KEEP BASELINE; uncertain scores preserve it."""
    if not scores:
        raise ValueError("empty candidate group")
    best = max(range(1, len(scores)), key=lambda j: scores[j], default=0)
    return best if best and scores[best] > scores[0] + margin else 0
