"""High precision surface gate for a short FRUIT sentence training pilot.

This is a curation heuristic, not an entailment or factual support classifier.
It intentionally drops many valid examples to avoid obvious relation errors.
"""

import re
from difflib import SequenceMatcher

from span_editor.table_alignment_v36 import align_table_row


WORD = re.compile(r"[a-z0-9]+")
STOP = set("a an the of in on at for to and or by as is was are were from "
           "with who that this his her its it he she they into after before".split())
SUBJECT_HEADERS = re.compile(r"^(?:player(?: \d+)?|name|captain|adm\.? center|"
                             r"church name|site|club|team)$", re.I)
VALUE_HEADERS = re.compile(r"^(?:to|joined|club|team|county|comments|"
                           r"location of the church|role|type)$", re.I)
BAD_SECTIONS = re.compile(r"\b(?:see also|past squads|candidates by district)\b", re.I)
PRESENT = re.compile(r"\b(?:currently|current|plays?|is|are|represents?|since)\b", re.I)


def words(text):
    return set(WORD.findall(text.casefold())) - STOP


def old_subject(old):
    # The lead noun phrase is normally the subject in FRUIT lead sentences.
    if re.match(r"\s*(?:it|he|she|they|this|that)\b", old, re.I):
        return []
    lead = re.split(r"\s*\(|\b(?:is|was|are|were|plays?|played|has|had|joined|signed)\b",
                    old, maxsplit=1, flags=re.I)[0]
    parts = [x for x in WORD.findall(lead.casefold()) if x not in STOP]
    if not parts or parts[0] in {"form", "formed", "film", "show", "team", "club"}:
        return []
    return parts[:5]


def same_subject(subject, text):
    other = WORD.findall(text.casefold())
    if not subject or not other:
        return False
    if len(subject) == 1:
        return subject[0] in other and len(subject[0]) >= 3
    def near(a, b):
        return a == b or (min(len(a), len(b)) >= 3 and a[:3] == b[:3] and
                          (a.startswith(b) or b.startswith(a) or
                           SequenceMatcher(None, a, b).ratio() >= .67))
    # Two name parts, with a terminal name part present. This permits
    # Ben/Benjamin and Josh/Joshua without equating Thiago Papel and Melo.
    matches = [(i, j) for i, a in enumerate(subject) for j, b in enumerate(other)
               if near(a, b)]
    return (len({i for i, _ in matches}) >= 2 and
            any(i >= len(subject) - 2 for i, _ in matches))


def relation_gate(old, new, evidence):
    """Return (accepted, reason) for the cited evidence used in training."""
    subject = old_subject(old)
    novel = words(new) - words(old)
    if not novel:
        return False, "no_novel_content"
    if BAD_SECTIONS.search(evidence):
        return False, "weak_or_historical_section"
    if re.search(r"\bnorthbound\b", new, re.I) and re.search(
            r"\bsouthbound\b", evidence, re.I) and not re.search(
            r"\bnorthbound\b", evidence, re.I):
        return False, "opposite_direction"
    if re.search(r"\bsouthbound\b", new, re.I) and re.search(
            r"\bnorthbound\b", evidence, re.I) and not re.search(
            r"\bsouthbound\b", evidence, re.I):
        return False, "opposite_direction"
    if re.search(r"\bon loan\b", new, re.I) and re.search(
            r"\bafter (?:his |her |the )?loan spell\b", evidence, re.I):
        return False, "expired_loan"
    old_numbers = set(re.findall(r"\d+(?:[.,/–-]\d+)*", old))
    new_numbers = set(re.findall(r"\d+(?:[.,/–-]\d+)*", new))
    if (old_numbers - new_numbers) and not (new_numbers - old_numbers):
        return False, "deleted_number_without_replacement"
    aligned = align_table_row(evidence)
    if aligned["status"] == "aligned":
        fields = aligned["fields"]
        identities = [f for f in fields if SUBJECT_HEADERS.match(f["header"])
                      and same_subject(subject, f["value"])]
        if not identities:
            return False, "table_subject_not_aligned"
        values = [f for f in fields if VALUE_HEADERS.match(f["header"])
                  and f not in identities and
                  novel <= (words(f["value"]) | words(f["header"]))]
        if not values:
            return False, "table_target_not_in_value_column"
        return True, "explicit_table_pair"
    if "[HEADER]" in evidence:
        return False, "unaligned_table"
    # Unheaded rows lack column semantics; retain only explicit prose or roster
    # entries with the article's entity in the title and subject in the body.
    page, _, body = evidence.partition(" ")
    if not same_subject(subject, body):
        return False, "prose_subject_not_in_body"
    if novel <= words(body):
        return True, "subject_and_target_in_body"
    if (novel <= words(page.replace("_", " ")) and
            re.search(r"\b(?:current squad|current roster players)\b", body, re.I)):
        return True, "roster_subject_on_target_page"
    if (novel <= (words(page.replace("_", " ")) | words(body)) and
            (re.search(r"\b(?:appointed|hired|maintained by)\b", body, re.I)
             or "[ROW]" in body)):
        return True, "explicit_relation_across_title_and_body"
    return False, "target_only_in_title_or_unrelated"
