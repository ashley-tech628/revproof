"""Reproduce the manual, evidence-only V36 sample review.

This review uses only the exported old sentence, silver sentence and one cited
item. Missing article context makes some cases undecidable. Judgments are
screening decisions for training, not a factuality benchmark.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from span_editor.relation_gate_v36 import relation_gate


# The numbered keys are positions in the deterministic 50-row audit sample.
JUDGMENTS = {
  1: ("uncertain", "Wigan is only the transfer-table title; Club cell says Toronto. Transfer direction needs context."),
  2: ("reject", "Row lists Thiago Papel, not Thiago Santos de Melo; club match alone is spurious."),
  3: ("support", "Player and To columns directly name Diagouraga and Morecambe."),
  4: ("support", "Fukuoka roster names Balentien."),
  5: ("support", "Nykøbing current squad lists Egestorp."),
  6: ("uncertain", "Old sentence omits club identity; member list cannot establish which club without context."),
  7: ("support", "Marino explicitly hired as SPAL manager."),
  8: ("support", "Damien English explicitly appointed to the new office in July 2020."),
  9: ("uncertain", "Filmography links actor to show and role, but lead status is not explicit."),
 10: ("support", "Municipality, administrative centre and county align in one row."),
 11: ("uncertain", "See-also item supports spelling, not the full community description."),
 12: ("support", "Team and captain columns link Ankaraspor and Beykan Şimşek."),
 13: ("support", "Evidence explicitly calls US 80/SR 17/SR 26 the current southern terminus; the planned extension is separate."),
 14: ("uncertain", "Church table is captioned Hemne; Heim municipality requires inference from page title."),
 15: ("support", "Row comments say site is also an Historic Site."),
 16: ("support", "Club and player cells link Bankhai United and Moreira."),
 17: ("reject", "Evidence about Kalanaur's distance from Gurdaspur does not justify deleting Gurdaspur's border distance."),
 18: ("uncertain", "Old sentence omits team name; relegation list needs article antecedent and row interpretation."),
 19: ("reject", "Candidate table identifies Shyne as UDP candidate and Michael as incumbent; it does not say who won."),
 20: ("reject", "See-also list names S70 and S700 but gives no manufacturing/marketing relation."),
 21: ("reject", "Evidence says southbound; silver changes northbound stop."),
 22: ("support", "Ineya and Arulnidhi co-starred in the cited film; spelling correction supported."),
 23: ("uncertain", "Evidence gives Igor's league but does not support retaining the Hapoel Haifa club relation."),
 24: ("reject", "A match venue in Wigan does not establish the opposing club's base or justify removing founding."),
 25: ("support", "Jeff Linder explicitly hired as Wyoming head coach."),
 26: ("support", "Goalkeeper John Hall is associated with Croydon Kings in the league source."),
 27: ("support", "Fedje municipality, centre and Vestland county align in one row."),
 28: ("uncertain", "Old 'It' has no subject; tourism list alone does not establish region membership."),
 29: ("reject", "Evidence says he joined after a loan spell; silver states he is on loan from Ajax."),
 30: ("support", "Film row links Baagyavathi and Tamil language."),
 31: ("support", "Team and captain columns link Phrae United and Pichitphong."),
 32: ("uncertain", "Loans-out title conflicts with a 'From: Brechin City' cell; direction needs checking."),
 33: ("uncertain", "Crash wording supported, but evidence says five died immediately while silver retains six killed."),
 34: ("support", "Cited volume title and author support the insertion."),
 35: ("support", "Evidence explicitly names the two municipalities."),
 36: ("support", "Josh Windass, transfers out and To Sheffield Wednesday align."),
 37: ("support", "Andrei Khripkov and Joined Sokol Saratov align."),
 38: ("uncertain", "Old 'He' lacks identity; row lists several players in V-Varen Nagasaki."),
 39: ("reject", "See-also list names temple and fort but does not establish they are next to each other."),
 40: ("uncertain", "Past national-team squad supports past participation; current membership is unclear."),
 41: ("support", "Metropolitan list uses Kyiv for Peter's office; this is a spelling update."),
 42: ("support", "Ben Chrisene and To Aston Villa align in transfer row."),
 43: ("support", "Players-out table names Herrera and Puebla with fee, supporting removal of old loan clause."),
 44: ("support", "Filmography names Thure Lindhardt as August in Princess."),
 45: ("reject", "Evidence about Cream Holdings and EDM does not state Creamfields' genre."),
 46: ("uncertain", "Old 'The team' has no identity; league member list requires article antecedent."),
 47: ("support", "Unit introduction identifies Naval Party 1022 as maintaining the base."),
 48: ("reject", "Ring Road connecting several highways does not establish the claimed route endpoints."),
 49: ("uncertain", "Old 'It' has no identity; arms conduit is weaker than the asserted organization association."),
 50: ("support", "Current Odense squad names Rikke Iversen."),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(data) != 50 or set(JUDGMENTS) != set(range(1, 51)):
        raise ValueError("expected the fixed 50-row audit sample")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("sample_no", "id", "kind", "proxy",
            "judgment", "reason", "gate_accept", "gate_reason",
            "old_sentence", "silver_sentence", "raw_evidence"))
        writer.writeheader()
        for n, item in enumerate(data, 1):
            judgment, reason = JUDGMENTS[n]
            gate_accept, gate_reason = relation_gate(
                item["old_sentence"], item["silver_sentence"], item["raw_evidence"])
            writer.writerow({"sample_no": n, "id": item["id"],
                             "kind": item["stratum"]["kind"],
                             "proxy": item["stratum"]["old_relation_removed_proxy"],
                             "judgment": judgment, "reason": reason,
                             "gate_accept": gate_accept, "gate_reason": gate_reason,
                             "old_sentence": item["old_sentence"],
                             "silver_sentence": item["silver_sentence"],
                             "raw_evidence": item["raw_evidence"]})
    print(dict(Counter(JUDGMENTS[n][0] for n in JUDGMENTS)))


if __name__ == "__main__":
    main()
