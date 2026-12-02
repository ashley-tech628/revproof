"""Manual review of the fresh V36b training audit, using only cited evidence.

Labels judge whether the *replacement sentence* is a suitable supervised
target. Unchanged background facts are not independently verified unless
the cited evidence directly contradicts them. This is a training audit, not
an independent test set or an estimate of factual accuracy.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


# 1-based positions in the deterministic V36b audit; no model scores used.
JUDGMENTS = {
 1: ("support", "Mounties row explicitly lists Bulldogs as feeder affiliation since 2021."),
 2: ("uncertain", "Row gives Hov as administrative centre and Innlandet, but municipality Name is blank."),
 3: ("support", "Jack Evans is listed with Pafos FC from 2020."),
 4: ("support", "Houston Dash acquired Megan Oyster from Reign FC."),
 5: ("support", "Previous sentence resolves Lopes to Ramon Lopes, listed under Khor Fakkan."),
 6: ("reject", "Evidence supports transfer, but silver sentence says 'plays for as a winger'."),
 7: ("reject", "Evidence supports Nea Salamina, but replacement sentence lacks terminal punctuation."),
 8: ("support", "Source directly says this film was directed and produced by Mervyn LeRoy."),
 9: ("reject", "Evidence says Edendale is near Pietermaritzburg, not 10 km from it."),
10: ("support", "Municipality Name and County columns align Vestre Slidre with Innlandet."),
11: ("support", "Administrative centre and County columns align Segalstad bru with Innlandet."),
12: ("reject", "Evidence says Acting Gauleiter in 1935; silver attaches it to the final month in 1945."),
13: ("support", "Team and Captain columns align Ankaraspor and Beykan Simsek."),
14: ("support", "Released-player row explicitly says Sergey Lynko joined Krumkachy Minsk."),
15: ("support", "Cited text directly identifies John Borger as a former Calgary centre."),
16: ("support", "Trade note says Marco Scandella was sent to St. Louis."),
17: ("support", "Cited text explicitly places Zeya reserve at the range junction."),
18: ("support", "Wylam is explicitly listed as a civil parish in Northumberland."),
19: ("uncertain", "Action-comedy source supports new genre but does not justify dropping crime/black comedy."),
20: ("support", "Source identifies Sitapur City Junction as being in India."),
21: ("support", "Transfers-out row explicitly sends Dylan Mottley-Henry to Bradford City."),
22: ("support", "Shandong Heroes row lists Lester Hudson."),
23: ("support", "Cited introduction gives exact film title Dead Snow 2: Red vs. Dead."),
24: ("uncertain", "Source discusses SARS-CoV-2 antibody tests, but does not directly support this example list."),
25: ("reject", "2018 award shortlist does not establish Heart of Midlothian's 2020 league."),
26: ("support", "Players-out row sends Lee Kilday to Queen's Park."),
27: ("support", "League note says Skallagrimur signed Sanja Orozovic from KR."),
28: ("support", "Source explicitly calls Cove Rangers a Scottish League One club."),
29: ("uncertain", "2020 top-scorer row links Waterman to club but may not justify 'most recently'."),
30: ("uncertain", "Source uses Kyiv for a venue involving the singer; birthplace spelling is indirect."),
31: ("support", "Source explicitly lists Atlas Weekend in Kyiv."),
32: ("support", "Released-player row explicitly says Zhestokov joined Akron Tolyatti."),
33: ("support", "Transfers-out row sends Wordsworth to Barnet."),
34: ("uncertain", "Old article names Louise Ewonde Epassi, row lists Louis Ewonde; identity needs checking."),
35: ("support", "Ferencvarosi current squad explicitly lists Julia Behnke."),
36: ("support", "Women's Super League club list includes Aston Villa for the stated season."),
37: ("support", "Alumni list explicitly names Travis Fulgham with Philadelphia Eagles."),
38: ("support", "MP list names David Simmonds for this constituency since 2019."),
39: ("reject", "Cited roster explicitly has Tyler Crapigna at Toronto, contradicting Montreal."),
40: ("support", "MKS Lublin current squad lists Marina Razum."),
41: ("uncertain", "Match report suggests Drew Moor scored for Colorado but does not state team affiliation."),
42: ("reject", "Source says Leeds move was a loan; silver omits loan and says 'plays as a or'."),
43: ("support", "Route description explicitly puts Santa Maria in Dota canton, San Jose province."),
44: ("reject", "Overseas-operations list names Canal+ Afrique but does not equate it with CanalSat Afrique."),
45: ("support", "Transfers-out row sends Emmanuel Boateng to Columbus Crew."),
46: ("reject", "County row says Viken; silver retains stale Akershus as 'in Akershus in Viken'."),
47: ("reject", "Evidence supports Talleres, but silver says 'plays as a goalkeeper who plays'."),
48: ("support", "Cited introduction explicitly names both protected areas."),
49: ("support", "Alumni list directly names Raquel Rodriguez with Portland Thorns."),
50: ("support", "Source explicitly says Israel Katz became Minister of Finance in May 2020."),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 50 or set(JUDGMENTS) != set(range(1, 51)):
        raise ValueError("expected the fixed 50-row V36b sample")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ("sample_no", "id", "judgment", "reason", "kind", "old_relation_proxy",
                  "previous_sentence", "old_sentence", "silver_sentence",
                  "next_sentence", "raw_evidence")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for n, row in enumerate(rows, 1):
            label, reason = JUDGMENTS[n]
            writer.writerow({"sample_no": n, "id": row["id"], "judgment": label,
                             "reason": reason, "kind": row["stratum"]["kind"],
                             "old_relation_proxy": row["stratum"]["old_relation_removed_proxy"],
                             **{name: row[name] for name in fields if name in row}})
    print(dict(Counter(label for label, _ in JUDGMENTS.values())))


if __name__ == "__main__":
    main()
