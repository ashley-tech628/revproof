"""Manual V36c transfer audit. Suitable means usable transfer supervision.

It does not certify every unchanged league, nationality, or biographical fact.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


# 1-based positions in the independently sampled V36c audit.
# Labels inspect the old sentence, silver sentence, and cited table row.
JUDGMENTS = {
 1: ("suitable", "Named player joined Koper; old Sheriff relation removed."),
 2: ("suitable", "Hugill to Norwich; old QPR loan clause removed."),
 3: ("suitable", "Volkovi joined Zira; old Gabala club removed."),
 4: ("suitable", "Bloomfield to Hartlepool, marked released; old loan removed."),
 5: ("suitable", "Currie to Brechin City; old club removed."),
 6: ("suitable", "Zhestokov joined Akron; old club removed."),
 7: ("reject", "Destination is supported, but silver says 'for club Bristol City'."),
 8: ("suitable", "Farman to Carlisle; old club removed."),
 9: ("suitable", "Mogilevets joined Khimki; old club and its league qualifier removed."),
10: ("suitable", "Olav Oby joined KFUM; old club removed."),
11: ("suitable", "Cammy Bell to Queen's Park; old club removed."),
12: ("reject", "Destination supported, but silver says 'for club Luton Town'."),
13: ("suitable", "Omar Bogle to Charlton; old club and malformed qualifier removed."),
14: ("suitable", "George Boyd to Salford; old club removed."),
15: ("suitable", "Fedor Cernych joined Jagiellonia; old loan and club removed."),
16: ("suitable", "Ellis Chapman to Cheltenham; old club removed."),
17: ("suitable", "Josh Lillis to Barrow; old club removed."),
18: ("reject", "Destination supported, but silver says 'for club Bradford City'."),
19: ("suitable", "Wallace Duffy to Inverness; old club removed and punctuation repaired."),
20: ("suitable", "Hwang Il-su to Gyeongnam; old club removed."),
21: ("suitable", "Aynsley Pears to Blackburn; old club removed."),
22: ("suitable", "Akhmetov joined Kaisar; old club removed."),
23: ("suitable", "Lyle Taylor to Nottingham Forest; old club removed."),
24: ("suitable", "Jack Fitzwater to Livingston; old club removed."),
25: ("uncertain", "Old Mohamed Sylla versus row Mohamad Sylla; spelling variant needs identity check."),
26: ("suitable", "Tom Purrington to Bromley, marked released; old loan removed."),
27: ("suitable", "Luke McGee to Forest Green; old club removed."),
28: ("suitable", "Alfie May to Cheltenham; old club removed."),
29: ("uncertain", "Table gives Ella Rutherford to Charlton, but does not establish retained Bristol loan."),
30: ("suitable", "Ben Heneghan to AFC Wimbledon, marked released; old loan removed."),
31: ("suitable", "Grant Gillespie to Queen's Park; old Derry City relation removed."),
32: ("suitable", "Korey Smith to Swansea City; old club removed."),
33: ("suitable", "Erfan Zeneli joined AC Kajaani; old club removed."),
34: ("reject", "Destination supported, but silver introduces a duplicate '; ;' in the lead."),
35: ("suitable", "Andrei Khripkov joined Sokol Saratov; old club removed."),
36: ("reject", "Row marks Alex Fletcher released, but silver retains 'on loan from Plymouth'."),
37: ("suitable", "Will Mannion to Pafos; old club removed."),
38: ("suitable", "Robbie McKenzie to Gillingham; old club removed."),
39: ("suitable", "Matt Butcher to Accrington; old club removed."),
40: ("suitable", "Vladimir Rykov joined Ural; old club removed."),
41: ("suitable", "Eugeniu Cociuc joined Sabah; old club removed."),
42: ("suitable", "Roman Murtazayev joined Tobol; old club removed."),
43: ("suitable", "Emmanuel Boateng to Columbus; old club removed."),
44: ("suitable", "Varazdat Haroyan joined Tambov; old club removed."),
45: ("reject", "Destination supported, but silver says 'for club West Bromwich Albion'."),
46: ("suitable", "Vegard Forren joined Brann; old club removed."),
47: ("suitable", "Luke Matheson to Wolverhampton; old club removed."),
48: ("suitable", "Dylan Mottley-Henry to Bradford; old club removed."),
49: ("suitable", "Aleksei Skvortsov joined Orenburg; old club removed."),
50: ("suitable", "Yiu Ho Ming to Rangers; old club removed."),
}

# These retained claims are plausible but not proved by the single transfer row.
UNVERIFIED_QUALIFIERS = {2, 3, 8, 21, 29, 46, 50}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    if len(rows) != 50 or len({x["id"] for x in rows}) != 50 or set(JUDGMENTS) != set(range(1, 51)):
        raise ValueError("expected the fixed 50-row V36c audit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("sample_no", "id", "judgment", "reason", "retained_qualifier_unverified",
              "old_sentence", "silver_sentence", "previous_sentence", "next_sentence",
              "raw_evidence")
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for n, row in enumerate(rows, 1):
            label, reason = JUDGMENTS[n]
            writer.writerow({"sample_no": n, "id": row["id"], "judgment": label,
                             "reason": reason,
                             "retained_qualifier_unverified": n in UNVERIFIED_QUALIFIERS,
                             **{key: row[key] for key in fields if key in row}})
    print(dict(Counter(label for label, _ in JUDGMENTS.values())))


if __name__ == "__main__":
    main()
