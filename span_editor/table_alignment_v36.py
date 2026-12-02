"""Conservative FRUIT table-row alignment for evidence serialization.

An aligned header/value pair is a formatting observation, not a verified
subject–relation–value fact or proof that the silver edit is supported.
"""

import re


DECORATION = re.compile(r"^(?:\s*|[-–—]+|(?:style|align|bgcolor)\s*=.*)$", re.I)


def align_table_row(item):
    if "[HEADER]" not in item or "[ROW]" not in item:
        return {"status": "not_table", "fields": []}
    before, rest = item.split("[HEADER]", 1)
    header, row = rest.split("[ROW]", 1)
    header_parts = [part.strip() for part in header.split("[COL]")]
    row_parts = [part.strip() for part in row.split("[COL]")]
    if not DECORATION.fullmatch(header_parts[0]) or not DECORATION.fullmatch(row_parts[0]):
        return {"status": "unmarked_first_cell", "fields": [],
                "title": before.strip()}
    names, values = header_parts[1:], row_parts[1:]
    if len(names) != len(values):
        return {"status": "ragged_columns", "fields": [],
                "title": before.strip(), "header_count": len(names),
                "value_count": len(values)}
    if not names or any(not name for name in names):
        return {"status": "missing_header", "fields": [],
                "title": before.strip()}
    return {"status": "aligned", "title": before.strip(),
            "fields": [{"header": name, "value": value}
                       for name, value in zip(names, values)]}
