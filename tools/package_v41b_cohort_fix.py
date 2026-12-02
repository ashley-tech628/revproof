"""Small DataHub patch for the V41 eligible-cohort count."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "span_editor/collect_repair_v41.py",
    "tools/run_v41_repair_datahub.sh",
    "research/v41_real_draft_repair.md",
)


def main():
    output = ROOT.parent / "revproof_v41b_cohort_fix.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            path = ROOT / name
            if name.endswith(".sh"):
                archive.writestr(name, path.read_bytes().replace(b"\r\n", b"\n"))
            else:
                archive.write(path, name)
    print(output)


if __name__ == "__main__":
    main()
