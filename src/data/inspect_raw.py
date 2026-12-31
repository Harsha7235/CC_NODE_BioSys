"""Inspect raw datasets without modifying them. Run from the project root."""
from collections import Counter
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")


def inspect_dream4():
    print("\n=== DREAM4 Size 10 ===")
    base = RAW / "dream4_10" / "extracted"
    files = [p for p in base.rglob("*") if p.is_file() and "Size 10" in p.parts]
    for p in sorted(files):
        print(f"{p.parent.name:28s} {p.name:55s} {p.stat().st_size:>10,d} bytes")
    print("\nFirst 3 lines of each .tsv:")
    for p in sorted(files):
        if p.suffix == ".tsv":
            print(f"\n--- {p.name}")
            with open(p, encoding="utf-8", errors="replace") as fh:
                for _ in range(3):
                    print(fh.readline().rstrip())


def inspect_irma():
    print("\n=== IRMA ===")
    xls = next(RAW.glob("irma/*.xls"), None)
    if xls is None:
        print("No .xls found")
        return
    sheets = pd.read_excel(xls, sheet_name=None, header=None)
    for name, df in sheets.items():
        print(f"{name!r:40s} shape={df.shape}")
    print("\nFirst rows of 'Switch-on 1':")
    print(sheets["Switch-on 1"].head(6).to_string())


def inspect_gse57872():
    print("\n=== GSE57872 ===")
    gz = next(RAW.glob("gse57872_optional/*.txt.gz"), None)
    if gz is None:
        print("No GSE57872 file found")
        return
    df = pd.read_csv(gz, sep="\t", index_col=0)
    print("genes x cells:", df.shape)
    print("first genes:", list(df.index[:5]))
    print("cells per patient prefix:", dict(Counter(c.split("_")[0] for c in df.columns)))
    print("value range:", float(df.min().min()), "to", float(df.max().max()))
    print("missing fraction:", float(df.isna().mean().mean()))
    floor = df.min().min()
    print("fraction at minimum (floor) value:", float((df == floor).values.mean()))


if __name__ == "__main__":
    inspect_dream4()
    inspect_irma()
    inspect_gse57872()
