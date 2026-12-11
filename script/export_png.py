"""Export every PDF figure in ``script/output`` to PNG.

Each ``<name>.pdf`` becomes ``<name>.png`` in the same folder, with pdftoppm
(poppler). Converting from the PDF, rather than having every script also save
a PNG, keeps a single source for each figure.

Usage (after generating the figures):

    python script/export_png.py
    python script/export_png.py --dpi 600
"""

import argparse
import subprocess

from us_common import OUTPUT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    pdfs = sorted(OUTPUT.rglob("*.pdf"))
    for pdf in pdfs:
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(args.dpi), "-singlefile", str(pdf), str(pdf.with_suffix(""))],
            check=True,
        )
        print(f"  {pdf.with_suffix('.png').relative_to(OUTPUT)}")
    print(f"{len(pdfs)} figures exported to PNG ({args.dpi} dpi) in {OUTPUT}")


if __name__ == "__main__":
    main()
