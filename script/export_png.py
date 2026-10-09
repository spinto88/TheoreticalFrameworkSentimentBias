"""Exporta a PNG todas las figuras PDF de ``script/output``.

Cada ``<nombre>.pdf`` se convierte en ``<nombre>.png`` en la misma carpeta,
con pdftoppm (poppler). Convierte desde el PDF, en lugar de que cada script
guarde también un PNG, para que las figuras compuestas con pdflatex (Fig. 2,
S3, S5 y S8) también tengan su versión PNG.

Uso (después de generar las figuras):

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
    print(f"{len(pdfs)} figuras exportadas a PNG ({args.dpi} dpi) en {OUTPUT}")


if __name__ == "__main__":
    main()
