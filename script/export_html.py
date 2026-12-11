"""Exporta a HTML todos los resúmenes Markdown de ``script/output``.

Cada ``<nombre>.md`` se convierte en ``<nombre>.html`` en la misma carpeta,
con pandoc: un único archivo autocontenido, con índice y tablas legibles. Las
imágenes que cite el Markdown, con rutas relativas a su carpeta, quedan
incrustadas, y las fórmulas van en MathML, que el navegador renderiza sin
cargar nada de la web. El Markdown sigue siendo la fuente: ``parametros.md`` lo regeneran
``us_analysis.py`` y ``arg_analysis.py``, así que conviene volver a correr
esto después.

Uso (después de generar los resúmenes):

    python script/export_html.py
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

from us_common import OUTPUT

STYLE = """<style>
  body { max-width: 72rem; margin: 2rem auto; padding: 0 1rem; font-family: system-ui, sans-serif;
         line-height: 1.5; color: #1a1a1a; background: #fff; }
  h1, h2, h3 { line-height: 1.25; }
  h2 { margin-top: 2.2rem; border-bottom: 1px solid #ddd; padding-bottom: .2rem; }
  table { border-collapse: collapse; margin: 1rem 0; font-size: .9rem; display: block; overflow-x: auto; max-width: 100%; }
  th, td { border: 1px solid #ccc; padding: .25rem .6rem; text-align: left; vertical-align: top; }
  thead th { background: #f2f2f2; }
  tbody tr:nth-child(even) { background: #fafafa; }
  code { background: #f2f2f2; padding: 0 .2rem; border-radius: 3px; }
  #TOC { font-size: .9rem; }
  math { font-size: 1.05em; }
  img { max-width: 100%; height: auto; display: block; margin: 1rem auto; }
  @media (prefers-color-scheme: dark) {
    body { color: #e6e6e6; background: #161616; }
    th, td { border-color: #444; }
    thead th { background: #262626; }
    tbody tr:nth-child(even) { background: #1d1d1d; }
    code { background: #262626; }
    h2 { border-color: #333; }
  }
</style>
"""


def title(path: Path) -> str:
    """El primer encabezado de nivel 1, o el nombre del archivo."""
    for line in path.read_text().splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()

    sources = sorted(OUTPUT.rglob("*.md"))
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as header:
        header.write(STYLE)
    for md in sources:
        html = md.with_suffix(".html")
        subprocess.run(
            ["pandoc", str(md), "--standalone", "--mathml", "--toc", "--toc-depth=2",
             "--from", "gfm+tex_math_dollars", "--metadata", f"pagetitle={title(md)}",
             "--embed-resources", "--resource-path", str(md.parent),
             "--include-in-header", header.name, "--output", str(html)],
            check=True,
        )
        print(f"  {html.relative_to(OUTPUT)}")
    Path(header.name).unlink()
    print(f"{len(sources)} resúmenes exportados a HTML en {OUTPUT}")


if __name__ == "__main__":
    main()
