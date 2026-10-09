"""Rehace las figuras 1D de EE.UU. del paper y del material suplementario.

    año   paper                           figura de parámetros   figura MB/FC
    2024  principal                       Figure2.pdf            Figure3.pdf
    2020  suplementario                   FigureS3.pdf           FigureS4.pdf
    2016  suplementario                   FigureS5.pdf           FigureS6.pdf

Las figuras de parámetros se guardan también panel por panel
(``<nombre>_top.pdf``, ``_bottom_left.pdf``, ``_bottom_right.pdf``). Todo
va a ``script/output/main`` y ``script/output/SM``. Cada ajuste se verifica
contra las convenciones del paper antes de graficar (ver us_common.py).

La figura de robustez del suplementario (Fig. S2) la genera us_robustness.py.

Uso (desde cualquier directorio, con el virtualenv activado):

    python script/us_figures.py
    python script/us_figures.py --years 2024
"""

import argparse

from us_common import OUTPUT, YEARS, fit_year, plot_mbfc, plot_parameters

FIGURES = {
    2024: ("main", "Figure2", "Figure3"),
    2020: ("SM", "FigureS3", "FigureS4"),
    2016: ("SM", "FigureS5", "FigureS6"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS), choices=YEARS)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = []
    for year in args.years:
        folder, params_name, mbfc_name = FIGURES[year]
        outdir = OUTPUT / folder
        outdir.mkdir(parents=True, exist_ok=True)
        result, mbfc = fit_year(year, args.restarts, args.seed)
        params = plot_parameters(result, outdir, params_name)
        rho = plot_mbfc(result, mbfc, outdir, mbfc_name)
        summary.append((year, params, outdir / f"{mbfc_name}.pdf", rho))
        print()

    print("Resumen:")
    for year, params, mbfc_path, rho in summary:
        print(f"  {year}: Spearman {rho:.2f}   {params.relative_to(OUTPUT)}, {mbfc_path.relative_to(OUTPUT)}")


if __name__ == "__main__":
    main()
