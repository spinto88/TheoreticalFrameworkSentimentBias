"""Validation of the sentiment classifiers (SM: English and Spanish).

Confusion matrices of manual labels (rows) vs. classifier labels (columns),
in the order negative, neutral, positive.

The US counts are reconstructed from the published row-normalised matrices
(Kamala_Harris_confusion.pdf, Donald_Trump_confusion.pdf): the sample is
balanced on the LLM label (150 per predicted class), which together with the
row fractions determines the counts uniquely. They reproduce every number of
the SM (accuracy, macro P/R/F1, recalls, the 38 and 37 cases). The Spanish
counts are the ones printed in spanish_sentiment_validation.pdf.

Writes one row-normalised confusion matrix per set, in the style of the US
figures, plus a LaTeX-ready table of metrics.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "output" / "Supplementary_material"
CLASSES = ["negative", "neutral", "positive"]

SETS = {
    # name: (counts, title, x label, file stem)
    "Harris": (np.array([[126, 11, 4], [19, 101, 8], [5, 38, 138]]),
               "Kamala Harris", "LLM", "Kamala_Harris_confusion"),
    "Trump": (np.array([[100, 6, 0], [37, 140, 6], [13, 4, 144]]),
              "Donald Trump", "LLM", "Donald_Trump_confusion"),
    "Argentina": (np.array([[67, 13, 5], [32, 73, 20], [22, 34, 86]]),
                  "Argentina (Spanish)", "pysentimiento",
                  "spanish_sentiment_validation"),
}


def metrics(C):
    n = C.sum()
    acc = np.trace(C) / n
    prec = np.diag(C) / C.sum(0)
    rec = np.diag(C) / C.sum(1)
    f1 = 2 * prec * rec / (prec + rec)
    pe = (C.sum(0) * C.sum(1)).sum() / n**2
    return dict(n=n, acc=acc, prec=prec, rec=rec, f1=f1,
                kappa=(acc - pe) / (1 - pe),
                flips=(C[0, 2] + C[2, 0]) / n)


def plot(C, title, xlabel, path):
    R = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(R, cmap="viridis", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{R[i, j]:.3f}", ha="center", va="center",
                    fontsize=14, color="black" if R[i, j] > 0.5 else "white")
    ax.set_xticks(range(3), CLASSES, rotation=45, ha="right", fontsize=12)
    ax.set_yticks(range(3), CLASSES, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel("Manual", fontsize=15)
    ax.set_title(title, fontsize=16)
    fig.colorbar(im, ax=ax).ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, (C, title, xlabel, stem) in SETS.items():
        plot(C, title, xlabel, OUT / f"{stem}.pdf")
        rows[name] = metrics(C)
    rows["US overall"] = metrics(SETS["Harris"][0] + SETS["Trump"][0])

    for name, m in rows.items():
        print(f"{name:11s} N={m['n']:4d} acc={m['acc']:.3f} "
              f"P={m['prec'].mean():.3f} R={m['rec'].mean():.3f} "
              f"F1={m['f1'].mean():.3f} kappa={m['kappa']:.3f} "
              f"neg<->pos={m['flips']:.3f}")
        for c, p, r, f in zip(CLASSES, m["prec"], m["rec"], m["f1"]):
            print(f"    {c:8s} P={p:.3f} R={r:.3f} F1={f:.3f}")
    print("\nLaTeX rows:")
    for name, m in rows.items():
        print(f"{name} & {m['n']} & {m['acc']:.3f} & {m['prec'].mean():.3f} & "
              f"{m['rec'].mean():.3f} & {m['f1'].mean():.3f} & "
              f"{m['kappa']:.3f} \\\\ \\hline")


if __name__ == "__main__":
    main()
