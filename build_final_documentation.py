"""Builds the ReviewLens final project documentation (.docx).

Usage:
    .venv\\Scripts\\python.exe build_final_documentation.py
"""
from pathlib import Path

from docx import Document

from docgen import chapter1, chapter2, chapter3, chapter4, data, frontmatter, setup

BASE = Path(__file__).resolve().parent
OUT = BASE / "output" / "final_doc"
DOCX = OUT / "ReviewLens_Final_Project_Documentation.docx"

FIG = {
    "ipo": OUT / "fig_ipo.png",
    "architecture": OUT / "fig_architecture.png",
    "funnel": OUT / "doc_fig_funnel.png",
    "classes": OUT / "doc_fig_classes.png",
    "cv_all": OUT / "doc_fig_cv_all.png",
    "grid": OUT / "doc_fig_grid.png",
    "test": OUT / "doc_fig_test.png",
    "labelcheck": OUT / "doc_fig_labelcheck.png",
    "themes": OUT / "doc_fig_themes.png",
    "terms": OUT / "doc_fig_terms.png",
    "branches": OUT / "doc_fig_branches.png",
    "branch_lift": OUT / "doc_fig_branch_lift.png",
}


def main():
    missing = [str(p) for p in FIG.values() if not p.exists()]
    if missing:
        raise SystemExit("Missing figures:\n  " + "\n  ".join(missing))

    d = data.load()

    doc = Document()
    setup.configure_document(doc)

    # --- cover and body (arabic numerals from the cover) --------------------
    frontmatter.cover(doc)
    frontmatter.body_opening(doc)

    # I - IV
    chapter1.introduction(doc, d)
    chapter1.objectives(doc, d)
    chapter1.scope(doc, d)
    chapter1.related(doc, d)

    # V - VII
    chapter2.conceptual(doc, d, FIG)
    chapter2.methodology(doc, d)
    chapter2.design(doc, d, FIG)

    # VIII - IX
    chapter3.results(doc, d, FIG)
    chapter3.evaluation(doc, d)

    # X - XIV
    chapter4.conclusion(doc, d)
    chapter4.significance(doc, d)
    chapter4.ethics(doc, d)
    chapter4.references(doc)
    chapter4.appendices(doc, d, FIG)

    OUT.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX)

    size = DOCX.stat().st_size / 1024
    print(f"Wrote {DOCX}")
    print(f"  paragraphs: {len(doc.paragraphs)}   tables: {len(doc.tables)}   "
          f"sections: {len(doc.sections)}   size: {size:.0f} KB")
    print(f"  best config: {d['best']['config']}  cv macro-F1 {d['best']['macro_f1_mean']:.4f}")


if __name__ == "__main__":
    main()
