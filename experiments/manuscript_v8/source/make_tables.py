"""Typeset a table from aggregate results."""
from paper_data import PAPER, output_dir

TABLES = output_dir("tables")


def write(key, title, columns, headings, rows, note, size=r"\small"):
    contents = [
        r"\begin{table}[!htbp]", r"\centering"+size,
        rf"\caption{{\textbf{{{title}}}}}\label{{tab:{key}}}",
        rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{columns}@{{}}}}",
        r"\toprule", " & ".join(rf"\textbf{{{v}}}" for v in headings) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if row is None:
            contents.append(r"\addlinespace[3pt]")
        else:
            contents.append(" & ".join(str(v) for v in row) + r" \\")
    contents.extend((r"\bottomrule", r"\end{tabularx}", rf"\tabnote{{{note}}}", r"\end{table}"))
    (TABLES / f"{key}.tex").write_text("\n".join(contents)+"\n", encoding="utf-8")
