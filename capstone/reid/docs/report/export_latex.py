"""Export the final report to an Overleaf-ready LaTeX project (IEEEtran, one file per section).

    python docs/report/export_latex.py            # writes docs/report/overleaf/ and overleaf.zip

Reuses the text and numbers of build_report.py, so the LaTeX starts identical to the Word/PDF version.
After export, edit the .tex files directly; re-running this script overwrites them.
"""

from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_report as br  # noqa: E402

OUT = HERE / 'overleaf'

FIG_LABEL = {'paper_pipeline': 'fig:pipeline', 'paper_similarity': 'fig:similarity',
             'paper_tradeoff': 'fig:tradeoff', 'paper_cases': 'fig:cases'}
TAB_LABEL = {'Controlled comparison': 'tab:comparison', 'Published results': 'tab:published', 'Gallery acceptance': 'tab:sensitivity',
             'Appearance drift': 'tab:drift', 'Mapping from midterm': 'tab:mapping'}
FIG_REF = {'1': 'fig:pipeline', '2': 'fig:similarity', '3': 'fig:tradeoff', '4': 'fig:cases'}
TAB_REF = {'I': 'tab:comparison', 'II': 'tab:published', 'III': 'tab:sensitivity', 'IV': 'tab:drift'}

UNICODE = {'τ': r'$\tau$', '≥': r'$\geq$', '≤': r'$\leq$', '×': r'$\times$', '–': '--', '—': '---',
           '’': "'", '‘': '`', '“': '``', '”': "''", '…': r'\dots{}', '±': r'$\pm$'}
SPECIAL = {'\\': r'\textbackslash{}', '%': r'\%', '&': r'\&', '#': r'\#', '_': r'\_', '$': r'\$',
           '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}


def esc(text):
    out = ''.join(SPECIAL.get(c, c) for c in text)
    for k, v in UNICODE.items():
        out = out.replace(k, v)
    return out


def tex(text, paths=False):
    """build_report markup -> LaTeX: {cite}, *italic*, **bold**, <i>..</i>."""
    parts = re.split(r'(\{[a-z0-9_, ]+\}|\*\*[^*]+\*\*|\*[^*]+\*|<i>[^<]+</i>)', text)
    out = []
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r'\{[a-z0-9_, ]+\}', p):
            keys = [k.strip() for k in p[1:-1].split(',')]
            for k in keys:
                br.cite(k)  # keep first-cite order for the bibliography
            out.append(r'~\cite{' + ','.join(keys) + '}')
        elif p.startswith('**'):
            out.append(r'\textbf{' + esc(p[2:-2]) + '}')
        elif p.startswith('<i>'):
            out.append(r'\emph{' + esc(p[3:-4]) + '}')
        elif p.startswith('*'):
            out.append(r'\emph{' + esc(p[1:-1]) + '}')
        elif paths:
            # monospace, breakable file paths and commands in the artifacts appendix
            chunks = re.split(r'((?:capstone|utils|configs|data|docs|checkpoints|tests)/[\w./-]*[\w/]|\b\w+\.(?:py|yaml)\b)', p)
            for i, c in enumerate(chunks):
                out.append(r'\path{' + c + '}' if i % 2 and c else esc(c))
        else:
            out.append(esc(p))
    s = ''.join(out).replace(' ~\\cite', '~\\cite')
    s = re.sub(r'Fig\. (\d)', lambda m: r'Fig.~\ref{' + FIG_REF[m.group(1)] + '}', s)
    s = re.sub(r'Table (IV|III|II|I)\b', lambda m: r'Table~\ref{' + TAB_REF[m.group(1)] + '}', s)
    return s


# ---------------------------------------------------------------- patched builders
def para(text, style='BodyText', extra_ppr='', size=None):
    if style in ('papertitle', 'references'):
        return ''
    if style == 'bulletlist':
        return '\\begin{itemize}\n\\item ' + tex(text, paths='jc w:val="start"' in extra_ppr) + '\n\\end{itemize}\n'
    return tex(text, paths='jc w:val="start"' in extra_ppr) + '\n\n'


def H1(t): return f'%%SECTION%%\\section{{{tex(t)}}}\n\n'
def H2(t): return f'\\subsection{{{tex(t)}}}\n\n'


def H5(t):
    if t == 'References':
        return '%%REFS%%'
    if t.startswith('Appendix'):
        return f'%%APPENDIX%%\\section*{{{tex(t)}}}\n\n'
    return f'%%SECTION%%\\section*{{{tex(t)}}}\n\n'


def runs(text, size=None, italic_all=False): return tex(text)
def P(t): return para(t)
def bullets(items): return ''.join(para(i, 'bulletlist') for i in items)
def section_break(cols, first=False): return ''


def figure(path, caption, width=br.COL_W):
    wide = width > br.COL_W
    env = 'figure*' if wide else 'figure'
    return (f'\\begin{{{env}}}[t]\n\\centering\n\\includegraphics[width={"\\textwidth" if wide else "\\columnwidth"}]'
            f'{{figures/{path.name}}}\n\\caption{{{tex(caption)}}}\n\\label{{{FIG_LABEL[path.stem]}}}\n\\end{{{env}}}\n\n')


def table(caption, rows, widths, header_rows=1, note=None, left_cols=1):
    label = next(v for k, v in TAB_LABEL.items() if caption.startswith(k))
    n = len(widths)
    cols = ''.join((r'>{\raggedright\arraybackslash}' if c < left_cols else r'>{\centering\arraybackslash}')
                   + f'p{{{w - 5}pt}}' for c, w in enumerate(widths))
    lines = [r'\begin{table}[t]', f'\\caption{{{tex(caption)}}}', f'\\label{{{label}}}', r'\centering',
             r'\footnotesize', r'\setlength{\tabcolsep}{2.5pt}', f'\\begin{{tabular}}{{{cols}}}', r'\toprule']
    for r, row in enumerate(rows):
        if r >= header_rows and all(c == '' for c in row[1:]):
            lines.append(f'\\multicolumn{{{n}}}{{l}}{{{tex(row[0])}}} \\\\')
        else:
            cells = [tex(c) for c in row]
            if r < header_rows:
                cells = [r'\textbf{' + c + '}' for c in cells]
            lines.append(' & '.join(cells) + r' \\')
        if r == header_rows - 1:
            lines.append(r'\midrule')
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    if note:
        lines.append(f'\\par\\vspace{{2pt}}\\parbox{{\\columnwidth}}{{\\scriptsize {tex(note)}}}')
    lines.append(r'\end{table}')
    return '\n'.join(lines) + '\n\n'


for name in ('runs', 'para', 'H1', 'H2', 'H5', 'P', 'bullets', 'section_break', 'figure', 'table'):
    setattr(br, name, globals()[name])


# ---------------------------------------------------------------- export
SECTION_FILES = ['introduction', 'related_work', 'methodology', 'data_setup', 'results', 'discussion',
                 'acknowledgment']


def main():
    body = br.build_body()
    body = re.sub(r'\\end\{itemize\}\n\\begin\{itemize\}\n', '', body)

    abstract = re.search(r'<w:pStyle w:val="Abstract"/>.*?—</w:t></w:r>(.*?)</w:p>', body, re.S).group(1)
    keywords = re.search(r'<w:pStyle w:val="Keywords"/>.*?—</w:t></w:r>(.*?)</w:p>', body, re.S).group(1)
    body = body[body.index('%%SECTION%%'):]
    main_part, rest = body.split('%%REFS%%')
    sections = [s for s in main_part.split('%%SECTION%%') if s.strip()]
    appendices = [s for s in rest.split('%%APPENDIX%%') if s.strip()]
    assert len(sections) == len(SECTION_FILES), len(sections)
    assert not appendices or not ''.join(appendices).strip()

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'sec').mkdir(parents=True)
    (OUT / 'figures' / 'extra').mkdir(parents=True)

    def write(name, text):
        (OUT / 'sec' / f'{name}.tex').write_text(text.strip() + '\n', encoding='utf-8')

    write('abstract', '\\begin{abstract}\n' + abstract.strip() + '\n\\end{abstract}\n\n\\begin{IEEEkeywords}\n'
          + keywords.strip() + '\n\\end{IEEEkeywords}')
    for name, text in zip(SECTION_FILES, sections):
        write(name, text)
    bib = ['\\begin{thebibliography}{00}']
    for k in br.ORDER:
        bib.append(f'\\bibitem{{{k}}} ' + tex(br.REFS[k]).replace('https://', '\\url{https://').replace('TrackEval\\}', 'TrackEval}') +
                   ('}' if 'https://' in br.REFS[k] else ''))
    bib.append('\\end{thebibliography}')
    write('references', '\n'.join(bib))

    for f in br.FIG.glob('paper_*'):
        shutil.copy(f, OUT / 'figures' / f.name)
    for f in br.FIG.iterdir():
        if not f.name.startswith('paper_'):
            shutil.copy(f, OUT / 'figures' / 'extra' / f.name)

    inputs = '\n'.join(f'\\input{{sec/{n}}}' for n in SECTION_FILES)
    (OUT / 'main.tex').write_text(rf"""\documentclass[conference]{{IEEEtran}}
\usepackage[T1]{{fontenc}}
\usepackage{{cite}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{url}}
\usepackage{{xcolor}}

\begin{{document}}

\title{{Does a Lost-Object Gallery Help? A Controlled Ablation of Appearance-Based Identity Recovery in Segmentation-Driven Vehicle Tracking}}

\author{{
\IEEEauthorblockN{{Caden Graf}}
\IEEEauthorblockA{{\textit{{Department of Computer Science}} \\
\textit{{University of North Dakota}}\\
Grand Forks, ND, USA}}
\and
\IEEEauthorblockN{{Jordan Brown}}
\IEEEauthorblockA{{\textit{{Department of Computer Science}} \\
\textit{{University of North Dakota}}\\
Grand Forks, ND, USA}}
}}

\maketitle

\input{{sec/abstract}}

{inputs}

\input{{sec/references}}

\end{{document}}
""", encoding='utf-8')
    zip_path = shutil.make_archive(str(HERE / 'overleaf'), 'zip', OUT)
    print(f'wrote {OUT} and {zip_path}')


if __name__ == '__main__':
    main()
