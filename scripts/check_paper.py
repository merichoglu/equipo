#!/usr/bin/env python3
"""Paper quality checker: page counts, undefined refs, BibTeX warnings, overfull boxes, slop linter."""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / "paper"
MIN_BODY, MAX_BODY = 10, 12
OVERFULL_PT = 5.0

BANNED = [
    r"delve[sd]?", r"tapestry", r"testament", r"pivotal", r"underscor(?:e|es|ed|ing)",
    r"realm", r"beacon", r"paradigm shift", r"it is worth (?:noting|mentioning)",
    r"importantly,", r"crucially,", r"seamless(?:ly)?", r"holistic(?:ally)?",
    r"game[- ]chang(?:er|ing)", r"groundbreaking", r"cutting-edge", r"state-of-the-art landscape",
    r"in the ever-evolving", r"navigate the complexit", r"unlock(?:s|ing)? the (?:power|potential)",
    r"leverag(?:e|es|ed|ing)", r"furthermore,", r"moreover,", r"notably,", r"in conclusion,",
    r"underpin(?:s|ned|ning)?", r"situat(?:e|es|ed|ing)", r"pillar[s]?", r"toolkit[s]?",
    r"candidly", r"merit(?:s|ed)?", r"navigat(?:e|es|ed|ing)", r"gracefully", r"akin",
    r"elucidat(?:e|es|ed|ing)", r"endeavor(?:s|ed|ing)?", r"utiliz(?:e|es|ed|ing)",
    r"facilitat(?:e|es|ed|ing)", r"aforementioned", r"concomitant(?:ly)?", r"thereby",
    r"nonetheless", r"albeit", r"ubiquitous", r"salient", r"tantamount", r"ostensibly",
    r"bolster(?:s|ed|ing)?", r"engender(?:s|ed|ing)?", r"manifest(?:s|ed|ing)?",
    r"annihilation", r"incur(?:s|red|ring)?", r"exhibit(?:s|ed|ing)?",
    r"mitigat(?:e|es|ed|ing)", r"induc(?:e|es|ed|ing)", r"transient",
    r"rather than", r"serves as", r"stands as", r"boasts?", r"in order to",
    r"important to note", r"could potentially", r"note that", r"crucial(?:ly)?",
    r"key\s+[a-z]+", r"robust(?:ness|ly)?", r"enhanc(?:e|es|ed|ing)", r"foster(?:s|ed|ing)?",
    r"showcas(?:e|es|ed|ing)", r"intricate", r"landscape", r"that said", r"which means",
    r"this is why", r"the catch is", r"here's the thing",
]
MAX_EMDASH = 0


def strip_comments(line):
    return re.sub(r"(?<!\\)%.*", "", line)


MATH_ENVS = r"equation\*?|align\*?|multline\*?|gather\*?|eqnarray\*?|tikzpicture|tabular\*?|lstlisting|verbatim"


def prose_of(text):
    t = "\n".join(strip_comments(l) for l in text.splitlines())
    t = re.sub(r"\\begin\{(" + MATH_ENVS + r")\}.*?\\end\{\1\}", " ", t, flags=re.S) if False else t
    t = re.sub(r"\\begin\{(equation\*?|align\*?|multline\*?|gather\*?|eqnarray\*?|tikzpicture|lstlisting|verbatim)\}.*?\\end\{\1\}", " ", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$", " ", t, flags=re.S)
    t = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " M ", t, flags=re.S)
    t = re.sub(r"\\(?:label|ref|cref|Cref|eqref|cite[a-z]*|input|includegraphics|usepackage|bibliography|bibliographystyle|begin|end|newcommand|renewcommand|providecommand|setlength|hypersetup|DeclareMathOperator|newtheorem|pagestyle|usetikzlibrary|geometry|captionsetup|setcounter|definecolor|crefname|Crefname|theoremstyle|bibliographystyle|documentclass|centering|resizebox|small|footnotesize|scriptsize)\*?(?:\[[^\]]*\])*(?:\{[^{}]*\})*", " ", t)
    return t


def prose_checks(rel, text, problems, sents):
    t = prose_of(text)
    if rel == "preamble.tex":
        return
    for ch, name in ((";", "semicolon"), (":", "colon")):
        for m in re.finditer(re.escape(ch), t):
            ctx = t[max(0, m.start() - 40):m.end() + 20].replace("\n", " ")
            problems.append(f"plain-voice {rel}: {name} in prose -> ...{ctx}")
    if re.search(r"\\item\s*\\textbf\{", text):
        problems.append(f"plain-voice {rel}: bold-prefix list item")
    t2 = prose_of(re.sub(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", " ", text, flags=re.S))
    t2 = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t2)
    t2 = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t2)
    t2 = re.sub(r"[{}~&\\]", " ", t2)
    t2 = re.sub(r"\bet al\.", "et al", t2)
    t2 = re.sub(r"\b(?:e\.g|i\.e|cf|vs|Eq|Fig|Sec|Thm|No)\.", "x", t2)
    for sent in re.split(r"(?<=[.!?])\s+", t2):
        n = len(sent.split())
        if n >= 3:
            sents.append((n, rel, sent.strip()[:80]))


def main():
    problems, info = [], []
    aux = (PAPER / "main.aux")
    log = (PAPER / "main.log")
    blg = (PAPER / "main.blg")
    for f in (aux, log):
        if not f.exists():
            print(f"FAIL: missing {f}; run paper/build.sh first")
            return 1

    auxt = aux.read_text(errors="replace")
    logt = log.read_text(errors="replace")

    m = re.search(r"Output written on .*?\((\d+) pages?", logt)
    total = int(m.group(1)) if m else None
    m = re.search(r"\\newlabel\{endofbody\}\{\{[^}]*\}\{(\d+)\}", auxt)
    body = int(m.group(1)) if m else None
    # label is placed before \clearpage so it sits on the last body page
    info.append(f"total PDF pages: {total}")
    info.append(f"body pages (excluding references): {body}")
    if body is None:
        problems.append("endofbody label not found in main.aux")
    elif not (MIN_BODY <= body <= MAX_BODY):
        problems.append(f"body pages {body} outside target {MIN_BODY}-{MAX_BODY}")

    for pat, what in [(r"Citation `([^']*)' on page \d+ undefined", "undefined citation"),
                      (r"Reference `([^']*)' on page \d+ undefined", "undefined reference"),
                      (r"There were undefined references", "undefined references"),
                      (r"Label `([^']*)' multiply defined", "multiply defined label"),
                      (r"^! ", "LaTeX error")]:
        for mm in re.finditer(pat, logt, re.M):
            problems.append(f"{what}: {mm.group(0).strip()}")
    if "??" in "".join(re.findall(r"\\(?:bibcite|newlabel)\{[^\n]*", auxt)):
        problems.append("'??' in aux")

    for mm in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*", logt):
        if float(mm.group(1)) > OVERFULL_PT:
            problems.append(f"overfull hbox: {mm.group(0)}")

    if blg.exists():
        bt = blg.read_text(errors="replace")
        for mm in re.finditer(r"^(Warning--.*|I couldn't open.*|.*error message.*)$", bt, re.M):
            problems.append(f"bibtex: {mm.group(0)}")
        m = re.search(r"\(There (?:was|were) (\d+) warnings?\)", bt)
        if m:
            problems.append(f"bibtex reported {m.group(1)} warnings")
    else:
        problems.append("main.blg missing")

    pats = [(re.compile(r"\b" + p if p[0].isalpha() else p, re.I), p) for p in BANNED]
    artifact_pats = [
        (re.compile(r"\.(?:json|py)\b"), "internal filename (.json/.py)"),
        (re.compile(r"\bV[123]\b"), "internal version tag (V1/V2/V3)"),
        (re.compile(r"\\texttt\{[^}]*_[^}]*\}"), "snake_case code identifier in \\texttt"),
    ]
    blank_cell_rx = re.compile(r"&\s*--\s*(?:&|\\\\)")
    tex_files = sorted(list(PAPER.glob("*.tex")) + list((PAPER / "tables").glob("*.tex")))
    for tex in tex_files:
        text = tex.read_text(errors="replace")
        rel_name = str(tex.relative_to(PAPER))
        is_table = tex.parent.name == "tables"
        dashes = 0
        for i, line in enumerate(text.splitlines(), 1):
            code = strip_comments(line)
            dashes += code.count("---") + code.count("\u2014")
            for rx, p in pats:
                if rx.search(code):
                    problems.append(f"slop {rel_name}:{i}: /{p}/ -> {code.strip()[:70]}")
            for rx, desc in artifact_pats:
                if rx.search(code):
                    problems.append(f"artifact {rel_name}:{i}: {desc} -> {code.strip()[:70]}")
            if is_table and blank_cell_rx.search(code):
                problems.append(f"table-blank {rel_name}:{i}: '--' blank cell -> {code.strip()[:70]}")
        if dashes > MAX_EMDASH:
            problems.append(f"slop {rel_name}: {dashes} em-dashes ('---' or U+2014, max {MAX_EMDASH})")

    sents = []
    for tex in tex_files:
        prose_checks(str(tex.relative_to(PAPER)), tex.read_text(errors="replace"), problems, sents)
    if sents:
        ns = sorted(n for n, _, _ in sents)
        med = ns[len(ns) // 2]
        over28 = sum(1 for n in ns if n > 28) / len(ns)
        info.append(f"prose sentences: {len(ns)}, median {med} words, {over28:.1%} over 28")
        if med > 22:
            problems.append(f"median sentence length {med} > 22")
        if over28 >= 0.10:
            problems.append(f"{over28:.1%} of sentences over 28 words (max 10%)")
        for n, rel, st in sents:
            if n > 38:
                problems.append(f"sentence over 38 words ({n}) {rel}: {st}")
    print("\n".join(info))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join(" - " + p for p in problems))
        return 1
    print("OK: no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
