#!/usr/bin/env python3
"""Strict P0 zero-defect audit across all 4 compiled JBHI revision PDFs and TeX sources."""
import pathlib
import re
import pypdf

root = pathlib.Path(r"C:\Users\Administrator\Desktop\CRC\02_项目二_TCGA多模态_R2P-MIL\manuscripts\paper_jbhi_draft\revision_20261214\manuscript_revised")

# 1. Exact PDF page counts
pages = {}
for fn in ["manuscript_jbhi_revised.pdf", "manuscript_jbhi_highlighted.pdf", "Supplementary_Material.pdf", "Response_to_Reviewers.pdf"]:
    r = pypdf.PdfReader(str(root / fn))
    pages[fn] = len(r.pages)
    print(f"PDF {fn:35s} -> {len(r.pages)} pages")

combined = pages["manuscript_jbhi_revised.pdf"] + pages["Supplementary_Material.pdf"]
print(f"COMBINED (Main + Supp)                  -> {combined} pages (JBHI cap <= 14) -> {'PASS' if combined <= 14 else 'FAIL'}")

# 2. Abstract word count
ms = (root / "manuscript_jbhi_revised.tex").read_text(encoding="utf-8")
ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", ms, re.S).group(1)
ab_words = re.findall(r"[A-Za-z0-9\-\.\+]+", re.sub(r"\\[a-zA-Z]+", " ", ab))
print(f"Abstract word count                     -> {len(ab_words)} words (cap <= 250) -> {'PASS' if len(ab_words) <= 250 else 'FAIL'}")

# 3. Supplementary Material P0 checks
sp = (root / "Supplementary_Material.tex").read_text(encoding="utf-8")
neg_p = re.findall(r"\$p\$=-", sp)
print(f"S3B negative p-values                   -> {len(neg_p)} -> {'PASS' if len(neg_p) == 0 else 'FAIL'}")
print(f"S3B calibration slope 0.793 & 1.392     -> {'0.793' in sp and '1.392' in sp}")
print(f"S2 has MSI-H + all 6 genes (compact)    -> {all(g in sp for g in ['MSI-H vs. MSS', 'APC', 'BRAF', 'KRAS', 'PIK3CA', 'SMAD4', 'TP53'])}")
print(f"S7 CMS exact TANGLE 0.917 & w/oPW 0.713 -> {'0.917' in sp and '0.713' in sp}")
print(f"S6 Platt pooled AUROC 0.872             -> {'0.872' in sp}")
print(f"S10 HEST 4 patients & dot 0.027/0.014   -> {'4 independent patients' in sp and '0.027' in sp and '0.014' in sp}")
print(f"No raw TMB<10 outside math mode         -> {'TMB<10' not in sp}")
print(f"No duplicate Table S# in caption        -> {'Table S1.' not in sp}")

# 4. Main manuscript exact numbers
print(f"Table V exact SDs (0.103, 0.093, 0.078) -> {all(x in ms for x in ['0.103', '0.093', '0.078'])}")
print(f"Table VI SR386 w/o Pathway 0.808        -> {'0.808' in ms}")
print(f"THREADS Nat. Cancer 2026                -> {'Nat. Cancer' in ms}")

# 5. Highlighted TeX coverage
hl = (root / "manuscript_jbhi_highlighted.tex").read_text(encoding="utf-8")
blue_cnt = hl.count(r"\textcolor{blue}{")
print(f"Highlighted blue spans                  -> {blue_cnt} -> {'PASS' if blue_cnt > 50 else 'FAIL'}")

# 6. Response Letter exact R1 vs R3 mapping
rp = (root / "Response_to_Reviewers.tex").read_text(encoding="utf-8")
r1_ok = r"Reviewer 1 (\texttt{Review\_JBHI-07180-2026.pdf})" in rp and "R1-Major 1" in rp
r3_ok = r"Reviewer 3 (\texttt{JBHI\_07180\_2026\_Review.pdf})" in rp and "R3-Point 1 (Panel A)" in rp
print(f"Response R1/R3 exact PDF mapping        -> R1={r1_ok}, R3={r3_ok}")
