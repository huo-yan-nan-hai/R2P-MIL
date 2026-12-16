#!/usr/bin/env python3
"""Final automated audit of all JBHI major revision deliverables."""
import pathlib
import re

root = pathlib.Path(r"C:\Users\Administrator\Desktop\CRC\02_项目二_TCGA多模态_R2P-MIL\manuscripts\paper_jbhi_draft\revision_20261214\manuscript_revised")
pdfs = [
    "manuscript_jbhi_revised.pdf",
    "manuscript_jbhi_highlighted.pdf",
    "Supplementary_Material.pdf",
    "Response_to_Reviewers.pdf",
    "figures/fig1_architecture.pdf",
    "figures/fig2_tcga_classification.pdf",
    "figures/fig3_tcga_tmb.pdf",
    "figures/fig4_cptac_tmb.pdf",
    "figures/fig5_pathway_diagnostics.pdf",
]
print("=== DELIVERABLE PDF CHECK ===")
for p in pdfs:
    fp = root / p
    print(f"  {p:40s} -> exists={fp.exists()}, size={fp.stat().st_size if fp.exists() else 0:,} bytes")

print("\n=== LOG UNDEFINED / PAGE CHECK ===")
for lg in ["compile_clean.log", "compile_diff.log", "compile_supp.log", "compile_resp.log"]:
    p = root / lg
    if p.exists():
        txt = p.read_text(encoding="latin-1", errors="ignore")
        undef = re.findall(r"Warning: (?:Reference|Citation).*undefined", txt)
        pages = re.findall(r"Output written on .*?\((\d+ pages?.*?)\)", txt)
        print(f"  {lg:20s} -> pages={pages[-1] if pages else 'NONE'}, undefined_refs={len(undef)}")

print("\n=== CONSISTENCY & STALE-STRING CHECK ===")
ms = (root / "manuscript_jbhi_revised.tex").read_text(encoding="utf-8")
rp = (root / "Response_to_Reviewers.tex").read_text(encoding="utf-8")
for bad in ["image-generation tool", "0.838", "upon acceptance, subject to"]:
    print(f"  stale {bad!r} in revised tex -> {bad in ms}")
anchors = ["0.887", "0.876", "0.619", "0.635", "0.897", "0.945", "0.799", "0.829", "0.361", "0.285", "0.594", "0.822", "0.652", "0.748", "0.923", "0.865", "0.806", "0.844"]
print("  missing anchors in manuscript:", [a for a in anchors if a not in ms])
print("  missing anchors in response  :", [a for a in anchors if a not in rp])
