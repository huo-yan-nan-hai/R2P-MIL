#!/usr/bin/env python3
"""Edit the author's original PowerPoint/SVG architecture schematic to match PyTorch implementation and export vector PDF."""
import pathlib
import subprocess

src = pathlib.Path(r"C:\Users\Administrator\Desktop\CRC\02_项目二_TCGA多模态_R2P-MIL\manuscripts\paper_jbhi_draft\figures\fig_r2p_public_encoder_architecture.svg")
out_dir = pathlib.Path(r"C:\Users\Administrator\Desktop\CRC\02_项目二_TCGA多模态_R2P-MIL\manuscripts\paper_jbhi_draft\revision_20261214\manuscript_revised\figures")
txt = src.read_text(encoding="utf-8")

repls = [
    (
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="54" transform="matrix(1 0 0 1 930 1071)" text-anchor="middle">1,024 genes</text>',
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="45" transform="matrix(1 0 0 1 930 1070)" text-anchor="middle">All measured genes</text>',
    ),
    (
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="54" transform="matrix(1 0 0 1 1495.754 968)" text-anchor="middle">RNA Encoder</text>',
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="50" transform="matrix(1 0 0 1 1495.754 956)" text-anchor="middle">RNA Encoder</text>'
        '<text fill="#555555" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="40" transform="matrix(1 0 0 1 1495.754 1002)" text-anchor="middle">(1,024 HVGs)</text>',
    ),
    (
        '<text fill="#147A35" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="54" transform="matrix(1 0 0 1 525 1481)" text-anchor="middle">20 fixed Hallmark gene sets</text>',
        '<text fill="#147A35" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="48" transform="matrix(1 0 0 1 575 1481)" text-anchor="middle">20 Hallmark sets (all measured genes)</text>',
    ),
    (
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="54" transform="matrix(1 0 0 1 2530 1387)" text-anchor="middle">Pathway loss</text>',
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="48" transform="matrix(1 0 0 1 2530 1387)" text-anchor="middle">Pathway + orth. loss</text>',
    ),
    (
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="54" transform="matrix(1 0 0 1 3340 1387)" text-anchor="middle">Contrastive loss</text>',
        '<text fill="#111827" font-family="Arial,Arial_MSFontService,sans-serif" font-weight="700" font-size="48" transform="matrix(1 0 0 1 3340 1387)" text-anchor="middle">Global InfoNCE loss</text>',
    ),
]
for old, new in repls:
    assert old in txt, f"NOT FOUND: {old}"
    txt = txt.replace(old, new, 1)

out_svg = out_dir / "fig1_architecture.svg"
out_pdf = out_dir / "fig1_architecture.pdf"
out_png = out_dir / "fig1_architecture.png"
out_svg.write_text(txt, encoding="utf-8")

inkscape = r"D:\Inkscape\bin\inkscape.exe"
subprocess.run([inkscape, str(out_svg), "--export-area-page", f"--export-filename={out_pdf}"], check=True)
subprocess.run([inkscape, str(out_svg), "--export-area-page", "--export-dpi=300", f"--export-filename={out_png}"], check=True)
print("Successfully exported edited original Fig. 1 vector PDF and 300-DPI PNG.")
