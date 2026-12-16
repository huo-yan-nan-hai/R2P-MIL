#!/usr/bin/env python3
"""Read public GDC case metadata; do not infer slide labels from RNA samples."""
import csv
import hashlib
import json
from pathlib import Path

import requests

REV = Path(__file__).resolve().parents[1]
OUT = REV / "wave1_local_stats/1B_6_gdc_metadata_20261216_attempt1"
SOURCE = REV / "wave1_zero_shot/1B_6_routing_diagnostics/cptac_sample_type_audit.csv"


def main():
    OUT.mkdir(exist_ok=False)
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f))
    ids = [r["case_id"] for r in cases]
    assert len(ids) == len(set(ids)) == 106
    body = {
        "filters": {"op": "in", "content": {"field": "cases.case_id", "value": ids}},
        "fields": ",".join(["case_id", "submitter_id", "samples.sample_type",
                            "samples.tissue_type", "samples.preservation_method",
                            "samples.portions.slides.submitter_id",
                            "samples.portions.slides.slide_id",
                            "samples.portions.slides.section_location",
                            "samples.portions.slides.percent_tumor_cells"]),
        "expand": "samples.portions.slides", "size": 200,
    }
    response = requests.post("https://api.gdc.cancer.gov/cases", json=body, timeout=90)
    response.raise_for_status()
    data = response.json()
    (OUT / "gdc_response.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    hits = data["data"]["hits"]
    assert {r["case_id"] for r in hits} == set(ids)
    rows = []
    for hit in hits:
        for sample in hit.get("samples", []):
            slides = [s for portion in sample.get("portions", [])
                      for s in portion.get("slides", [])]
            rows.append({"case_id": hit["case_id"], "patient_id": hit["submitter_id"],
                         "sample_type": sample.get("sample_type", ""),
                         "tissue_type": sample.get("tissue_type", ""),
                         "preservation_method": sample.get("preservation_method", ""),
                         "gdc_slide_records": len(slides),
                         "slide_submitter_ids": ";".join(s.get("submitter_id", "") for s in slides)})
    with (OUT / "sample_metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"status": "COMPLETE", "n_cases": len(hits), "n_sample_rows": len(rows),
               "n_gdc_slide_records": sum(r["gdc_slide_records"] for r in rows),
               "source": "https://api.gdc.cancer.gov/cases",
               "limitation": "GDC sample metadata does not establish a TCIA SVS-to-slide tissue crosswalk.",
               "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               "request": body}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
