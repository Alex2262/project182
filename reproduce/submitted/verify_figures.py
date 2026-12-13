"""Compare regenerated charts with the published drawings. Requires PyMuPDF."""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf


HERE = Path(__file__).resolve().parent


def drawing_digests(doc, page, container=0):
    stream = doc.xref_stream(container) if container else page.read_contents()
    resources = hashlib.sha256()
    markers = sorted((name, xref) for xref, name, parent, _ in page.get_xobjects()
                     if parent == container)
    for name, xref in markers:
        resources.update(name.encode("ascii") + b"\0" + hashlib.sha256(doc.xref_stream(xref)).digest())
    return hashlib.sha256(stream).hexdigest(), resources.hexdigest()


def pixels(path):
    with pymupdf.open(path) as doc:
        bitmap = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        return bitmap.width, bitmap.height, hashlib.sha256(bitmap.samples).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "figures",
                        help="Directory containing the five regenerated PDFs")
    parser.add_argument("--paper", type=Path, help="Optional local copy of the submitted PDF")
    args = parser.parse_args()
    manifest = json.loads((HERE / "figure_manifest.json").read_text())
    if args.paper:
        exact = hashlib.sha256(args.paper.read_bytes()).hexdigest() == manifest["submission_sha256"]
        print("Manuscript file SHA-256:", "matches" if exact else "differs; checking drawings")

    for entry in manifest["figures"]:
        filename = entry["stem"] + ".pdf"
        path = args.output / filename
        reference = HERE / "figures" / filename
        expected = (entry["drawing_sha256"], entry["marker_resources_sha256"])
        with pymupdf.open(path) as doc:
            if len(doc) != 1:
                raise SystemExit(f"{path}: expected a single-page figure")
            matches = drawing_digests(doc, doc[0]) == expected
        if matches:
            check = "drawing and marker streams match"
        else:
            with pymupdf.open(reference) as doc:
                if drawing_digests(doc, doc[0]) != expected:
                    raise SystemExit(f"The bundled reference differs from the manifest: {reference}")
            if pixels(path) != pixels(reference):
                raise SystemExit(f"Figure {entry['number']} differs from the released reference: {path}")
            check = "rendered pixels match at 144 dpi"
        if args.paper:
            with pymupdf.open(args.paper) as doc:
                pg = doc[entry["page"] - 1]
                forms = [xref for xref, _, parent, _ in pg.get_xobjects() if parent == 0]
                if not any(drawing_digests(doc, pg, xref) == expected for xref in forms):
                    raise SystemExit(f"Figure {entry['number']}: cannot match drawing on page {entry['page']}")
        print(f"Figure {entry['number']} ({filename}): {check}")


if __name__ == "__main__":
    main()
