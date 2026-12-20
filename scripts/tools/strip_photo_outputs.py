"""Write a copy of a notebook without the outputs of its photo cells (cells tagged "photos"), for committing.
The local notebook keeps its photo outputs. Usage:
    python scripts/tools/strip_photo_outputs.py notebooks/experiment_all_models_test.ipynb <out.ipynb>
Exits with an error if any remaining output still contains an image from a cell that is not a known plot cell
listed by the notebook's own "plots" tag."""
import sys

import nbformat


def main(src, dst):
    nb = nbformat.read(src, as_version=4)
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        tags = c.metadata.get("tags", [])
        if "photos" in tags:
            c.outputs, c.execution_count = [], None
        elif any("image/png" in o.get("data", {}) for o in c.outputs) and "plots" not in tags:
            sys.exit(f"untagged cell with an image output: {c.source[:80]!r}")
    nbformat.write(nb, dst)
    print(f"written {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
