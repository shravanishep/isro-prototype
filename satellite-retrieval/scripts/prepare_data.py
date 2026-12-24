"""Extract local So2Sat archives, inspect HDF5 schemas, and create split manifest."""

import json

from src.dataset import create_manifest, prepare_sources

if __name__ == "__main__":
    paths, reports = prepare_sources()
    manifest = create_manifest(paths)
    print(json.dumps({"files": {k: str(v) for k, v in paths.items()}, "schema": reports,
                      "manifest": str(manifest)}, indent=2))
