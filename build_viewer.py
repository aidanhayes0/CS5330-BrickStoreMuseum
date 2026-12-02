"""
Cluster viewer
==============

Builds outputs/viewer.html, a page for browsing the results of museum_faces.py.
It only reads the existing results; nothing is changed or recomputed.

Run after museum_faces.py:
    python build_viewer.py

Then open outputs/viewer.html in a web browser. Keep it in the outputs folder,
since it loads the face crops from outputs/face_crops/.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import museum_faces as m

FACES_FILE = m.OUTPUT_DIR / "faces_clustered.csv"
TEMPLATE_FILE = m.SCRIPT_DIR / "viewer_template.html"
VIEWER_FILE = m.OUTPUT_DIR / "viewer.html"
DATA_PLACEHOLDER = "/*DATA*/null"


def relative_crop_path(crop_path: str) -> str:
    """Crop path relative to the outputs folder, which is where the page lives."""
    return Path(os.path.relpath(crop_path, m.OUTPUT_DIR)).as_posix()


def count_connections(clustered: pd.DataFrame) -> dict[int, list[dict]]:
    """For each cluster, list the clusters it shares photos with, most shared first."""
    pair_counts = Counter()
    for pairs in clustered.groupby("photo_id")["cluster"].apply(m.cluster_pairs_in_photo):
        pair_counts.update(pairs)

    connections = defaultdict(list)
    for (cluster_a, cluster_b), shared_photos in pair_counts.items():
        connections[cluster_a].append({"cluster": cluster_b, "shared_photos": shared_photos})
        connections[cluster_b].append({"cluster": cluster_a, "shared_photos": shared_photos})

    for linked in connections.values():
        linked.sort(key=lambda link: link["shared_photos"], reverse=True)
    return connections


def build_viewer_data(faces: pd.DataFrame) -> dict:
    """Collect everything the page needs: faces, clusters, and connections."""
    faces = faces.reset_index(drop=True)
    faces[["category", "subfolder"]] = faces[["category", "subfolder"]].fillna("")
    clustered = faces[faces["cluster"] != -1]
    connections = count_connections(clustered)

    clusters = []
    for cluster_id, members in clustered.groupby("cluster"):
        categories = members["category"].value_counts()
        has_unidentified = m.UNIDENTIFIED in categories
        has_named = m.IDENTIFIED in categories or m.FAMILY in categories
        clusters.append({
            "id": int(cluster_id),
            "faces": members.index.tolist(),  # positions in the faces list below
            "categories": {name: int(count) for name, count in categories.items()},
            "mixed": bool(m.has_repeated_photo(members["photo_id"])),
            "lead": bool(has_unidentified and has_named),
            "connections": connections.get(int(cluster_id), []),
        })

    face_list = [
        {
            "crop": relative_crop_path(face.crop_path),
            "filename": face.filename,
            "category": face.category,
            "photo": face.photo_id,
            "cluster": int(face.cluster),
            "score": round(float(face.det_score), 2),
        }
        for face in faces.itertuples()
    ]

    return {
        "faces": face_list,
        "clusters": clusters,
        "unclustered": int((faces["cluster"] == -1).sum()),
    }


def main() -> None:
    if not FACES_FILE.exists():
        raise SystemExit(f"{FACES_FILE} not found. Run museum_faces.py first.")
    if not TEMPLATE_FILE.exists():
        raise SystemExit(f"{TEMPLATE_FILE} not found. Keep viewer_template.html next to this script.")

    data = build_viewer_data(pd.read_csv(FACES_FILE))

    # "</" inside the data could end the page's <script> tag early, so escape it
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE_FILE.read_text(encoding="utf-8").replace(DATA_PLACEHOLDER, data_json)
    VIEWER_FILE.write_text(page, encoding="utf-8")

    leads = sum(cluster["lead"] for cluster in data["clusters"])
    print(f"Built {VIEWER_FILE}")
    print(f"{len(data['clusters'])} clusters, {len(data['faces'])} faces, {leads} leads")


if __name__ == "__main__":
    main()
