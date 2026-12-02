"""
Museum photo face clustering
============================

Finds faces in a folder of scanned photos, groups faces that probably belong to
the same person, and builds a graph of who appears with whom.

Steps:
    1.   Inventory the photos
    2-3. Detect faces, save crops, and compute embeddings (InsightFace)
    4.   Cluster the embeddings (HDBSCAN) and save review sheets
    5.   Build a co-occurrence graph (NetworkX)

Edit the settings below, then run:
    python museum_faces.py

Everything is written to OUTPUT_DIR.
"""

import math
import textwrap
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files instead of opening windows

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import HDBSCAN
from tqdm import tqdm


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PHOTO_DIR = SCRIPT_DIR / "images"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# The top-level folders inside images/
IDENTIFIED = "Identified People"
FAMILY = "Named Family Albums"
UNIDENTIFIED = "Unidentified people"

USE_GPU = False
SAMPLE_SIZE = None        # e.g. 50 to try a few photos first; None = all photos

# Face detection is the slow step, so its results are saved and reused.
# After changing SAMPLE_SIZE or the detection settings, delete
# outputs/faces.csv to run detection again.
REUSE_DETECTIONS = True

MIN_DETECTION_SCORE = 0.5  # detector confidence, 0 to 1
MIN_FACE_SIZE = 32         # pixels; smaller faces give unreliable embeddings
CROP_PADDING = 0.3         # extra space around saved face crops, for viewing only

MIN_CLUSTER_SIZE = 2       # someone appearing in just 2 photos still counts as recurring
MIN_SAMPLES = 1            # raise this if unrelated faces get merged into one cluster

REVIEW_CLUSTERS = 20       # save review sheets for this many of the largest clusters
FACES_PER_SHEET = 12
SHEET_COLUMNS = 4

CROP_DIR = OUTPUT_DIR / "face_crops"
REVIEW_DIR = OUTPUT_DIR / "cluster_review"
FACES_CSV = OUTPUT_DIR / "faces.csv"
EMBEDDINGS_FILE = OUTPUT_DIR / "face_embeddings.npy"


# ----------------------------------------------------------------------------
# Step 1: Photo inventory
# ----------------------------------------------------------------------------

def build_photo_inventory(photo_dir: Path) -> pd.DataFrame:
    """List every image with its folder category, subfolder, filename, size, and color mode."""
    records = []
    for path in sorted(photo_dir.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        with Image.open(path) as img:
            width, height = img.size
            color_mode = img.mode

        # e.g. images/Named Family Photos/Smith Family/photo.jpg
        #   -> category "Named Family Photos", subfolder "Smith Family"
        relative = path.relative_to(photo_dir)
        folders = relative.parts[:-1]
        records.append({
            # The relative path is unique even when two folders hold the same filename
            "photo_id": relative.with_suffix("").as_posix(),
            "category": folders[0] if folders else "",
            "subfolder": "/".join(folders[1:]),
            "filename": path.name,
            "path": str(path),
            "width": width,
            "height": height,
            "color_mode": color_mode,
        })

    if not records:
        raise SystemExit(f"No images found in {photo_dir}")
    return pd.DataFrame(records)


def open_as_rgb(path: str) -> Image.Image:
    """Open a scan as 8-bit RGB, stretching 16-bit scans so they aren't washed out."""
    with Image.open(path) as img:
        if img.mode in ("I", "I;16", "I;16B", "I;16L"):
            values = np.array(img, dtype=np.float32)
            low, high = values.min(), values.max()
            values = 255 * (values - low) / max(high - low, 1)
            return Image.fromarray(values.astype(np.uint8)).convert("RGB")
        return img.convert("RGB")


# ----------------------------------------------------------------------------
# Steps 2-3: Face detection, crops, and embeddings
# ----------------------------------------------------------------------------

def load_face_model():
    """Load InsightFace's detector and recognition model (downloads weights on first run)."""
    # Imported here so that reusing saved detections doesn't require loading InsightFace.
    from insightface.app import FaceAnalysis

    if USE_GPU:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    face_app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=providers,
    )
    face_app.prepare(ctx_id=0 if USE_GPU else -1, det_size=(640, 640))
    return face_app


def detect_faces(face_app, photo_id: str, image: Image.Image) -> tuple[list[dict], list[np.ndarray]]:
    """Find faces in one photo and return their records and embeddings."""
    # InsightFace expects OpenCV's format: a contiguous array in BGR channel order.
    image_bgr = np.ascontiguousarray(np.array(image)[:, :, ::-1])

    records, embeddings = [], []
    for face in face_app.get(image_bgr):
        x1, y1, x2, y2 = face.bbox.astype(int)
        too_small = min(x2 - x1, y2 - y1) < MIN_FACE_SIZE
        if face.det_score < MIN_DETECTION_SCORE or too_small:
            continue
        records.append({
            "face_id": f"{photo_id}_face{len(records)}",
            "photo_id": photo_id,
            "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
            "det_score": float(face.det_score),
        })
        # normed_embedding is the 512-number face vector, scaled to length 1
        embeddings.append(face.normed_embedding)
    return records, embeddings


def save_face_crop(face: dict, image: Image.Image) -> str:
    """Save a padded crop around the face for human review and return its path."""
    pad_x = int((face["x2"] - face["x1"]) * CROP_PADDING)
    pad_y = int((face["y2"] - face["y1"]) * CROP_PADDING)
    box = (
        max(face["x1"] - pad_x, 0),
        max(face["y1"] - pad_y, 0),
        min(face["x2"] + pad_x, image.width),
        min(face["y2"] + pad_y, image.height),
    )
    # face_id includes the photo's folders, so crops mirror the images/ folder layout
    crop_path = CROP_DIR / f"{face['face_id']}.jpg"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(box).save(crop_path)
    return str(crop_path)


def run_face_detection(photos: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Detect faces in every photo; save crops, a face table, and an embeddings array."""
    if REUSE_DETECTIONS and FACES_CSV.exists() and EMBEDDINGS_FILE.exists():
        print("Reusing saved face detections.")
        return pd.read_csv(FACES_CSV), np.load(EMBEDDINGS_FILE)

    CROP_DIR.mkdir(parents=True, exist_ok=True)
    face_app = load_face_model()
    to_process = photos if SAMPLE_SIZE is None else photos.head(SAMPLE_SIZE)

    # Row i of the face table always matches row i of the embeddings array.
    all_records, all_embeddings = [], []
    for photo in tqdm(to_process.itertuples(), total=len(to_process), desc="Detecting faces"):
        image = open_as_rgb(photo.path)
        records, embeddings = detect_faces(face_app, photo.photo_id, image)
        for face in records:
            face["category"] = photo.category
            face["subfolder"] = photo.subfolder
            face["filename"] = photo.filename
            face["crop_path"] = save_face_crop(face, image)
        all_records.extend(records)
        all_embeddings.extend(embeddings)

    if not all_records:
        raise SystemExit("No faces found. Try lowering MIN_DETECTION_SCORE or MIN_FACE_SIZE.")

    faces = pd.DataFrame(all_records)
    embeddings = np.vstack(all_embeddings)
    faces.to_csv(FACES_CSV, index=False)
    np.save(EMBEDDINGS_FILE, embeddings)
    return faces, embeddings


# ----------------------------------------------------------------------------
# Step 4: Clustering and review sheets
# ----------------------------------------------------------------------------

def cluster_faces(faces: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """Group faces that probably belong to the same person; -1 means unclustered."""
    faces = faces.copy()
    if len(faces) < MIN_CLUSTER_SIZE:
        faces["cluster"] = -1
        return faces

    # The embeddings have length 1, so Euclidean distance (HDBSCAN's default)
    # ranks pairs of faces in the same order as cosine distance.
    clusterer = HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE,
        min_samples=MIN_SAMPLES,
        copy=True,  # leave our embeddings array untouched
    )
    faces["cluster"] = clusterer.fit_predict(embeddings)
    faces.to_csv(OUTPUT_DIR / "faces_clustered.csv", index=False)
    return faces


def has_repeated_photo(photo_ids: pd.Series) -> bool:
    """True if any photo contributes more than one face to a cluster."""
    return photo_ids.duplicated().any()


def summarize_clusters(faces: pd.DataFrame) -> None:
    """Print cluster counts and flag clusters that definitely mix different people."""
    clustered = faces[faces["cluster"] != -1]
    print(f"Faces: {len(faces)}")
    print(f"Clusters (likely recurring people): {clustered['cluster'].nunique()}")
    print(f"Unclustered faces: {(faces['cluster'] == -1).sum()}")

    # One person can't appear twice in the same photo, so these clusters are mixed.
    mixed = clustered.groupby("cluster")["photo_id"].apply(has_repeated_photo)
    mixed_ids = list(mixed[mixed].index)
    print(f"Clusters that definitely mix people: {len(mixed_ids)} {mixed_ids}")


def save_cluster_sheet(faces: pd.DataFrame, cluster_id: int) -> None:
    """Save an image grid of one cluster's face crops, each labeled with its filename."""
    members = faces[faces["cluster"] == cluster_id]
    shown = members.head(FACES_PER_SHEET)
    rows = math.ceil(len(shown) / SHEET_COLUMNS)

    fig, axes = plt.subplots(
        rows, SHEET_COLUMNS,
        figsize=(SHEET_COLUMNS * 3, rows * 3.5),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, face in zip(axes.flat, shown.itertuples()):
        with Image.open(face.crop_path) as crop:
            ax.imshow(np.asarray(crop))
        label = f"[{face.category}]\n{textwrap.fill(face.filename, 25)}"
        ax.set_title(label, fontsize=7)

    fig.suptitle(f"Cluster {cluster_id}: {len(members)} faces")
    fig.tight_layout()
    fig.savefig(REVIEW_DIR / f"cluster_{cluster_id:04d}.png", dpi=120)
    plt.close(fig)


def save_review_sheets(faces: pd.DataFrame, lead_clusters: list[int]) -> None:
    """Save sheets for every lead cluster plus the largest clusters, replacing old sheets."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old_sheet in REVIEW_DIR.glob("cluster_*.png"):
        old_sheet.unlink()

    clustered = faces[faces["cluster"] != -1]
    largest = clustered["cluster"].value_counts().head(REVIEW_CLUSTERS).index
    to_review = sorted(set(lead_clusters) | {int(cluster_id) for cluster_id in largest})
    for cluster_id in to_review:
        save_cluster_sheet(faces, cluster_id)
    print(f"Saved {len(to_review)} review sheets to {REVIEW_DIR}")


def find_identification_leads(faces: pd.DataFrame) -> pd.DataFrame:
    """Find clusters where unidentified faces sit alongside faces from named photos.

    These are suggestions for a person to check, not identifications.
    """
    clustered = faces[faces["cluster"] != -1]
    leads = []
    for cluster_id, members in clustered.groupby("cluster"):
        unidentified = members[members["category"] == UNIDENTIFIED]
        named = members[members["category"].isin([IDENTIFIED, FAMILY])]
        if unidentified.empty or named.empty:
            continue
        leads.append({
            "cluster": int(cluster_id),
            "unidentified_faces": len(unidentified),
            "named_faces": len(named),
            "named_filenames": " | ".join(named["filename"].unique()),
            "unidentified_filenames": " | ".join(unidentified["filename"].unique()),
        })

    leads = pd.DataFrame(leads)
    leads.to_csv(OUTPUT_DIR / "identification_leads.csv", index=False)
    print(f"Clusters linking unidentified faces to named photos: {len(leads)}")
    return leads


# ----------------------------------------------------------------------------
# Step 5: Co-occurrence graph
# ----------------------------------------------------------------------------

def cluster_pairs_in_photo(cluster_ids: pd.Series) -> list[tuple[int, int]]:
    """All pairs of distinct clusters that appear together in one photo."""
    unique_ids = sorted({int(cluster_id) for cluster_id in cluster_ids})
    return list(combinations(unique_ids, 2))


def build_cooccurrence_graph(faces: pd.DataFrame) -> nx.Graph:
    """Nodes are clusters (people); edges link people seen in the same photo."""
    clustered = faces[faces["cluster"] != -1]
    graph = nx.Graph()

    for cluster_id, members in clustered.groupby("cluster"):
        graph.add_node(
            int(cluster_id),
            face_count=len(members),
            example_filename=members["filename"].iloc[0],
        )

    pair_counts = Counter()
    for pairs in clustered.groupby("photo_id")["cluster"].apply(cluster_pairs_in_photo):
        pair_counts.update(pairs)

    for (cluster_a, cluster_b), shared_photos in pair_counts.items():
        graph.add_edge(cluster_a, cluster_b, weight=shared_photos)

    if graph.number_of_nodes() > 0:
        communities = nx.community.louvain_communities(graph, weight="weight", seed=0)
        for community_number, members in enumerate(communities):
            for cluster_id in members:
                graph.nodes[cluster_id]["community"] = community_number
    return graph


def summarize_graph(graph: nx.Graph) -> None:
    """Print the size of the graph and the strongest connections."""
    print(f"People (clusters): {graph.number_of_nodes()}")
    print(f"Connections: {graph.number_of_edges()}")
    print(f"People only seen alone: {len(list(nx.isolates(graph)))}")

    strongest = sorted(graph.edges(data="weight"), key=lambda edge: edge[2], reverse=True)
    if strongest:
        print("Strongest connections:")
    for cluster_a, cluster_b, shared_photos in strongest[:10]:
        name_a = graph.nodes[cluster_a]["example_filename"]
        name_b = graph.nodes[cluster_b]["example_filename"]
        print(f"  {shared_photos} shared photos: cluster {cluster_a} ({name_a}) "
              f"and cluster {cluster_b} ({name_b})")


def save_graph_drawing(graph: nx.Graph) -> None:
    """Draw everyone who appears with someone else; size = appearances, width = shared photos."""
    connected = graph.subgraph(node for node in graph.nodes if graph.degree(node) > 0)
    if connected.number_of_nodes() == 0:
        print("No one appears together with anyone else, so there's no graph to draw.")
        return

    layout = nx.spring_layout(connected, weight="weight", seed=0)
    plt.figure(figsize=(12, 10))
    nx.draw_networkx(
        connected,
        pos=layout,
        node_size=[connected.nodes[node]["face_count"] * 40 for node in connected.nodes],
        node_color=[connected.nodes[node]["community"] for node in connected.nodes],
        cmap="tab20",
        width=[connected.edges[edge]["weight"] for edge in connected.edges],
        font_size=7,
    )
    plt.axis("off")
    plt.savefig(OUTPUT_DIR / "cooccurrence_graph.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Run everything
# ----------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n== Step 1: Photo inventory ==")
    photos = build_photo_inventory(PHOTO_DIR)
    photos.to_csv(OUTPUT_DIR / "photos.csv", index=False)
    print(f"Found {len(photos)} photos")
    print(photos["category"].value_counts().to_string())
    print(photos["color_mode"].value_counts().to_string())

    print("\n== Steps 2-3: Face detection and embeddings ==")
    faces, embeddings = run_face_detection(photos)
    print(f"Found {len(faces)} faces")

    print("\n== Step 4: Clustering ==")
    faces = cluster_faces(faces, embeddings)
    summarize_clusters(faces)
    leads = find_identification_leads(faces)
    lead_clusters = leads["cluster"].tolist() if not leads.empty else []
    save_review_sheets(faces, lead_clusters)

    print("\n== Step 5: Co-occurrence graph ==")
    graph = build_cooccurrence_graph(faces)
    summarize_graph(graph)
    save_graph_drawing(graph)
    nx.write_gexf(graph, OUTPUT_DIR / "cooccurrence_graph.gexf")

    print(f"\nDone. Results are in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
