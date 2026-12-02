# Museum Face Clustering

A computer vision pipeline for helping a local museum organize its photo collection. It finds faces in scanned photographs, groups faces that probably belong to the same person, and maps who appears with whom. It also flags **leads**: clusters where faces from unidentified photos were grouped with faces from photos where people are already named.

The pipeline uses pretrained models only. Nothing is trained; the models are run as-is on the photos, and the tunable parts are the thresholds and clustering settings.

Results are suggestions for a person to review, not identifications. Old photographs are grainy, people age, and relatives can look alike, so every match should be checked by eye.

## How it works

1. **Inventory.** Lists every image under `images/`, recording which folder it came from.
2. **Face detection and embeddings.** [InsightFace](https://github.com/deepinsight/insightface) finds each face (SCRFD detector), aligns it, and converts it into a 512-number embedding (ArcFace) where faces of the same person sit close together. Each face is also saved as a crop for review.
3. **Clustering.** [HDBSCAN](https://scikit-learn.org/stable/modules/clustering.html#hdbscan) groups nearby embeddings into clusters, one per probable person. Faces that don't fit any group are left unclustered, which usually means the person appears only once. Because one person can't appear twice in the same photo, any cluster containing two faces from one photo is flagged as **mixed**.
4. **Co-occurrence graph.** [NetworkX](https://networkx.org/) builds a graph where each cluster is a node and an edge links two clusters that appear in the same photo, weighted by how many photos they share. Louvain community detection groups the graph into likely families or social circles.

A separate script then builds a local web page for browsing all of this.

## Repository layout

```
museum_faces.py        the pipeline (steps 1-4)
build_viewer.py        builds the results viewer page
viewer_template.html   page layout used by build_viewer.py
requirements.txt
images/                your photos go here (not included in the repository)
outputs/               created when you run the pipeline (not included)
```

## Setup

You'll need Python 3.10 or newer.

```bash
git clone <this repository's URL>
cd <repository folder>
pip install -r requirements.txt
```

Using a virtual environment or conda environment is recommended. Make sure you run the scripts from the same environment you installed into.

**Windows:** installing `insightface` sometimes compiles a small extension. If the install fails with a compiler error, install the [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) and try again.

### Model weights

The first run downloads InsightFace's `buffalo_l` model pack (about 326 MB) to `~/.insightface/models/`. If that download stalls, download it manually instead:

1. Download `buffalo_l.zip` from the link in the [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/python-package#model-zoo).
2. Unzip it so the `.onnx` files sit directly in `~/.insightface/models/buffalo_l/`:

```bash
mkdir -p ~/.insightface/models/buffalo_l
unzip ~/Downloads/buffalo_l.zip -d ~/.insightface/models/buffalo_l
ls ~/.insightface/models/buffalo_l
```

You should see five files, including `det_10g.onnx` (the detector) and `w600k_r50.onnx` (the recognition model). If they're inside a nested `buffalo_l/buffalo_l/` folder, move them up one level. (On a Mac, Safari may unzip the file automatically; in that case, move the resulting `buffalo_l` folder into `~/.insightface/models/`.)

The InsightFace code is MIT licensed, but its pretrained model weights are for **non-commercial research use only**.

## Preparing your photos

Put your images in a folder called `images` next to the scripts. Subfolders are searched to any depth. The pipeline expects three top-level folders:

```
images/
    Identified People/
    Named Family Albums/
        <any number of subfolders>
    Unidentified people/
```

If your folders are named differently, change these lines near the top of `museum_faces.py` to match exactly (including capitalization):

```python
IDENTIFIED = "Identified People"
FAMILY = "Named Family Albums"
UNIDENTIFIED = "Unidentified people"
```

The folder names only matter for finding leads. Everything else works with any folder layout.

Supported formats are `.jpg`, `.jpeg`, `.png`, `.tif`, and `.tiff`. Grayscale and 16-bit scans are converted automatically.

## Running it

```bash
python museum_faces.py
python build_viewer.py
```

For a first run, consider setting `SAMPLE_SIZE = 50` in `museum_faces.py` to check that everything works and to see the speed (shown as photos per second on the progress bar). As a rough guide, about 2,200 photos took 2.5 minutes on a laptop CPU.

Face detection is the slow step, so its results are saved and reused on later runs. That makes it quick to experiment with clustering settings. **After changing `SAMPLE_SIZE` or any detection setting, delete `outputs/faces.csv`** so detection runs again.

Then open `outputs/viewer.html` in a web browser. Keep it in the `outputs` folder, since it loads the face crops from there.

## Outputs

All results go in `outputs/`:

| File | Contents |
|---|---|
| `viewer.html` | Page for browsing clusters, leads, and connections |
| `identification_leads.csv` | Clusters where unidentified faces were grouped with named photos |
| `faces_clustered.csv` | Every face, with its photo, folder, bounding box, confidence, and cluster (`-1` means unclustered) |
| `photos.csv` | Every photo, with size and color mode |
| `face_crops/` | A cropped image of each face, mirroring the `images/` folder layout |
| `cluster_review/` | Image sheets for the largest clusters and every lead cluster |
| `cooccurrence_graph.png` | Drawing of who appears with whom |
| `cooccurrence_graph.gexf` | The same graph, for exploring in [Gephi](https://gephi.org/) or [Gephi Lite](https://gephi.org/gephi-lite/) |

### Using the viewer

The sidebar lists clusters from largest to smallest, with filters for **Leads** and **Mixed** and a search box for filenames. Selecting a cluster shows its faces with their filenames and source folders. In mixed clusters, faces that come from the same photo are outlined in red. Click any face to see everyone else found in that photo and which cluster each belongs to. "Seen with" lists the clusters that share photos with this one.

## Settings

These are at the top of `museum_faces.py`:

| Setting | Default | What it does |
|---|---|---|
| `USE_GPU` | `False` | Use a CUDA GPU (requires `onnxruntime-gpu` instead of `onnxruntime`) |
| `SAMPLE_SIZE` | `None` | Process only the first N photos; `None` processes all |
| `REUSE_DETECTIONS` | `True` | Reuse saved face detections instead of rerunning them |
| `MIN_DETECTION_SCORE` | `0.5` | Detector confidence needed to keep a face (0 to 1) |
| `MIN_FACE_SIZE` | `32` | Smallest face kept, in pixels |
| `MIN_CLUSTER_SIZE` | `2` | Fewest faces that count as a recurring person |
| `MIN_SAMPLES` | `1` | How strict clustering is; raise it if many clusters are mixed |
| `REVIEW_CLUSTERS` | `20` | How many of the largest clusters get review sheets |

### Tuning tips

If many clusters are flagged as mixed, different people are being merged; try raising `MIN_SAMPLES` to 2 or 3. If the same person seems split across several small clusters, keep `MIN_SAMPLES` low. If faces in group photos are being missed, try lowering `MIN_DETECTION_SCORE` or `MIN_FACE_SIZE`, then delete `outputs/faces.csv` and rerun.

Several photos from the same photo shoot will produce strong clusters and strong connections, since the same people appear in each exposure. These matches are real, but they reflect one occasion rather than repeated appearances over time.

## A note on the photos

Museum photos and everything derived from them (face crops, review sheets, and the viewer page) are excluded from this repository by `.gitignore`. Please don't commit or share them without the museum's permission, and keep in mind that some people pictured may still be living or have close descendants.
