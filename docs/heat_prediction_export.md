# HEAT prediction export, schema version 2

HEAT now saves its corner candidates and scores alongside the existing roof graph. No retraining is needed. The added information does not change corner detection, edge inference, thresholding, or the existing `corners`, `edges`, and `image_path` fields.

This exposes points that HEAT detected but removed because they had no accepted connection. It also saves the full corner score image, including weak responses discarded before graph construction. It does not guarantee that every missing labelled corner was detected or that an unconnected candidate is correct.

The export implementation is [prediction_export.py](../third_party/heat/prediction_export.py), called by [infer.py](../third_party/heat/infer.py) after the existing graph postprocessing.

## What HEAT previously discarded

The corner network produces one sigmoid score per image pixel. Inference keeps pixels at or above `corner_thresh`, then applies the existing 5-by-5 local-maximum suppression. These surviving points are the corner candidates, sorted by y and then x before edge construction.

HEAT proposes connections between these candidates, filters the candidate pairs and scores the selected connections. The final graph contains the accepted connections. When at least one edge is accepted, `postprocess_preds` removes corners with no incident accepted edge and renumbers the surviving vertices. The corner prediction PNG is drawn before this removal; the edge PNG and the historical NPY graph are drawn/saved afterward.

There is an existing exception: **if no edges are accepted, postprocessing retains all candidate corners**. Their `candidate_is_connected` values are still all false. Membership in the saved `corners` array therefore does not always mean that a point is connected.

The new export preserves both stages and their mapping. It does not change that exception or HEAT's edge-selection rules.

## Fields

`N` is the number of vertices in the legacy saved graph, `C` the number of surviving corner candidates before removal, and `M` the number of accepted edges. Coordinates are `(x, y)` in the inference image's pixel frame. Heatmap access is `[y, x]`.

| Field | Shape / type | Meaning |
|---|---|---|
| `schema_version` | integer `2` | Identifies this enriched export. Historical files have no version field. |
| `corners` | `N × 2`, original dtype | Existing postprocessed graph coordinates, unchanged. |
| `edges` | `M × 2`, original integer dtype | Existing accepted connections indexing `corners`, with unchanged row order. |
| `image_path` | original path string | Existing image-path metadata, unchanged. Container paths can appear here. |
| `corner_confs` | `N`, float32 | Corner-head scores aligned with `corners`. |
| `edge_confs` | `M`, float32 | Accepted-edge scores aligned with `edges`. |
| `candidate_corners` | `C × 2`, original coordinate dtype | All corners surviving the configured threshold and 5-by-5 NMS, including unconnected points. |
| `candidate_confs` | `C`, float32 | Corner-head scores aligned with `candidate_corners`. |
| `candidate_edges` | `M × 2`, original integer dtype | The same accepted edges, indexing `candidate_corners`, in the same row order. **This is not the list of all possible or rejected edge pairs.** |
| `graph_corner_candidate_ids` | `N`, int64 | Maps each saved graph corner to its original candidate index. |
| `candidate_is_connected` | `C`, boolean | True exactly when a candidate is an endpoint of at least one accepted `candidate_edges` row. |
| `corner_heatmap` | `H × W`, float32 | Dense corner-head sigmoid scores before thresholding and NMS. |
| `export_metadata` | dictionary | Coordinate conventions, image dimensions, stage definitions, thresholds and inference iteration count. |

The mapping satisfies:

```python
candidate_corners[graph_corner_candidate_ids] == corners
candidate_confs[graph_corner_candidate_ids] == corner_confs
```

Mapping each `edges` endpoint through `graph_corner_candidate_ids` gives the corresponding row of `candidate_edges`. The graph is undirected, so reversing an edge's two endpoint indices has the same meaning. The export verifies the row correspondence and rejects ambiguous duplicate corner coordinates.

Metadata uses `image_size = [width, height]` and `image_shape = [height, width]`. The dense array uses the latter shape. Candidate scores are checked against `corner_heatmap[y, x]` at their pixel coordinates.

## Reading an export

These NPY files store a Python dictionary. Load them with `allow_pickle=True` only when they are trusted files produced by your pipeline.

```python
from pathlib import Path
import numpy as np

# Replace BUILDING_ID with the name of a locally generated test output.
path = Path(
    "roof improvement/ML model/outputs/heat_corner_export/enriched/npy/"
    "building_BUILDING_ID_results.npy"
)
result = np.load(path, allow_pickle=True).item()

# Existing consumers can continue using these fields unchanged.
corners = result["corners"]
edges = result["edges"]

if result.get("schema_version", 1) >= 2:
    candidates = result["candidate_corners"]
    candidate_scores = result["candidate_confs"]
    unconnected = ~result["candidate_is_connected"]
    extra_points = candidates[unconnected]
    extra_scores = candidate_scores[unconnected]
    full_corner_scores = result["corner_heatmap"]
```

A correction model can use these unconnected points as additional junction proposals. Weak responses can also be examined in the dense heatmap, using a separately validated proposal policy. Lowering a threshold afterward does not automatically evaluate new connections through HEAT's edge network. This export does not contain scores for every rejected edge or a complete dense edge-probability matrix.

Historical NPY files cannot recover discarded corner scores retrospectively: rerun inference with the enriched exporter. Training weights stay the same.

## Interpretation and compatibility

Corner confidences are sigmoid outputs, not calibrated probabilities of matching a labelled corner. Edge confidences are image-aware softmax outputs recorded when an edge is accepted. With multiple inference rounds, early accepted edges use the existing intermediate threshold of 0.9, while the final round uses `edge_thresh`. The export records these settings; it does not reinterpret their confidence as measured accuracy.

The raw heatmap alone takes **1,048,576 bytes, or 1 MiB, for a 512-by-512 float32 image**. Candidates, mappings and pickle metadata add a small amount. An enriched NPY file will therefore have a different byte hash and size from an old file even when its legacy graph arrays are identical.

Existing readers that select the `corners` and `edges` dictionary entries remain compatible. Readers that assert an exact set of dictionary keys should instead check that the required keys are present. Test comparisons should verify legacy arrays, dtypes and index order rather than requiring equality of the entire enriched NPY file with an old file.

The host runner mounts `third_party/heat` over `/opt/heat`. When using that runner, the local inference code and its `prediction_export.py` helper must both be present. A container image test without that source-code mount is needed to verify that the published image itself contains the updated exporter.

All experiment RGB images, annotations, checkpoints and inference-input structures should be copied inside `roof improvement/ML model` before testing. Original labelled images and annotation coordinates should remain unchanged.
