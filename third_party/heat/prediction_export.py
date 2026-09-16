"""Export additional HEAT evidence without changing the legacy prediction graph.

Candidate corners are the thresholded, 5x5-NMS points returned by get_results,
before postprocess_preds removes points unconnected to accepted edges. The full
corner heatmap also preserves the dense scores discarded by thresholding/NMS.
"""
from __future__ import annotations

import numpy as np


def _points(values, name):
    result = np.asarray(values)
    if result.ndim != 2 or result.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2)")
    if not np.issubdtype(result.dtype, np.number) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numeric coordinates")
    return result


def _edges(values, count, name):
    result = np.asarray(values)
    if result.ndim != 2 or result.shape[1] != 2 or not np.issubdtype(result.dtype, np.integer):
        raise ValueError(f"{name} must have shape (M, 2) and integer indices")
    if result.size and ((result < 0).any() or (result >= count).any()):
        raise ValueError(f"{name} contains an out-of-range corner index")
    if len(result) and np.any(result[:, 0] == result[:, 1]):
        raise ValueError(f"{name} contains a self-edge")
    return result


def _probabilities(values, shape, name):
    result = np.asarray(values)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if (not np.issubdtype(result.dtype, np.number) or not np.isfinite(result).all()
            or np.any(result < 0) or np.any(result > 1)):
        raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
    return result.astype(np.float32, copy=True)


def build_prediction_export(corners, edges, image_path, candidate_corners,
                            candidate_confs, candidate_edges, edge_confs,
                            corner_heatmap, corner_thresh, edge_thresh, infer_times):
    """Return the enriched NPY dictionary; never modify graph arrays or inputs.

    `corners` and `edges` are already postprocessed legacy output arrays.
    `candidate_edges` contains those same accepted edges before corner-index
    remapping, in the same row order as `edge_confs`. It is not a dense list of
    every pair scored by the edge network. No model execution happens here.
    """
    graph_corners = _points(corners, "corners")
    candidates = _points(candidate_corners, "candidate_corners")
    graph_edges = _edges(edges, len(graph_corners), "edges")
    accepted_edges = _edges(candidate_edges, len(candidates), "candidate_edges")
    if len(graph_edges) != len(accepted_edges):
        raise ValueError("Legacy and candidate edge arrays must describe the same accepted edges")
    scores = _probabilities(candidate_confs, (len(candidates),), "candidate_confs")
    edge_scores = _probabilities(edge_confs, (len(graph_edges),), "edge_confs")
    raw_heatmap = np.asarray(corner_heatmap)
    if raw_heatmap.ndim != 2 or min(raw_heatmap.shape) < 1:
        raise ValueError("corner_heatmap must have a nonempty (H, W) shape")
    heatmap = _probabilities(raw_heatmap, raw_heatmap.shape, "corner_heatmap")
    height, width = heatmap.shape
    for name, value in (("corner_thresh", corner_thresh), ("edge_thresh", edge_thresh)):
        if not np.isscalar(value) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite value in [0, 1]")
    if isinstance(infer_times, (bool, np.bool_)) or not np.isscalar(infer_times) or not np.isfinite(infer_times) or infer_times < 1 or int(infer_times) != infer_times:
        raise ValueError("infer_times must be a positive integer")
    if len(candidates):
        if not np.equal(candidates, np.rint(candidates)).all():
            raise ValueError("candidate_corners must be integer pixel positions returned by corner NMS")
        if (np.any(candidates < 0) or np.any(candidates[:, 0] >= width)
                or np.any(candidates[:, 1] >= height)):
            raise ValueError("candidate_corners lie outside the corner_heatmap frame")
        candidate_pixels = candidates.astype(np.int64)
        sampled = heatmap[candidate_pixels[:, 1], candidate_pixels[:, 0]]
        if not np.allclose(scores, sampled, rtol=0, atol=1e-7):
            raise ValueError("candidate_confs do not match corner_heatmap[y, x] at candidate positions")
        if np.any(scores < float(corner_thresh)):
            raise ValueError("candidate_confs include values below the declared corner threshold")

    lookup = {}
    for index, point in enumerate(candidates):
        key = tuple(point.tolist())
        if key in lookup:
            raise ValueError("Duplicate candidate coordinates make the graph mapping ambiguous")
        lookup[key] = index
    mapping = []
    for point in graph_corners:
        key = tuple(point.tolist())
        if key not in lookup:
            raise ValueError("A legacy graph corner is absent from candidate_corners")
        mapping.append(lookup[key])
    mapping = np.asarray(mapping, dtype=np.int64)
    if len(np.unique(mapping)) != len(mapping):
        raise ValueError("Duplicate legacy corner coordinates make the graph mapping ambiguous")
    mapped_edges = mapping[graph_edges]
    if not np.array_equal(np.sort(mapped_edges, axis=1), np.sort(accepted_edges, axis=1)):
        raise ValueError("Candidate and legacy edges differ or their accepted-edge order changed")
    connected = np.zeros(len(candidates), dtype=bool)
    connected[accepted_edges.ravel()] = True

    return {
        "corners": graph_corners.copy(),
        "edges": graph_edges.copy(),
        "image_path": image_path,
        "schema_version": 2,
        "corner_confs": scores[mapping].copy(),
        "edge_confs": edge_scores,
        "candidate_corners": candidates.copy(),
        "candidate_confs": scores,
        "candidate_edges": accepted_edges.copy(),
        "graph_corner_candidate_ids": mapping,
        "candidate_is_connected": connected,
        "corner_heatmap": heatmap,
        "export_metadata": {
            "image_size": [int(width), int(height)],
            "image_shape": [int(height), int(width)],
            "coordinate_order": "xy",
            "heatmap_index_order": "yx",
            "corner_score_type": "Corner-head sigmoid score; not calibrated correctness probability",
            "edge_score_type": "Image-aware edge-head softmax score when the accepted edge was committed; not calibrated",
            "corner_heatmap_stage": "Dense corner-head sigmoid output before corner thresholding and NMS",
            "candidate_corner_stage": "After corner threshold and 5x5 NMS, before removal of unconnected corners",
            "candidate_edge_stage": "Accepted edges only, in candidate-corner indexing; not all possible or rejected pairs",
            "graph_stage": "Legacy postprocess_preds result, with identical corners/edges and edge order",
            "candidate_is_connected_definition": "True exactly when incident to an accepted candidate edge",
            "zero_edge_legacy_behavior": "With no accepted edges, legacy postprocessing retains all candidate corners even though every candidate_is_connected value is false",
            "corner_thresh": float(corner_thresh),
            "edge_thresh": float(edge_thresh),
            "corner_nms_window": 5,
            "infer_times": int(infer_times),
            "intermediate_positive_edge_threshold": 0.9,
            "intermediate_negative_edge_threshold": 0.01,
        },
    }
