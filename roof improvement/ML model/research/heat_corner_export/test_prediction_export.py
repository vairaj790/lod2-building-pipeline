"""Contracts for retaining all HEAT corner evidence without changing the graph."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[3]
source = REPOSITORY / "third_party/heat/prediction_export.py"
spec = importlib.util.spec_from_file_location("heat_prediction_export_for_tests", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
build_prediction_export = module.build_prediction_export


class PredictionExportTests(unittest.TestCase):
    def fixture(self):
        # Candidate 1 is isolated; candidate 0 and 2 become graph indices 0 and 1.
        candidates = np.array([[2, 3], [7, 4], [11, 9]], np.int64)
        scores = np.array([.8, .2, .9], np.float32)
        heatmap = np.zeros((16, 16), np.float32)
        heatmap[candidates[:, 1], candidates[:, 0]] = scores
        heatmap[12, 5] = .009  # Subthreshold information must survive export.
        return dict(corners=candidates[[0, 2]], edges=np.array([[0, 1]], np.int32),
                    image_path="./data/outdoor/cities_dataset/rgb/roof.jpg",
                    candidate_corners=candidates, candidate_confs=scores,
                    candidate_edges=np.array([[0, 2]], np.int64), edge_confs=np.array([.77], np.float32),
                    corner_heatmap=heatmap, corner_thresh=.03, edge_thresh=.7, infer_times=3)

    def test_isolated_corner_and_raw_subthreshold_signal_are_preserved(self):
        arguments = self.fixture()
        output = build_prediction_export(**arguments)
        np.testing.assert_array_equal(output['candidate_corners'], arguments['candidate_corners'])
        np.testing.assert_array_equal(output['candidate_confs'], arguments['candidate_confs'])
        np.testing.assert_array_equal(output['candidate_is_connected'], [True, False, True])
        self.assertEqual(output['corner_heatmap'][12, 5], arguments['corner_heatmap'][12, 5])
        self.assertEqual(output['schema_version'], 2)

    def test_mapping_and_confidences_follow_renumbered_legacy_graph(self):
        arguments = self.fixture()
        output = build_prediction_export(**arguments)
        np.testing.assert_array_equal(output['graph_corner_candidate_ids'], [0, 2])
        np.testing.assert_array_equal(output['corner_confs'], arguments['candidate_confs'][[0, 2]])
        np.testing.assert_array_equal(output['edge_confs'], arguments['edge_confs'])
        np.testing.assert_array_equal(output['candidate_corners'][output['graph_corner_candidate_ids']], output['corners'])
        np.testing.assert_array_equal(output['graph_corner_candidate_ids'][output['edges']], output['candidate_edges'])

    def test_export_never_changes_legacy_arrays_or_mutates_arguments(self):
        arguments = self.fixture()
        before = copy.deepcopy(arguments)
        output = build_prediction_export(**arguments)
        for key in ('corners', 'edges'):
            self.assertEqual(output[key].dtype, arguments[key].dtype)
            self.assertEqual(output[key].tobytes(), arguments[key].tobytes())
        self.assertEqual(output['image_path'], arguments['image_path'])
        for key in arguments:
            if isinstance(arguments[key], np.ndarray):
                np.testing.assert_array_equal(arguments[key], before[key])
        output['corners'][0] = 0
        output['corner_heatmap'][:] = 1
        np.testing.assert_array_equal(arguments['corners'], before['corners'])
        np.testing.assert_array_equal(arguments['corner_heatmap'], before['corner_heatmap'])

    def test_zero_edges_retains_legacy_corners_but_connected_flags_are_false(self):
        arguments = self.fixture()
        arguments['corners'] = arguments['candidate_corners'].copy()
        arguments['edges'] = arguments['candidate_edges'] = np.empty((0, 2), np.int64)
        arguments['edge_confs'] = np.empty((0,), np.float32)
        output = build_prediction_export(**arguments)
        np.testing.assert_array_equal(output['graph_corner_candidate_ids'], [0, 1, 2])
        self.assertFalse(output['candidate_is_connected'].any())
        self.assertEqual(output['edges'].shape, (0, 2))
        self.assertEqual(output['edge_confs'].shape, (0,))

    def test_no_corners_and_no_edges_have_consistent_empty_shapes(self):
        arguments = self.fixture()
        arguments['corners'] = arguments['candidate_corners'] = np.empty((0, 2), np.int64)
        arguments['edges'] = arguments['candidate_edges'] = np.empty((0, 2), np.int64)
        arguments['candidate_confs'] = arguments['edge_confs'] = np.empty((0,), np.float32)
        output = build_prediction_export(**arguments)
        for key in ('corner_confs', 'edge_confs', 'candidate_confs', 'candidate_is_connected', 'graph_corner_candidate_ids'):
            self.assertEqual(output[key].shape, (0,))
        self.assertEqual(output['corner_heatmap'].shape, (16, 16))

    def test_ambiguous_coordinate_mapping_is_rejected(self):
        arguments = self.fixture()
        arguments['candidate_corners'][1] = arguments['candidate_corners'][0]
        arguments['candidate_confs'][1] = arguments['candidate_confs'][0]
        with self.assertRaisesRegex(ValueError, 'Duplicate candidate'):
            build_prediction_export(**arguments)
        arguments = self.fixture()
        arguments['corners'][1] = arguments['corners'][0]
        with self.assertRaisesRegex(ValueError, 'Duplicate legacy'):
            build_prediction_export(**arguments)

    def test_wrong_graph_mapping_or_edge_order_is_rejected(self):
        arguments = self.fixture()
        arguments['candidate_edges'] = np.array([[0, 1]], np.int64)
        with self.assertRaisesRegex(ValueError, 'edges differ'):
            build_prediction_export(**arguments)
        arguments = self.fixture()
        arguments['corners'][1] = [12, 12]
        with self.assertRaisesRegex(ValueError, 'absent'):
            build_prediction_export(**arguments)

    def test_probabilities_must_be_finite_and_bounded(self):
        for field in ('candidate_confs', 'edge_confs', 'corner_heatmap'):
            for invalid in (np.nan, np.inf, -.1, 1.1):
                arguments = self.fixture()
                arguments[field].flat[0] = invalid
                with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, 'finite probabilities'):
                    build_prediction_export(**arguments)

    def test_heatmap_xy_alignment_and_candidate_confidence_are_checked(self):
        arguments = self.fixture()
        arguments['corner_heatmap'] = arguments['corner_heatmap'].T.copy()
        with self.assertRaisesRegex(ValueError, r'heatmap\[y, x\]'):
            build_prediction_export(**arguments)
        arguments = self.fixture()
        arguments['candidate_confs'][0] = .6
        with self.assertRaisesRegex(ValueError, 'do not match'):
            build_prediction_export(**arguments)

    def test_npy_roundtrip_keeps_old_reader_contract_and_new_evidence(self):
        arguments = self.fixture()
        output = build_prediction_export(**arguments)
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            path = Path(temporary) / 'roof_results.npy'
            np.save(path, output)
            loaded = np.load(path, allow_pickle=True).item()
        self.assertTrue({'corners', 'edges', 'image_path'} <= loaded.keys())
        for key in ('corners', 'edges', 'candidate_corners', 'candidate_confs', 'corner_heatmap'):
            np.testing.assert_array_equal(loaded[key], output[key])
        self.assertEqual(loaded['export_metadata']['coordinate_order'], 'xy')
        self.assertEqual(loaded['export_metadata']['heatmap_index_order'], 'yx')


if __name__ == '__main__':
    unittest.main()
