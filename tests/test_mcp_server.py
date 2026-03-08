#!/usr/bin/env python3
"""
test_mcp_server.py
==================
Unit tests for the Orange3 MCP server. These test the tool functions
directly (bypassing the stdio JSON-RPC layer) so they can run in CI
without Claude Code being installed.

Run:
    python tests/test_mcp_server.py -v
"""
import sys
import os
import unittest

# Allow import from mcp_server folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mcp_server"))

try:
    import orange3_mcp_server as srv
    ORANGE = srv.ORANGE_AVAILABLE
except ImportError:
    print("SKIP: cannot import mcp_server — check PYTHONPATH")
    sys.exit(0)


class TestPing(unittest.TestCase):
    def test_ping_returns_status(self):
        result = srv.tool_ping({})
        self.assertEqual(result["status"], "ok")
        self.assertIn("orange_available", result)

    def test_ping_lists_empty_state(self):
        result = srv.tool_ping({})
        self.assertIsInstance(result["loaded_datasets"], list)
        self.assertIsInstance(result["trained_models"], list)


@unittest.skipUnless(ORANGE, "Orange3 not installed")
class TestLoadData(unittest.TestCase):
    def setUp(self):
        srv._state["datasets"].clear()
        srv._state["models"].clear()

    def test_load_iris(self):
        result = srv.tool_load_data({"path": "iris", "name": "iris"})
        self.assertNotIn("error", result, msg=result.get("error"))
        self.assertEqual(result["name"], "iris")
        self.assertGreater(result["rows"], 0)
        self.assertIsNotNone(result["class_var"])

    def test_load_missing_file(self):
        result = srv.tool_load_data({"path": "/no/such/file.csv"})
        self.assertIn("error", result)

    def test_state_populated(self):
        srv.tool_load_data({"path": "iris", "name": "iris"})
        self.assertIn("iris", srv._state["datasets"])


@unittest.skipUnless(ORANGE, "Orange3 not installed")
class TestDescribeData(unittest.TestCase):
    def setUp(self):
        srv._state["datasets"].clear()
        srv.tool_load_data({"path": "iris", "name": "iris"})

    def test_stats_returned(self):
        result = srv.tool_describe_data({"dataset": "iris"})
        self.assertNotIn("error", result, msg=result.get("error"))
        stats = result["statistics"]
        self.assertGreater(len(stats), 0)
        # All continuous features should have mean
        for s in stats:
            if s["type"] == "continuous":
                self.assertIn("mean", s)

    def test_unknown_dataset(self):
        result = srv.tool_describe_data({"dataset": "nonexistent"})
        self.assertIn("error", result)


@unittest.skipUnless(ORANGE, "Orange3 not installed")
class TestPreprocess(unittest.TestCase):
    def setUp(self):
        srv._state["datasets"].clear()
        srv.tool_load_data({"path": "iris", "name": "iris"})

    def test_impute_normalize(self):
        result = srv.tool_preprocess({
            "dataset": "iris",
            "output_name": "iris_clean",
            "steps": ["impute_mean", "normalize"],
        })
        self.assertNotIn("error", result, msg=result.get("error"))
        self.assertIn("iris_clean", srv._state["datasets"])
        self.assertIn("impute_mean", result["steps_applied"])
        self.assertIn("normalize", result["steps_applied"])


@unittest.skipUnless(ORANGE, "Orange3 not installed")
class TestTrainAndEval(unittest.TestCase):
    def setUp(self):
        srv._state["datasets"].clear()
        srv._state["models"].clear()
        srv._state["results"].clear()
        srv.tool_load_data({"path": "iris", "name": "iris"})
        srv.tool_preprocess({
            "dataset": "iris", "output_name": "iris_clean",
            "steps": ["impute_mean", "normalize"],
        })

    def test_train_random_forest(self):
        result = srv.tool_train_model({
            "dataset": "iris_clean",
            "algorithm": "random_forest",
            "model_name": "rf_iris",
        })
        self.assertNotIn("error", result, msg=result.get("error"))
        self.assertEqual(result["status"], "trained")
        self.assertIn("rf_iris", srv._state["models"])

    def test_evaluate_cross_val(self):
        srv.tool_train_model({
            "dataset": "iris_clean",
            "algorithm": "logistic_regression",
            "model_name": "lr_iris",
        })
        result = srv.tool_evaluate_model({
            "model_name": "lr_iris",
            "method": "cross_validation",
            "folds": 3,
        })
        self.assertNotIn("error", result, msg=result.get("error"))
        self.assertIn("CA", result["metrics"])
        ca = result["metrics"]["CA"]
        self.assertGreater(ca, 0.7, "Expected >70% CA on iris")

    def test_unknown_algorithm(self):
        result = srv.tool_train_model({
            "dataset": "iris_clean",
            "algorithm": "xgboost_custom",
        })
        self.assertIn("error", result)


@unittest.skipUnless(ORANGE, "Orange3 not installed")
class TestWorkflowGenerator(unittest.TestCase):
    def test_generate_ows(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".ows", delete=False) as f:
            out_path = f.name

        result = srv.tool_generate_ows_workflow({
            "pipeline": [
                {"type": "file", "title": "Load CSV"},
                {"type": "preprocess", "title": "Preprocess"},
                {"type": "random_forest", "title": "Random Forest"},
                {"type": "test_and_score", "title": "Test & Score"},
            ],
            "links": [[0, 1], [1, 2], [2, 3], [1, 3]],
            "output_path": out_path,
            "title": "Test Workflow",
        })
        self.assertNotIn("error", result, msg=result.get("error", ""))
        self.assertTrue(os.path.exists(out_path))
        content = open(out_path).read()
        self.assertIn("<?xml", content)
        self.assertIn("OWFile", content)
        self.assertIn("OWRandomForest", content)
        os.unlink(out_path)


@unittest.skipUnless(ORANGE, "Orange3 not installed")
class TestRunPython(unittest.TestCase):
    def test_basic_exec(self):
        result = srv.tool_run_python({
            "code": "_result = {'value': 42}"
        })
        self.assertNotIn("error", result)
        self.assertEqual(result["result"]["value"], 42)

    def test_print_captured(self):
        result = srv.tool_run_python({
            "code": "print('hello orange')"
        })
        self.assertIn("hello orange", result["stdout"])

    def test_orange_access(self):
        result = srv.tool_run_python({
            "code": "data = Table('iris'); _result = {'rows': len(data)}"
        })
        self.assertNotIn("error", result)
        self.assertGreater(result["result"]["rows"], 0)


class TestHandleRequest(unittest.TestCase):
    """Test the JSON-RPC dispatch layer."""

    def test_initialize(self):
        resp = srv.handle_request({
            "jsonrpc": "2.0", "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "clientInfo": {}},
        })
        self.assertEqual(resp["result"]["serverInfo"]["name"], "orange3-mcp")

    def test_tools_list(self):
        resp = srv.handle_request({
            "jsonrpc": "2.0", "id": 2,
            "method": "tools/list",
            "params": {},
        })
        tools = resp["result"]["tools"]
        names = [t["name"] for t in tools]
        for expected in ["ping", "load_data", "train_model", "generate_ows_workflow"]:
            self.assertIn(expected, names)

    def test_unknown_method(self):
        resp = srv.handle_request({
            "jsonrpc": "2.0", "id": 3,
            "method": "unknown/method",
            "params": {},
        })
        self.assertIn("error", resp)

    def test_notifications_initialized_returns_none(self):
        resp = srv.handle_request({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        })
        self.assertIsNone(resp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
