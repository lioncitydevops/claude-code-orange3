#!/usr/bin/env python3
"""
orange3_mcp_server.py
=====================
An MCP (Model Context Protocol) server that exposes Orange3 as a set of
tools for Claude Code to call.

Claude Code treats Orange3 as a tool environment: it can load data,
inspect schemas, run preprocessing, train models, evaluate results,
and generate .ows workflow files — all through structured tool calls.

Run with:
    python orange3_mcp_server.py

Configure in Claude Code's MCP config (mcp_config.json).

Protocol: JSON-RPC 2.0 over stdio (MCP standard).
"""

import sys
import json
import traceback
import io
import os
from typing import Any, Dict, List, Optional

# ── Orange3 imports (graceful degradation if not installed) ──────────────────
try:
    import numpy as np
    import Orange
    from Orange.data import Table, Domain, ContinuousVariable, DiscreteVariable, StringVariable
    from Orange.preprocess import Impute, Normalize, RemoveNaNColumns
    from Orange.classification import (
        LogisticRegressionLearner, RandomForestLearner,
        SVMLearner, NaiveBayesLearner, TreeLearner,
    )
    from Orange.regression import (
        LinearRegressionLearner, RandomForestRegressionLearner,
        RidgeRegressionLearner,
    )
    from Orange.evaluation import CrossValidation, TestOnTrainingData, CA, AUC, RMSE, R2
    from Orange.preprocess.score import InfoGain, Gini, UnivariateLinearRegression
    ORANGE_AVAILABLE = True
except ImportError:
    ORANGE_AVAILABLE = False

# ── State ────────────────────────────────────────────────────────────────────
_state: Dict[str, Any] = {
    "datasets": {},        # name -> Orange Table
    "models": {},          # name -> trained model
    "results": {},         # name -> evaluation Results
    "last_error": None,
}


# ═════════════════════════════════════════════════════════════════════════════
# Tool implementations
# ═════════════════════════════════════════════════════════════════════════════

def tool_ping(args: dict) -> dict:
    return {
        "status": "ok",
        "orange_available": ORANGE_AVAILABLE,
        "orange_version": Orange.__version__ if ORANGE_AVAILABLE else None,
        "loaded_datasets": list(_state["datasets"].keys()),
        "trained_models": list(_state["models"].keys()),
    }


def tool_load_data(args: dict) -> dict:
    """Load a dataset from file or built-in Orange dataset name."""
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    path: str = args.get("path", "")
    name: str = args.get("name", os.path.splitext(os.path.basename(path))[0] or path)

    try:
        data = Table(path)
        _state["datasets"][name] = data
        domain = data.domain

        attr_info = []
        for a in domain.attributes:
            if isinstance(a, ContinuousVariable):
                attr_info.append({"name": a.name, "type": "continuous"})
            elif isinstance(a, DiscreteVariable):
                attr_info.append({"name": a.name, "type": "discrete", "values": list(a.values)})
            else:
                attr_info.append({"name": a.name, "type": "string"})

        class_info = None
        if domain.class_var:
            cv = domain.class_var
            if isinstance(cv, DiscreteVariable):
                class_info = {"name": cv.name, "type": "discrete", "values": list(cv.values)}
            else:
                class_info = {"name": cv.name, "type": "continuous"}

        # Basic stats
        n_missing = int(np.isnan(data.X.astype(float)).sum()) if data.X.size else 0

        return {
            "name": name,
            "rows": len(data),
            "n_features": len(domain.attributes),
            "n_class_vars": len(domain.class_vars),
            "n_metas": len(domain.metas),
            "missing_values": n_missing,
            "attributes": attr_info,
            "class_var": class_info,
        }
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}


def tool_describe_data(args: dict) -> dict:
    """Return per-column descriptive statistics."""
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    ds_name = args.get("dataset")
    data = _state["datasets"].get(ds_name)
    if data is None:
        return {"error": f"Dataset '{ds_name}' not loaded. Call load_data first."}

    stats = []
    X = data.X.astype(float)
    for i, attr in enumerate(data.domain.attributes):
        col = X[:, i]
        valid = col[~np.isnan(col)]
        if isinstance(attr, ContinuousVariable) and len(valid):
            stats.append({
                "feature": attr.name,
                "type": "continuous",
                "count": int(len(valid)),
                "missing": int(np.isnan(col).sum()),
                "mean": round(float(valid.mean()), 6),
                "std":  round(float(valid.std()),  6),
                "min":  round(float(valid.min()),  6),
                "max":  round(float(valid.max()),  6),
                "q25":  round(float(np.percentile(valid, 25)), 6),
                "q75":  round(float(np.percentile(valid, 75)), 6),
            })
        elif isinstance(attr, DiscreteVariable):
            from collections import Counter
            vals = [attr.values[int(v)] for v in col if not np.isnan(v)]
            counts = Counter(vals)
            stats.append({
                "feature": attr.name,
                "type": "discrete",
                "count": len(vals),
                "missing": int(np.isnan(col).sum()),
                "value_counts": dict(counts.most_common()),
            })

    # Class variable
    if data.domain.class_var and data.Y.size:
        cv = data.domain.class_var
        if isinstance(cv, DiscreteVariable):
            from collections import Counter
            vals = [cv.values[int(v)] for v in data.Y if not np.isnan(v)]
            stats.append({
                "feature": f"[CLASS] {cv.name}",
                "type": "discrete",
                "value_counts": dict(Counter(vals)),
            })
        else:
            y = data.Y[~np.isnan(data.Y)]
            stats.append({
                "feature": f"[CLASS] {cv.name}",
                "type": "continuous",
                "mean": round(float(y.mean()), 6),
                "std":  round(float(y.std()),  6),
                "min":  round(float(y.min()),  6),
                "max":  round(float(y.max()),  6),
            })

    return {"dataset": ds_name, "statistics": stats}


def tool_preprocess(args: dict) -> dict:
    """
    Apply preprocessing steps to a dataset and save as a new dataset.

    steps: list of step names:
      - "impute_mean"     : impute missing with mean
      - "normalize"       : normalise continuous features to [0,1]
      - "remove_nan_cols" : drop columns with >50% missing
    """
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    ds_name  = args.get("dataset")
    out_name = args.get("output_name", f"{ds_name}_preprocessed")
    steps    = args.get("steps", ["impute_mean", "normalize"])

    data = _state["datasets"].get(ds_name)
    if data is None:
        return {"error": f"Dataset '{ds_name}' not found"}

    applied = []
    try:
        if "remove_nan_cols" in steps:
            data = RemoveNaNColumns()(data)
            applied.append("remove_nan_cols")
        if "impute_mean" in steps:
            data = Impute()(data)
            applied.append("impute_mean")
        if "normalize" in steps:
            data = Normalize()(data)
            applied.append("normalize")

        _state["datasets"][out_name] = data
        return {
            "input": ds_name,
            "output": out_name,
            "steps_applied": applied,
            "rows": len(data),
            "features": len(data.domain.attributes),
        }
    except Exception as e:
        return {"error": str(e)}


def tool_train_model(args: dict) -> dict:
    """
    Train a classifier or regressor on a dataset.

    algorithm: "logistic_regression" | "random_forest" | "svm" | "naive_bayes"
               | "decision_tree" | "linear_regression" | "ridge"
               | "rf_regression"
    """
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    ds_name   = args.get("dataset")
    algorithm = args.get("algorithm", "random_forest")
    model_name = args.get("model_name", f"{algorithm}_{ds_name}")
    params    = args.get("params", {})

    data = _state["datasets"].get(ds_name)
    if data is None:
        return {"error": f"Dataset '{ds_name}' not found"}
    if not data.domain.class_var:
        return {"error": "Dataset has no class variable. Set a target column first."}

    LEARNERS = {
        "logistic_regression": LogisticRegressionLearner,
        "random_forest":       RandomForestLearner,
        "svm":                 SVMLearner,
        "naive_bayes":         NaiveBayesLearner,
        "decision_tree":       TreeLearner,
        "linear_regression":   LinearRegressionLearner,
        "ridge":               RidgeRegressionLearner,
        "rf_regression":       RandomForestRegressionLearner,
    }

    LearnerClass = LEARNERS.get(algorithm)
    if LearnerClass is None:
        return {"error": f"Unknown algorithm '{algorithm}'. Choose from: {list(LEARNERS)}"}

    try:
        learner = LearnerClass(**params)
        model   = learner(data)
        _state["models"][model_name] = (model, learner, ds_name)
        return {
            "model_name": model_name,
            "algorithm": algorithm,
            "dataset": ds_name,
            "class_var": data.domain.class_var.name,
            "params": params,
            "status": "trained",
        }
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}


def tool_evaluate_model(args: dict) -> dict:
    """
    Evaluate trained model via cross-validation or test-on-train.

    method: "cross_validation" (default) | "test_on_train"
    folds: number of CV folds (default 5)
    """
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    model_name = args.get("model_name")
    method     = args.get("method", "cross_validation")
    folds      = int(args.get("folds", 5))

    entry = _state["models"].get(model_name)
    if entry is None:
        return {"error": f"Model '{model_name}' not found. Train it first."}

    model, learner, ds_name = entry
    data = _state["datasets"].get(ds_name)
    if data is None:
        return {"error": f"Original dataset '{ds_name}' not found"}

    try:
        if method == "cross_validation":
            results = CrossValidation(data, [learner], k=folds)
        else:
            results = TestOnTrainingData(data, [learner])

        cv = data.domain.class_var
        metrics = {}

        if isinstance(cv, DiscreteVariable):
            metrics["CA"]  = round(float(CA(results)[0]),  4)
            try:
                metrics["AUC"] = round(float(AUC(results)[0]), 4)
            except Exception:
                metrics["AUC"] = "N/A (multiclass)"
        else:
            metrics["RMSE"] = round(float(RMSE(results)[0]), 4)
            metrics["R2"]   = round(float(R2(results)[0]),   4)

        _state["results"][model_name] = results
        return {
            "model_name": model_name,
            "method": method,
            "folds": folds if method == "cross_validation" else None,
            "metrics": metrics,
        }
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}


def tool_feature_importance(args: dict) -> dict:
    """Return feature importance scores for a trained model or via Info Gain."""
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    model_name = args.get("model_name")
    ds_name    = args.get("dataset")

    if model_name:
        entry = _state["models"].get(model_name)
        if entry is None:
            return {"error": f"Model '{model_name}' not found"}
        model, _, ds_name = entry
        data = _state["datasets"].get(ds_name)
        if hasattr(model, "skl_model") and hasattr(model.skl_model, "feature_importances_"):
            imp = model.skl_model.feature_importances_
            attrs = [a.name for a in data.domain.attributes]
            ranked = sorted(zip(attrs, imp.tolist()), key=lambda x: -x[1])
            return {"source": "model", "importances": [{"feature": f, "importance": round(v, 6)} for f, v in ranked]}

    # Fallback: Info Gain
    if ds_name:
        data = _state["datasets"].get(ds_name)
        if data is None:
            return {"error": f"Dataset '{ds_name}' not found"}
        try:
            cv = data.domain.class_var
            if isinstance(cv, DiscreteVariable):
                scorer = InfoGain()
            else:
                scorer = UnivariateLinearRegression()
            scores = scorer(data)
            attrs = [a.name for a in data.domain.attributes]
            ranked = sorted(zip(attrs, scores.tolist()), key=lambda x: -x[1])
            return {"source": "info_gain", "importances": [{"feature": f, "score": round(v, 6)} for f, v in ranked]}
        except Exception as e:
            return {"error": str(e)}

    return {"error": "Provide model_name or dataset"}


def tool_sample_data(args: dict) -> dict:
    """Return the first N rows of a dataset as JSON records."""
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    ds_name = args.get("dataset")
    n       = int(args.get("n", 5))
    data    = _state["datasets"].get(ds_name)
    if data is None:
        return {"error": f"Dataset '{ds_name}' not found"}

    domain = data.domain
    records = []
    for row in data[:n]:
        record = {}
        for attr in domain.attributes:
            val = row[attr]
            record[attr.name] = None if str(val) == "?" else (
                float(val) if isinstance(attr, ContinuousVariable) else str(val)
            )
        if domain.class_var:
            record[f"[class] {domain.class_var.name}"] = str(row.get_class())
        records.append(record)

    return {"dataset": ds_name, "n": n, "records": records}


def tool_generate_ows_workflow(args: dict) -> dict:
    """
    Generate an Orange3 .ows workflow XML file from a pipeline specification.

    pipeline: list of step dicts, each with:
      - type: "file" | "data_table" | "preprocess" | "feature_selection" |
              "logistic_regression" | "random_forest" | "svm" | "naive_bayes" |
              "decision_tree" | "test_and_score" | "confusion_matrix" |
              "box_plot" | "scatter_plot" | "distributions"
      - title: display name (optional)

    links: list of [source_index, sink_index] pairs

    output_path: path to write the .ows file
    """
    pipeline   = args.get("pipeline", [])
    links      = args.get("links", [])
    out_path   = args.get("output_path", "workflow.ows")
    wf_title   = args.get("title", "Claude-Generated Workflow")

    # Widget definitions: (qualified_name, project, version, x, y)
    WIDGET_MAP = {
        "file":              ("Orange.widgets.data.owfile.OWFile",              "Orange3", "3.36.0"),
        "data_table":        ("Orange.widgets.data.owtable.OWDataTable",        "Orange3", "3.36.0"),
        "preprocess":        ("Orange.widgets.preprocess.owpreprocess.OWPreprocess", "Orange3", "3.36.0"),
        "feature_selection": ("Orange.widgets.data.owfeaturestatistics.OWFeatureStatistics", "Orange3", "3.36.0"),
        "logistic_regression": ("Orange.widgets.model.owlogisticregression.OWLogisticRegression", "Orange3", "3.36.0"),
        "random_forest":     ("Orange.widgets.model.owrandomforest.OWRandomForest",  "Orange3", "3.36.0"),
        "svm":               ("Orange.widgets.model.owsvm.OWSVM",               "Orange3", "3.36.0"),
        "naive_bayes":       ("Orange.widgets.model.ownaivebayes.OWNaiveBayes",  "Orange3", "3.36.0"),
        "decision_tree":     ("Orange.widgets.model.owtree.OWTreeLearner",       "Orange3", "3.36.0"),
        "test_and_score":    ("Orange.widgets.evaluate.owtestandscore.OWTestAndScore", "Orange3", "3.36.0"),
        "confusion_matrix":  ("Orange.widgets.evaluate.owconfusionmatrix.OWConfusionMatrix", "Orange3", "3.36.0"),
        "box_plot":          ("Orange.widgets.visualize.owboxplot.OWBoxPlot",   "Orange3", "3.36.0"),
        "scatter_plot":      ("Orange.widgets.visualize.owscatterplot.OWScatterPlot", "Orange3", "3.36.0"),
        "distributions":     ("Orange.widgets.visualize.owdistributions.OWDistributions", "Orange3", "3.36.0"),
    }

    # Layout: arrange in a simple left-to-right grid
    COLS = 4
    COL_W, ROW_H = 180, 130
    START_X, START_Y = 80, 100

    nodes_xml = []
    for i, step in enumerate(pipeline):
        wtype  = step.get("type", "data_table")
        title  = step.get("title", wtype.replace("_", " ").title())
        qual, proj, ver = WIDGET_MAP.get(wtype, WIDGET_MAP["data_table"])
        col = i % COLS
        row = i // COLS
        x   = START_X + col * COL_W
        y   = START_Y + row * ROW_H
        nodes_xml.append(
            f'  <node id="{i}" name="{title}" qualified_name="{qual}" '
            f'project_name="{proj}" version="{ver}" '
            f'position="({x}, {y})" />'
        )

    links_xml = []
    for li, (src, snk) in enumerate(links):
        links_xml.append(
            f'  <link id="{li}" source_node_id="{src}" sink_node_id="{snk}" '
            f'source_channel="Data" sink_channel="Data" enabled="true" />'
        )

    ows = f"""<?xml version='1.0' encoding='utf-8'?>
<scheme version="2.0" title="{wf_title}" description="Generated by Claude Code via orange3-mcp">
 <nodes>
{chr(10).join(nodes_xml)}
 </nodes>
 <links>
{chr(10).join(links_xml)}
 </links>
 <annotations />
 <thumbnail />
 <node_properties />
</scheme>
"""

    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(ows)
        return {
            "status": "ok",
            "output_path": out_path,
            "nodes": len(pipeline),
            "links": len(links),
            "title": wf_title,
        }
    except Exception as e:
        return {"error": str(e), "ows_content": ows}


def tool_run_python(args: dict) -> dict:
    """
    Execute arbitrary Python/Orange3 code and return stdout + result dict.
    The execution context has: np, Orange, Table, _state (shared server state).

    CAUTION: This is a power-user tool. Use for custom transformations.
    """
    if not ORANGE_AVAILABLE:
        return {"error": "Orange3 not installed"}

    code = args.get("code", "")
    if not code.strip():
        return {"error": "No code provided"}

    stdout_capture = io.StringIO()
    local_ns = {
        "np":      np,
        "Orange":  Orange,
        "Table":   Table,
        "_state":  _state,
        "_result": {},
    }

    import contextlib
    try:
        with contextlib.redirect_stdout(stdout_capture):
            exec(compile(code, "<claude_code>", "exec"), local_ns)
        return {
            "stdout": stdout_capture.getvalue(),
            "result": local_ns.get("_result", {}),
        }
    except Exception as e:
        return {
            "error": str(e),
            "traceback": traceback.format_exc(),
            "stdout": stdout_capture.getvalue(),
        }


def tool_list_state(args: dict) -> dict:
    """Return a summary of all loaded datasets and trained models."""
    datasets = {}
    for name, data in _state["datasets"].items():
        datasets[name] = {"rows": len(data), "features": len(data.domain.attributes)}

    models = {}
    for name, entry in _state["models"].items():
        _, _, ds = entry
        evaluated = name in _state["results"]
        models[name] = {"dataset": ds, "evaluated": evaluated}

    return {"datasets": datasets, "models": models}


# ═════════════════════════════════════════════════════════════════════════════
# Tool registry
# ═════════════════════════════════════════════════════════════════════════════

TOOLS = {
    "ping":                  (tool_ping,                 "Check server status and Orange3 availability"),
    "load_data":             (tool_load_data,             "Load a dataset from file path or Orange3 built-in name"),
    "describe_data":         (tool_describe_data,         "Compute per-column descriptive statistics"),
    "preprocess":            (tool_preprocess,            "Apply preprocessing (impute, normalize, remove nan cols)"),
    "train_model":           (tool_train_model,           "Train a classifier or regressor"),
    "evaluate_model":        (tool_evaluate_model,        "Evaluate a model with cross-validation"),
    "feature_importance":    (tool_feature_importance,    "Get feature importance or Info Gain scores"),
    "sample_data":           (tool_sample_data,           "Get first N rows of a dataset as JSON"),
    "generate_ows_workflow": (tool_generate_ows_workflow, "Generate a .ows Orange3 workflow file"),
    "run_python":            (tool_run_python,            "Execute arbitrary Python/Orange3 code"),
    "list_state":            (tool_list_state,            "List all loaded datasets and trained models"),
}


# ═════════════════════════════════════════════════════════════════════════════
# MCP stdio server (JSON-RPC 2.0)
# ═════════════════════════════════════════════════════════════════════════════

def _make_tool_schema(name: str, description: str) -> dict:
    """Minimal input schema — Claude Code is lenient about parameter schemas."""
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        },
    }


def handle_request(req: dict) -> dict:
    method = req.get("method", "")
    rid    = req.get("id")
    params = req.get("params", {})

    def ok(result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def err(code, msg):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}}

    # ── MCP handshake ────────────────────────────────────────────────────────
    if method == "initialize":
        return ok({
            "protocolVersion": "2024-11-05",
            "capabilities":    {"tools": {}},
            "serverInfo":      {"name": "orange3-mcp", "version": "1.0.0"},
        })

    if method == "notifications/initialized":
        return None  # fire-and-forget

    # ── Tool discovery ───────────────────────────────────────────────────────
    if method == "tools/list":
        tools_list = [
            _make_tool_schema(name, fn_desc[1])
            for name, fn_desc in TOOLS.items()
        ]
        return ok({"tools": tools_list})

    # ── Tool invocation ──────────────────────────────────────────────────────
    if method == "tools/call":
        tool_name = params.get("name")
        tool_args = params.get("arguments", {})
        fn_entry  = TOOLS.get(tool_name)
        if fn_entry is None:
            return err(-32601, f"Unknown tool: {tool_name}")
        try:
            result = fn_entry[0](tool_args)
            return ok({
                "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
            })
        except Exception as e:
            return ok({
                "content": [{"type": "text", "text": json.dumps({
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                })}],
                "isError": True,
            })

    return err(-32601, f"Method not found: {method}")


def main():
    """Run the MCP server over stdio."""
    print(
        json.dumps({"jsonrpc": "2.0", "method": "server/ready", "params": {}}),
        flush=True,
        file=sys.stderr,
    )

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        response = handle_request(req)
        if response is not None:
            print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
