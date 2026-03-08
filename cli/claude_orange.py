#!/usr/bin/env python3
"""
claude_orange.py
================
CLI launcher that starts the Orange3 MCP server and invokes Claude Code
with the correct MCP configuration.

Usage:
    python claude_orange.py                        # interactive session
    python claude_orange.py "analyse iris dataset" # one-shot task
    python claude_orange.py --task task.md         # task from file

Claude Code is invoked with:
    claude --mcp-config mcp_config.json [--print "<task>"]

The agent will then:
  1. Call ping to verify Orange3 is available
  2. Call load_data to load a dataset
  3. Call describe_data / feature_importance for EDA
  4. Call train_model + evaluate_model iteratively
  5. Call generate_ows_workflow to save a visual .ows file
  6. Report results in Markdown
"""

import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).parent.resolve()
MCP_CONFIG = HERE / "mcp_config.json"

DEFAULT_TASK = textwrap.dedent("""
    You are an expert data scientist. Use the Orange3 MCP tools to:

    1. Call `ping` to verify Orange3 is ready.
    2. Load the dataset provided (or use Orange3's built-in 'iris' dataset).
    3. Call `describe_data` to understand the feature distributions.
    4. Call `sample_data` to see example rows.
    5. Call `preprocess` with impute_mean and normalize.
    6. Call `feature_importance` on the preprocessed data.
    7. Train at least two classifiers (e.g., random_forest and logistic_regression).
    8. Call `evaluate_model` with 5-fold cross-validation for each.
    9. Compare metrics and recommend the best model.
    10. Call `generate_ows_workflow` to produce a complete .ows workflow file
        that reproduces this pipeline in the Orange3 GUI.
    11. Summarise all findings in a clear Markdown report including:
        - Dataset overview
        - Top 5 features by importance
        - Model comparison table
        - Recommended next steps
""").strip()


def check_claude_code():
    """Verify `claude` CLI is installed and accessible."""
    result = subprocess.run(
        ["claude", "--version"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print("❌  Claude Code CLI not found.")
        print("   Install with: npm install -g @anthropic-ai/claude-code")
        print("   Docs: https://docs.claude.ai/claude-code")
        sys.exit(1)
    return result.stdout.strip()


def run_interactive(task: str):
    """Launch Claude Code in interactive mode with Orange3 MCP wired in."""
    print(f"🟠  Orange3 MCP server: {MCP_CONFIG}")
    print(f"🤖  Starting Claude Code interactive session…\n")
    cmd = [
        "claude",
        "--mcp-config", str(MCP_CONFIG),
    ]
    if task:
        cmd += ["--print", task]
    subprocess.run(cmd)


def run_oneshot(task: str, output_dir: str = "."):
    """Run a single task non-interactively, saving the Markdown report."""
    print(f"🟠  Task: {task[:80]}…")
    print(f"📂  Output dir: {output_dir}")

    cmd = [
        "claude",
        "--mcp-config", str(MCP_CONFIG),
        "--print", task,
        "--output-format", "text",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=output_dir)
    report = result.stdout.strip()
    if result.returncode != 0:
        print(f"❌  Claude Code error:\n{result.stderr}")
        sys.exit(result.returncode)

    report_path = Path(output_dir) / "claude_orange_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n✅  Report saved to: {report_path}")
    print("\n--- REPORT PREVIEW ---\n")
    print(report[:2000])
    if len(report) > 2000:
        print(f"\n… ({len(report) - 2000} more characters in report file)")


def main():
    parser = argparse.ArgumentParser(
        description="claude-orange: Agentic data science with Claude Code + Orange3"
    )
    parser.add_argument(
        "task", nargs="?", default="",
        help="Natural language task description (omit for interactive mode)",
    )
    parser.add_argument(
        "--task-file", "-f",
        help="Read task description from a Markdown or text file",
    )
    parser.add_argument(
        "--output-dir", "-o", default=".",
        help="Directory for output files (default: current directory)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Just check that Claude Code and Orange3 MCP are available",
    )

    args = parser.parse_args()

    # Check
    version = check_claude_code()
    print(f"✅  Claude Code: {version}")

    if args.check:
        print("✅  MCP config:", MCP_CONFIG)
        sys.exit(0)

    # Determine task
    task = args.task
    if args.task_file:
        task = Path(args.task_file).read_text(encoding="utf-8").strip()
    if not task:
        task = ""  # interactive mode uses DEFAULT_TASK as initial prompt hint

    os.makedirs(args.output_dir, exist_ok=True)

    if task:
        run_oneshot(task, args.output_dir)
    else:
        print("\nNo task provided — launching interactive session.")
        print("Suggested starter prompt:\n")
        print(DEFAULT_TASK)
        print()
        run_interactive(DEFAULT_TASK)


if __name__ == "__main__":
    main()
