import subprocess
import tempfile
import textwrap
import os
from pathlib import Path

def run_tests_node(state: DebugAgentState) -> DebugAgentState:
    """Execute tests against generated code and capture results.

    This node runs pytest in a temporary directory and parses the
    output to determine pass/fail status. A temporary directory is not
    a sandbox: the generated code runs with this process's permissions
    and network access, so in production run it in an isolated
    container (for example Docker with no network) instead.
    """
    # Create temporary directory for test execution
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        # Write generated code to file
        code_file = tmpdir_path / "solution.py"
        code_file.write_text(state["generated_code"])

        # Write test file (in real implementation, this would come from state)
        test_file = tmpdir_path / "test_solution.py"
        test_content = (
            "import pytest\n"
            "from solution import *\n"
            "\n"
            "# Test cases derived from requirements\n"
            # The suite may be written indented (as in the workflow example), so dedent it
            f"{textwrap.dedent(state.get('test_suite', '# No tests provided'))}\n"
        )
        test_file.write_text(test_content)

        # Run pytest with minimal output. Generated code can loop forever,
        # so stop it after a fixed time and treat that as a failure.
        try:
            result = subprocess.run(
                ["pytest", str(test_file), "-v", "--tb=short"],
                capture_output=True,
                text=True,
                cwd=tmpdir,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return {
                "test_status": TestStatus.FAILED,
                "test_output": "Tests did not finish within 60 seconds.",
                "passed_tests": 0,
                "failed_tests": 0
            }

        # Parse pytest output
        test_output = result.stdout + "\n" + result.stderr

        # Count passed/failed from pytest summary line
        # Format: "X passed, Y failed in Z.ZZs"
        passed = 0
        failed = 0
        for line in test_output.split("\n"):
            if "passed" in line.lower():
                try:
                    passed = int(line.split("passed")[0].strip().split()[-1])
                except (ValueError, IndexError):
                    pass
            if "failed" in line.lower():
                try:
                    failed = int(line.split("failed")[0].strip().split()[-1])
                except (ValueError, IndexError):
                    pass

        # Determine status
        if failed == 0 and passed > 0:
            status = TestStatus.PASSED
        elif failed > 0:
            status = TestStatus.FAILED
        else:
            status = TestStatus.NOT_RUN

        return {
            "test_status": status,
            "test_output": test_output,
            "passed_tests": passed,
            "failed_tests": failed
        }
