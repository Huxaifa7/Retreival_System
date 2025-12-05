#!/usr/bin/env python
"""Quick test runner to check test status."""
import subprocess
import sys

def run_tests():
    """Run pytest with timeout and capture output."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short", "--timeout=10"],
            capture_output=True,
            text=True,
            timeout=120
        )
        print(result.stdout)
        print(result.stderr)
        return result.returncode
    except subprocess.TimeoutExpired:
        print("Tests timed out after 120 seconds")
        return 1
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(run_tests())
