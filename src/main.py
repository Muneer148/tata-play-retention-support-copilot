"""Main orchestrator for the Tata Play Capstone Project.

Executes all four parts in sequence from a fresh checkout.
Uses fixed random seeds for reproducibility.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run_part_a():
    """Run Part A: Data Foundation."""
    print("\n" + "=" * 70)
    print("EXECUTING PART A: Data Foundation")
    print("=" * 70)
    from src.part_a import part_a_run
    part_a_run()

def run_part_b():
    """Run Part B: Churn Prediction."""
    print("\n" + "=" * 70)
    print("EXECUTING PART B: Churn Prediction")
    print("=" * 70)
    from src.part_b import part_b_run
    part_b_run()

def run_part_c():
    """Run Part C: Segmentation and Revenue at Risk."""
    print("\n" + "=" * 70)
    print("EXECUTING PART C: Segmentation and Revenue at Risk")
    print("=" * 70)
    from src.part_c import part_c_run
    part_c_run()

def run_part_d():
    """Run Part D: Support Copilot."""
    print("\n" + "=" * 70)
    print("EXECUTING PART D: Support Copilot")
    print("=" * 70)
    from src.part_d import part_d_run
    part_d_run()

def main():
    """Run the complete capstone pipeline."""
    print("=" * 70)
    print("TATA PLAY SUBSCRIBER RETENTION & SUPPORT COPILOT")
    print("IIT Patna Capstone Project - Full Execution")
    print("=" * 70)

    success = True

    try:
        run_part_a()
    except Exception as e:
        print(f"Part A failed: {e}")
        success = False

    if success:
        try:
            run_part_b()
        except Exception as e:
            print(f"Part B failed: {e}")
            success = False

    if success:
        try:
            run_part_c()
        except Exception as e:
            print(f"Part C failed: {e}")
            success = False

    if success:
        try:
            run_part_d()
        except Exception as e:
            print(f"Part D failed: {e}")
            success = False

    # Report final status
    print("\n" + "=" * 70)
    if success:
        print("PROJECT EXECUTION COMPLETE")
    else:
        print("PROJECT EXECUTION FAILED - see errors above")
    print("=" * 70)
    print("Check the outputs/ directory for results.")
    print("Check the sql/ directory for SQL queries and database.")
    print("Check the data/clean/ directory for cleaned datasets.")
    return success


if __name__ == "__main__":
    sys.exit(0 if main() else 1)