#!/usr/bin/env python
"""
Verify that all RQ frameworks can be imported and initialized
"""

import sys
from tempfile import TemporaryDirectory
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / 'experiments' / 'scripts' / 'utils'))
sys.path.insert(0, str(Path(__file__).parent / 'experiments'))

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_rq1_framework(output_dir):
    from experiments.scripts.runners.run_rq1_security import RQ1_CONFIG, SecurityExperiment

    experiment = SecurityExperiment(RQ1_CONFIG, output_dir=output_dir)
    assert experiment.config == RQ1_CONFIG
    assert experiment.output_dir.is_dir()


def test_rq1_framework(tmp_path):
    """Initialize the RQ1 runner with its maintained configuration."""
    check_rq1_framework(tmp_path)


def test_rq2_framework():
    """Test RQ2 framework"""
    try:
        from experiments.scripts.runners.run_rq2_ablation import AblationStudyExperiment, RQ2_ABLATION_CONFIG
        logger.info("[PASS] RQ2 framework imported successfully")

        # Try to initialize
        exp = AblationStudyExperiment(RQ2_ABLATION_CONFIG)
        logger.info("[PASS] RQ2 AblationStudyExperiment initialized")
        return True
    except Exception as e:
        logger.error(f"[FAIL] RQ2 framework failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_rq3_framework():
    """Test RQ3 framework"""
    try:
        from experiments.scripts.runners.run_rq3_overhead import OverheadExperiment, RQ3_CONFIG
        logger.info("[PASS] RQ3 framework imported successfully")

        # Try to initialize
        exp = OverheadExperiment(RQ3_CONFIG)
        logger.info("[PASS] RQ3 OverheadExperiment initialized")
        return True
    except Exception as e:
        logger.error(f"[FAIL] RQ3 framework failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_rq4_framework():
    """Test RQ4 framework"""
    try:
        from experiments.scripts.runners.run_rq4_incentive import IncentiveExperiment, RQ4_CONFIG
        logger.info("[PASS] RQ4 framework imported successfully")

        # Try to initialize
        exp = IncentiveExperiment(RQ4_CONFIG)
        logger.info("[PASS] RQ4 IncentiveExperiment initialized")
        return True
    except Exception as e:
        logger.error(f"[FAIL] RQ4 framework failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def _check_rq1_standalone():
    with TemporaryDirectory(prefix="polbfl-rq1-") as directory:
        check_rq1_framework(Path(directory))


def main():
    """Run all framework tests"""
    logger.info("="*70)
    logger.info("RQ Framework Verification")
    logger.info("="*70)

    tests = [
        ("RQ1 Security Evaluation", _check_rq1_standalone),
        ("RQ2 Ablation Study", test_rq2_framework),
        ("RQ3 Overhead Analysis", test_rq3_framework),
        ("RQ4 Incentive Mechanism", test_rq4_framework),
    ]

    results = []
    for test_name, test_func in tests:
        logger.info(f"\nTesting: {test_name}")
        try:
            result = test_func() is not False
        except Exception:
            logger.exception("Framework check failed: %s", test_name)
            result = False
        results.append((test_name, result))

    # Summary
    logger.info("\n" + "="*70)
    logger.info("Framework Verification Summary")
    logger.info("="*70)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "[PASS] PASS" if result else "[FAIL] FAIL"
        logger.info(f"{status}: {test_name}")

    logger.info(f"\nTotal: {passed}/{total} frameworks verified")
    logger.info("="*70)

    return passed == total

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

