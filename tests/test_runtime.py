import sys

from agentrl.runtime import runtime_snapshot


def test_core_runtime_snapshot_does_not_import_torch_by_default():
    was_imported = "torch" in sys.modules
    snapshot = runtime_snapshot()
    assert snapshot["python"]
    assert snapshot["platform"]
    assert "accelerator" not in snapshot
    assert ("torch" in sys.modules) is was_imported
