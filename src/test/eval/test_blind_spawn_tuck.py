import pytest

from emet.eval.blind_spawn_tuck import validate_layout_splits


def test_layout_cannot_leak_between_training_and_evaluation():
    train = {"id": "layout_1_reset_0", "layout": "kitchen_1", "split": "train"}
    validate_layout_splits([train, {"id": "layout_2_reset_0", "layout": "kitchen_2", "split": "test"}])
    with pytest.raises(ValueError, match="layout .* appears in multiple splits"):
        validate_layout_splits([train, {"id": "layout_1_reset_1", "layout": "kitchen_1", "split": "test"}])
