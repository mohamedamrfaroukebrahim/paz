import os
import json
import argparse
import functools
import importlib.util

import numpy as np
import pytest

from paz.datasets import coco, oversampling
from paz.models.detection import rf_detr

CLASS_NAMES = ["crab", "fish", "lobster"]
SPLIT_CLASSES = dict(train=[[1], [0], [1, 2], [1]], val=[[1], [2]])


@functools.cache
def load_fine_tune():
    return load_module("fine_tune.py", "underwater_detection_fine_tune")


@functools.cache
def load_train():
    return load_module("train.py", "underwater_detection_train")


def load_module(filename, name):
    path = os.path.join(os.path.dirname(__file__), filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_boxes(class_args):
    boxes = np.tile([[0.0, 0.0, 8.0, 8.0]], (len(class_args), 1))
    return np.column_stack([boxes, class_args]).astype("float32")


def build_split(split):
    class_lists = SPLIT_CLASSES[split]
    paths = [f"{split}_{arg}.jpg" for arg in range(len(class_lists))]
    return paths, [build_boxes(class_args) for class_args in class_lists]


def install_fake_coco(monkeypatch):
    calls = []

    def load_class_names(root):
        calls.append(("names", root))
        return list(CLASS_NAMES)

    def load(root, split, class_names):
        calls.append(("load", root, split, tuple(class_names)))
        return build_split(split)

    monkeypatch.setattr(coco, "load_class_names", load_class_names)
    monkeypatch.setattr(coco, "load", load)
    return calls


class FakeModel:
    def __init__(self, events):
        self.events = events

    def load_weights(self, path, skip_mismatch=False):
        self.events.append(("load", path, skip_mismatch))


def install_fake_builder(monkeypatch):
    events = []

    def build(num_classes, num_groups):
        events.append(("build", num_classes, num_groups))
        return FakeModel(events)

    def reset_class_heads(model):
        events.append(("reset", model))

    monkeypatch.setitem(load_fine_tune().VARIANTS, "nano", build)
    monkeypatch.setattr(rf_detr, "reset_class_heads", reset_class_heads)
    return events


def build_arguments(root, source_weights):
    paths = dict(root=root, source_weights=source_weights, run_dir="run")
    recipe = dict(variant="nano", epochs=100, num_copies=30, seed=42)
    rare_classes = "crab,lobster"
    return argparse.Namespace(**paths, **recipe, rare_classes=rare_classes)


def build_changes():
    paths = dict(root="other_root", source_weights="e11/best.weights.h5")
    recipe = dict(rare_classes="crab", num_copies=0, epochs=50)
    return dict(paths, **recipe)


def build_pinned(arguments):
    return load_fine_tune().build_parameters(arguments, 50, 24)


def write_source(folder, variant, num_groups):
    parameters = dict(variant=variant, num_groups=num_groups, seed=42)
    with open(folder / "parameters.json", "w") as json_file:
        json.dump(parameters, json_file)
    return str(folder / "best_total.weights.h5")


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def assert_same_detections(actual, expected):
    assert len(actual) == len(expected)
    for actual_boxes, expected_boxes in zip(actual, expected):
        assert np.array_equal(actual_boxes, expected_boxes)


@pytest.mark.parametrize("text", ["crab,lobster", " crab , lobster ,"])
def test_parse_class_names_splits_commas_and_strips_spaces(text):
    names = load_fine_tune().parse_class_names(text)
    assert names == ["crab", "lobster"]


def test_parse_class_names_of_an_empty_flag_is_empty():
    assert load_fine_tune().parse_class_names("") == []


def test_to_class_args_maps_rare_names_to_label_args():
    to_class_args = load_fine_tune().to_class_args
    assert list(to_class_args(CLASS_NAMES, ["crab", "lobster"])) == [0, 2]
    assert list(to_class_args(CLASS_NAMES, ["lobster"])) == [2]


@pytest.mark.parametrize("name", ["shark", "Crab", "lobsters"])
def test_to_class_args_rejects_a_name_that_is_not_exact(name):
    with pytest.raises(ValueError, match=name):
        load_fine_tune().to_class_args(CLASS_NAMES, ["crab", name])


def test_oversample_repeats_the_images_of_rare_classes():
    paths, detections = build_split("train")
    expected = oversampling.repeat_rare_images(paths, detections, [0, 2], 3)
    actual = load_fine_tune().oversample(paths, detections, [0, 2], 3)
    assert actual[0] == expected[0]
    assert_same_detections(actual[1], expected[1])
    assert actual[2] == expected[2]
    assert actual[0][4:] == ["train_1.jpg"] * 3 + ["train_2.jpg"] * 3
    assert actual[2] == [0, 0, 0, 0, 1, 2, 3, 1, 2, 3]


def test_oversample_with_zero_copies_returns_the_originals(monkeypatch):
    def repeat_rare_images(*args):
        raise AssertionError("zero copies must not oversample")

    name = "repeat_rare_images"
    monkeypatch.setattr(oversampling, name, repeat_rare_images)
    paths, detections = build_split("val")
    actual = load_fine_tune().oversample(paths, detections, [0], 0)
    assert actual[0] == paths
    assert_same_detections(actual[1], detections)
    assert actual[2] == [0, 0]


def test_load_splits_reads_class_names_from_the_root(monkeypatch):
    calls = install_fake_coco(monkeypatch)
    class_names, _, _ = load_fine_tune().load_splits("root", ["crab"], 0)
    assert class_names == CLASS_NAMES
    assert ("names", "root") in calls
    assert ("load", "root", "train", tuple(CLASS_NAMES)) in calls
    assert ("load", "root", "val", tuple(CLASS_NAMES)) in calls
    assert len(calls) == 3


def test_load_splits_oversamples_the_train_split_only(monkeypatch):
    install_fake_coco(monkeypatch)
    load = load_fine_tune().load_splits
    _, train_data, validation_data = load("root", ["crab", "lobster"], 2)
    paths, detections = build_split("train")
    expected = oversampling.repeat_rare_images(paths, detections, [0, 2], 2)
    assert train_data[0] == expected[0]
    assert_same_detections(train_data[1], expected[1])
    assert train_data[2] == expected[2]
    paths, detections = build_split("val")
    assert len(validation_data) == 2
    assert validation_data[0] == paths
    assert_same_detections(validation_data[1], detections)


def test_load_splits_without_copies_keeps_every_split(monkeypatch):
    install_fake_coco(monkeypatch)
    load = load_fine_tune().load_splits
    _, train_data, _ = load("root", ["crab", "lobster"], 0)
    paths, detections = build_split("train")
    assert train_data[0] == paths
    assert_same_detections(train_data[1], detections)
    assert train_data[2] == [0, 0, 0, 0]


def test_load_splits_rejects_an_unknown_rare_class(monkeypatch):
    install_fake_coco(monkeypatch)
    with pytest.raises(ValueError, match="shark"):
        load_fine_tune().load_splits("root", ["shark"], 0)


def test_validate_source_weights_refuses_a_missing_file(tmp_path):
    path = tmp_path / "best.weights.h5"
    with pytest.raises(FileNotFoundError):
        load_fine_tune().validate_source_weights(str(path))
    path.write_bytes(b"")
    load_fine_tune().validate_source_weights(str(path))


def test_source_parameters_accept_the_same_model(tmp_path):
    path = write_source(tmp_path, "nano", 13)
    load_fine_tune().validate_source_parameters(path, "nano", 13)


def test_source_parameters_pass_without_a_parameters_file(tmp_path):
    path = str(tmp_path / "rf_detr_nano.weights.h5")
    load_fine_tune().validate_source_parameters(path, "large", 2)


@pytest.mark.parametrize("source", [("nano", 1), ("large", 13)])
def test_source_parameters_refuse_another_model(tmp_path, source):
    path = write_source(tmp_path, *source)
    validate = load_fine_tune().validate_source_parameters
    with pytest.raises(ValueError) as error:
        validate(path, "nano", 13)
    message = str(error.value)
    assert f"variant {source[0]}, num_groups {source[1]}" in message
    assert "variant nano, num_groups 13" in message


def test_build_model_checks_the_source_model_first(monkeypatch, tmp_path):
    events = install_fake_builder(monkeypatch)
    path = write_source(tmp_path, "nano", 1)
    (tmp_path / "best_total.weights.h5").write_bytes(b"")
    with pytest.raises(ValueError):
        load_fine_tune().build_model("nano", 3, 13, path)
    assert events == []


def test_build_model_checks_weights_first(monkeypatch, tmp_path):
    events = install_fake_builder(monkeypatch)
    path = str(tmp_path / "missing.weights.h5")
    with pytest.raises(FileNotFoundError):
        load_fine_tune().build_model("nano", 3, 13, path)
    assert events == []


def test_build_model_loads_and_resets_heads(monkeypatch, tmp_path):
    events = install_fake_builder(monkeypatch)
    path = tmp_path / "best_total.weights.h5"
    path.write_bytes(b"")
    model = load_fine_tune().build_model("nano", 3, 13, str(path))
    assert isinstance(model, FakeModel)
    expected = [("build", 3, 13), ("load", str(path), True)]
    assert events == expected + [("reset", model)]


def test_build_parameters_pins_absolute_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    arguments = build_arguments("north_sea", "e10/best.weights.h5")
    parameters = build_pinned(arguments)
    assert "run_dir" not in parameters
    assert parameters["root"] == os.path.abspath("north_sea")
    expected_weights = os.path.abspath("e10/best.weights.h5")
    assert parameters["source_weights"] == expected_weights
    assert parameters["rare_classes"] == "crab,lobster"
    assert parameters["num_copies"] == 30
    assert parameters["epochs"] == 100 and parameters["seed"] == 42
    assert parameters["steps_per_epoch"] == 50
    assert parameters["max_boxes"] == 24


def test_build_parameters_keeps_the_arguments(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    arguments = build_arguments("north_sea", "e10/best.weights.h5")
    build_pinned(arguments)
    assert arguments.root == "north_sea"
    assert arguments.run_dir == "run"


def test_resume_accepts_another_spelling(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    run_dir = str(tmp_path)
    relative = build_arguments("north_sea", "e10/best.weights.h5")
    absolute_root = os.path.abspath("north_sea")
    absolute_weights = os.path.abspath("e10/best.weights.h5")
    absolute = build_arguments(absolute_root, absolute_weights)
    load_train().pin_parameters(run_dir, build_pinned(relative))
    load_train().pin_parameters(run_dir, build_pinned(absolute))
    pinned = read_json(tmp_path / "parameters.json")
    assert pinned == build_pinned(relative)


@pytest.mark.parametrize("name", list(build_changes()))
def test_resume_refuses_a_changed_value(monkeypatch, tmp_path, name):
    monkeypatch.chdir(tmp_path)
    run_dir = str(tmp_path)
    arguments = build_arguments("north_sea", "e10/best.weights.h5")
    load_train().pin_parameters(run_dir, build_pinned(arguments))
    setattr(arguments, name, build_changes()[name])
    with pytest.raises(ValueError):
        load_train().pin_parameters(run_dir, build_pinned(arguments))
