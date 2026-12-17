import os
import csv
import json
import functools
import importlib.util

import numpy as np
import jax.numpy as jp
import pytest

import paz

NUM_CLASSES = 3
CLASS_NAMES = ["crab", "fish", "lobster"]
COUNT_KEYS = ("true_positives", "false_positives", "false_negatives")
RATE_KEYS = ("precision", "recall", "F1", "AP_50")
MEAN_KEYS = ("mAP_50", "macro_precision", "macro_recall", "macro_F1")


@functools.cache
def load_evaluate():
    path = os.path.join(os.path.dirname(__file__), "evaluate.py")
    name = "underwater_detection_evaluate"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_truth(rows):
    return np.array(rows, "float32").reshape(-1, 5)


def build_prediction(rows):
    array = np.array(rows, "float32").reshape(-1, 6)
    return array[:, :4], array[:, 4].astype("int32"), array[:, 5]


def match(prediction, ground_truth):
    args = (*prediction, ground_truth, 0.5)
    is_true = load_evaluate().match_detections(*args)
    return np.asarray(is_true, "bool").tolist()


def match_naively(prediction, ground_truth):
    prediction = tuple(jp.asarray(array) for array in prediction)
    true_boxes = jp.asarray(ground_truth[:, :4])
    true_class_args = jp.asarray(ground_truth[:, 4].astype("int32"))
    difficult = jp.zeros(len(ground_truth), "bool")
    args = (*prediction, true_boxes, true_class_args, difficult, 0.5)
    is_true, _ = paz.evaluation.match_predictions(*args)
    return np.asarray(is_true).tolist()


def compute_class(scores, is_true, num_true):
    scores = np.array(scores, "float32")
    is_true = np.array(is_true, "bool")
    return load_evaluate().compute_class_metrics(scores, is_true, num_true)


def assert_class(metrics, counts, rates):
    assert isinstance(metrics, load_evaluate().ClassMetrics)
    assert tuple(metrics[:3]) == counts
    assert np.allclose(metrics[3:], rates, atol=1e-12)


def build_three_class_case():
    truth_0 = build_truth([[0, 0, 10, 10, 0], [20, 20, 30, 30, 1]])
    truth_1 = build_truth([[0, 0, 10, 10, 2], [20, 0, 30, 10, 2]])
    prediction_0 = build_prediction([[20, 20, 30, 30, 1, 0.9]])
    prediction_1 = build_prediction([[0, 0, 10, 10, 2, 0.8]])
    return [prediction_0, prediction_1], [truth_0, truth_1]


def compute_case(predictions, ground_truths, class_names=CLASS_NAMES):
    args = (predictions, ground_truths, class_names)
    return load_evaluate().compute_metrics(*args)


def fake_COCO(image_paths, ground_truths):
    ap = np.array([0.1, 0.2, 0.3])
    return dict(mAP=0.25, mAP_50=0.5, mAP_75=0.125, ap=ap)


def evaluate_with_fakes():
    predictions, ground_truths = build_three_class_case()
    paths = ["image_0.jpg", "image_1.jpg"]
    predict = dict(zip(paths, predictions)).get
    args = (predict, fake_COCO, paths, ground_truths, CLASS_NAMES)
    return load_evaluate().evaluate(*args)


def select_scalars(results):
    scalars = {}
    for key, value in results.items():
        if not isinstance(value, list):
            scalars[key] = value
    return scalars


def read_rows(path):
    with open(path, newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_select_confident_keeps_scores_strictly_above(dtype):
    boxes = np.arange(16, dtype="float32").reshape(4, 4)
    class_args = np.array([0, 1, 2, 1], "int32")
    scores = np.array([0.9, 0.3, 0.30001, 0.2], dtype)
    select = load_evaluate().select_confident
    kept = select(boxes, class_args, scores, 0.3)
    assert np.array_equal(np.asarray(kept[0]), boxes[[0, 2]])
    assert np.asarray(kept[1]).tolist() == [0, 2]
    assert np.allclose(np.asarray(kept[2]), scores[[0, 2]])


def test_select_confident_compares_float32_scores_in_float32():
    above = np.nextafter(np.float32(0.3), np.float32(1.0))
    scores = np.array([0.3, above], "float32")
    boxes = np.zeros((2, 4), "float32")
    class_args = np.array([1, 2], "int32")
    kept = load_evaluate().select_confident(boxes, class_args, scores, 0.3)
    assert np.asarray(kept[1]).tolist() == [2]


def test_decode_queries_keeps_the_best_class_of_each_query():
    logits = [[4, -2, 0], [-3, -1, -5], [-4, 0.5, 2], [3, -1, -1]]
    logits = np.array(logits, "float32")
    boxes = [[.5, .5, .2, .4], [.5, .5, .1, .1], [.25, .75, .5, .5]]
    boxes = np.array(boxes + [[.95, .5, .2, .2]], "float32")
    decoded = load_evaluate().decode_queries(logits, boxes, 100, 200, 0.3)
    corners = [[80, 30, 120, 70], [0, 50, 100, 100], [170, 40, 210, 60]]
    assert np.allclose(np.asarray(decoded[0]), corners, atol=1e-3)
    assert np.asarray(decoded[1]).tolist() == [0, 2, 0]
    expected_scores = 1.0 / (1.0 + np.exp(-np.array([4.0, 2.0, 3.0])))
    assert np.allclose(np.asarray(decoded[2]), expected_scores, atol=1e-6)


def test_match_takes_the_best_box_of_the_same_class_only():
    truth = build_truth([[0, 0, 10, 10, 0], [0, 0, 10, 30, 1]])
    prediction = build_prediction([[0, 0, 10, 10, 1, 0.9]])
    assert match(prediction, truth) == [False]
    truth = build_truth([[0, 0, 10, 10, 0], [0, 0, 10, 12, 1]])
    assert match(prediction, truth) == [True]


def test_match_takes_the_highest_IOU_box_among_free_boxes():
    truth = build_truth([[0, 0, 10, 16, 1], [0, 0, 10, 11, 1]])
    rows = [[0, 0, 10, 10, 1, 0.9], [0, 0, 10, 17, 1, 0.8]]
    assert match(build_prediction(rows), truth) == [True, True]
    rows = [[0, 0, 10, 10, 1, 0.9], [0, 0, 10, 10, 1, 0.8]]
    assert match(build_prediction(rows), truth) == [True, True]


def test_match_falls_back_to_the_next_free_box():
    truth = build_truth([[0, 0, 10, 10, 0], [2, 0, 12, 10, 0]])
    rows = [[0, 0, 10, 10, 0, 0.9], [0, 0, 11, 10, 0, 0.8]]
    prediction = build_prediction(rows)
    assert match(prediction, truth) == [True, True]
    assert match_naively(prediction, truth) == [True, False]


def test_match_serves_detections_by_descending_score():
    truth = build_truth([[0, 0, 10, 10, 1]])
    rows = [[0, 0, 10, 10, 1, 0.5], [0, 0, 10, 15, 1, 0.9]]
    assert match(build_prediction(rows), truth) == [False, True]


def test_match_does_not_take_a_box_below_the_threshold():
    truth = build_truth([[0, 0, 10, 10, 1]])
    rows = [[0, 0, 10, 25, 1, 0.9], [0, 0, 10, 12, 1, 0.5]]
    assert match(build_prediction(rows), truth) == [False, True]


def test_match_accepts_an_IOU_of_exactly_one_half():
    truth = build_truth([[0, 0, 4, 4, 2]])
    exact = build_prediction([[0, 0, 8, 4, 2, 0.9]])
    below = build_prediction([[0, 0, 9, 4, 2, 0.9]])
    assert match(exact, truth) == [True]
    assert match(below, truth) == [False]


def test_match_without_ground_truth_or_detections():
    prediction = build_prediction([[0, 0, 4, 4, 0, 0.9], [1, 1, 5, 5, 1, .8]])
    assert match(prediction, build_truth([])) == [False, False]
    truth = build_truth([[0, 0, 4, 4, 0]])
    assert match(build_prediction([]), truth) == []


LEVEL_CASES = [(3, 3), (5, 6), (6, 6), (7, 7), (8, 9), (10, 11)]


@pytest.mark.parametrize("num_hits, num_levels", LEVEL_CASES)
def test_11_point_AP_reads_levels_from_numpy_arange(num_hits, num_levels):
    recall = np.arange(1, num_hits + 1) / 10
    precision = np.ones(num_hits)
    AP = load_evaluate().compute_11_point_AP(recall, precision)
    assert np.isclose(AP, num_levels / 11, atol=1e-12)


def test_11_point_AP_takes_the_best_precision_at_or_above_a_level():
    recall = np.array([0.5, 0.5, 1.0])
    precision = np.array([1.0, 0.5, 2.0 / 3.0])
    AP = load_evaluate().compute_11_point_AP(recall, precision)
    assert np.isclose(AP, (6 + 5 * 2.0 / 3.0) / 11, atol=1e-12)


def test_11_point_AP_of_an_empty_curve_is_zero():
    empty = np.zeros(0)
    assert load_evaluate().compute_11_point_AP(empty, empty) == 0.0


def test_class_metrics_count_and_rate_at_the_threshold():
    metrics = compute_class([0.9, 0.8, 0.7], [True, False, True], 4)
    rates = (2 / 3, 0.5, 4 / 7, 5 / 11)
    assert_class(metrics, (2, 1, 2), rates)


def test_class_metrics_rank_detections_by_score():
    metrics = compute_class([0.7, 0.9, 0.8], [True, True, False], 4)
    assert_class(metrics, (2, 1, 2), (2 / 3, 0.5, 4 / 7, 5 / 11))


def test_class_metrics_with_recall_of_exactly_three_tenths():
    metrics = compute_class([0.9, 0.8, 0.7], [True, True, True], 10)
    assert_class(metrics, (3, 0, 7), (1.0, 0.3, 0.6 / 1.3, 3 / 11))


def test_a_class_without_detections_scores_zero():
    metrics = compute_class([], [], 5)
    assert_class(metrics, (0, 0, 5), (0.0, 0.0, 0.0, 0.0))


def test_a_class_without_ground_truth_scores_zero():
    metrics = compute_class([0.9, 0.4], [False, False], 0)
    assert_class(metrics, (0, 2, 0), (0.0, 0.0, 0.0, 0.0))


def test_weighted_F1_weights_each_class_by_its_support():
    F1 = np.array([0.5, 0.8, 0.2])
    weighted_F1 = load_evaluate().compute_weighted_F1(F1, np.array([2, 6, 2]))
    assert np.isclose(weighted_F1, 0.62, atol=1e-12)
    zero = load_evaluate().compute_weighted_F1(F1, np.zeros(3, "int64"))
    assert zero == 0.0


def test_count_support_counts_boxes_per_class():
    truths = [build_truth([[0, 0, 1, 1, 0], [0, 0, 1, 1, 2]]), build_truth([])]
    truths.append(build_truth([[0, 0, 1, 1, 2], [0, 0, 1, 1, 1]]))
    support = load_evaluate().count_support(truths, NUM_CLASSES)
    assert np.asarray(support).tolist() == [1, 1, 2]


def test_compute_metrics_scores_every_class_with_ground_truth():
    results = compute_case(*build_three_class_case())
    assert results["class_names"] == CLASS_NAMES
    assert results["support"] == [1, 1, 2]
    assert results["true_positives"] == [0, 1, 1]
    assert results["false_positives"] == [0, 0, 0]
    assert results["false_negatives"] == [1, 0, 1]
    assert np.allclose(results["AP_50"], [0.0, 1.0, 6 / 11], atol=1e-12)
    assert np.allclose(results["F1"], [0.0, 1.0, 2 / 3], atol=1e-12)
    assert np.isclose(results["mAP_50"], (1 + 6 / 11) / 3, atol=1e-12)
    assert np.isclose(results["macro_precision"], 2 / 3, atol=1e-12)
    assert np.isclose(results["macro_recall"], 0.5, atol=1e-12)
    assert np.isclose(results["macro_F1"], 5 / 9, atol=1e-12)
    assert np.isclose(results["weighted_F1"], 7 / 12, atol=1e-12)
    assert results["num_true_boxes"] == 4
    assert results["num_detections"] == 2


def test_compute_metrics_leaves_out_a_class_never_seen():
    truths = [build_truth([[20, 20, 30, 30, 1]])]
    predictions = [build_prediction([[20, 20, 30, 30, 1, 0.9]])]
    results = compute_case(predictions, truths)
    assert np.allclose(results["AP_50"], [0.0, 1.0, 0.0], atol=1e-12)
    for key in MEAN_KEYS + ("weighted_F1",):
        assert np.isclose(results[key], 1.0, atol=1e-12)


def test_compute_metrics_counts_a_class_only_detected():
    truths = [build_truth([[20, 20, 30, 30, 1]])]
    rows = [[20, 20, 30, 30, 1, 0.9], [0, 0, 5, 5, 0, 0.6]]
    results = compute_case([build_prediction(rows)], truths)
    assert results["false_positives"] == [1, 0, 0]
    assert np.isclose(results["mAP_50"], 0.5, atol=1e-12)
    assert np.isclose(results["macro_F1"], 0.5, atol=1e-12)
    assert np.isclose(results["weighted_F1"], 1.0, atol=1e-12)


def test_compute_metrics_ranks_detections_across_images():
    truths = [build_truth([]), build_truth([[0, 0, 10, 10, 0]])]
    prediction_0 = build_prediction([[0, 0, 10, 10, 0, 0.5]])
    prediction_1 = build_prediction([[0, 0, 10, 10, 0, 0.8]])
    results = compute_case([prediction_0, prediction_1], truths, ["fish"])
    assert np.isclose(results["AP_50"][0], 1.0, atol=1e-12)
    assert np.isclose(results["precision"][0], 0.5, atol=1e-12)


def test_compute_metrics_without_any_class_is_zero():
    results = compute_case([build_prediction([])], [build_truth([])])
    for key in MEAN_KEYS + ("weighted_F1",):
        assert results[key] == 0.0


def test_evaluate_predicts_each_image_and_adds_the_COCO_numbers():
    calls = []
    predictions, ground_truths = build_three_class_case()
    paths = ["image_0.jpg", "image_1.jpg"]
    predicted = dict(zip(paths, predictions))

    def predict(path):
        calls.append(path)
        return predicted[path]

    def compute_COCO(image_paths, truths):
        calls.append(("COCO", tuple(image_paths), len(truths)))
        return fake_COCO(image_paths, truths)

    args = (predict, compute_COCO, paths, ground_truths, CLASS_NAMES)
    results = load_evaluate().evaluate(*args)
    assert [call for call in calls if isinstance(call, str)] == paths
    assert ("COCO", tuple(paths), 2) in calls and len(calls) == 3
    assert results["COCO_mAP"] == 0.25
    assert results["COCO_mAP_50"] == 0.5
    assert results["COCO_mAP_75"] == 0.125
    expected = compute_case(predictions, ground_truths)
    assert {key: results[key] for key in expected} == expected


def test_results_round_trip_through_JSON(tmp_path):
    results = evaluate_with_fakes()
    path = str(tmp_path / "results.json")
    paz.file.write_json(results, path)
    assert read_json(path) == results


def test_summary_CSV_holds_one_row_of_the_scalar_results(tmp_path):
    results = dict(evaluate_with_fakes(), weights="best_total.weights.h5")
    path = str(tmp_path / "summary.csv")
    load_evaluate().write_summary(results, path)
    rows = read_rows(path)
    scalars = select_scalars(results)
    assert len(rows) == 1 and list(rows[0]) == list(scalars)
    assert rows[0] == {key: str(value) for key, value in scalars.items()}
    assert "AP_50" not in rows[0] and "class_names" not in rows[0]


def compute_reference_IOU(box_A, box_B):
    width = min(box_A[2], box_B[2]) - max(box_A[0], box_B[0])
    height = min(box_A[3], box_B[3]) - max(box_A[1], box_B[1])
    intersection = max(width, 0.0) * max(height, 0.0)
    area_A = (box_A[2] - box_A[0]) * (box_A[3] - box_A[1])
    area_B = (box_B[2] - box_B[0]) * (box_B[3] - box_B[1])
    return intersection / (area_A + area_B - intersection)


def match_reference(boxes, class_args, scores, ground_truth):
    is_taken = [False] * len(ground_truth)
    is_true = [False] * len(scores)
    for arg in sorted(range(len(scores)), key=lambda arg: -scores[arg]):
        args = (boxes[arg], class_args[arg], ground_truth, is_taken)
        true_arg = find_reference_box(*args)
        if true_arg is not None:
            is_true[arg] = is_taken[true_arg] = True
    return is_true


def find_reference_box(box, class_arg, ground_truth, is_taken):
    best_IOU, best_arg = 0.0, None
    for true_arg, row in enumerate(ground_truth):
        if is_taken[true_arg] or int(row[4]) != int(class_arg):
            continue
        IOU = compute_reference_IOU(box, row[:4])
        if IOU > best_IOU:
            best_IOU, best_arg = IOU, true_arg
    return best_arg if best_IOU >= 0.5 else None


def compute_reference_AP(recall, precision):
    total = 0.0
    for level in np.arange(0.0, 1.1, 0.1):
        reached = [p for r, p in zip(recall, precision) if r >= level]
        total += max(reached) if reached else 0.0
    return total / 11.0


def compute_reference_class(scores, hits, num_true):
    pairs = sorted(zip(scores, hits), key=lambda pair: -pair[0])
    num_hits, num_misses, recall, precision = 0, 0, [], []
    for _, hit in pairs:
        num_hits, num_misses = num_hits + hit, num_misses + (not hit)
        recall.append(num_hits / num_true if num_true else 0.0)
        precision.append(num_hits / (num_hits + num_misses))
    if num_true == 0:
        return (0, len(hits), 0, 0.0, 0.0, 0.0, 0.0)
    rate_P = num_hits / max(num_hits + num_misses, 1)
    rate_R = num_hits / num_true
    F1 = 2 * rate_P * rate_R / max(rate_P + rate_R, 1e-8)
    AP = compute_reference_AP(recall, precision)
    return (num_hits, num_misses, num_true - num_hits, rate_P, rate_R, F1, AP)


def compute_reference(predictions, ground_truths):
    pooled = [([], []) for _ in range(NUM_CLASSES)]
    support = [0] * NUM_CLASSES
    for prediction, ground_truth in zip(predictions, ground_truths):
        for class_arg in ground_truth[:, 4].astype(int):
            support[class_arg] += 1
        hits = match_reference(*prediction, ground_truth)
        for class_arg, score, hit in zip(*prediction[1:], hits):
            pooled[class_arg][0].append(float(score))
            pooled[class_arg][1].append(hit)
    rows = []
    for class_arg in range(NUM_CLASSES):
        args = (*pooled[class_arg], support[class_arg])
        rows.append(compute_reference_class(*args))
    active = []
    for arg in range(NUM_CLASSES):
        if support[arg] or rows[arg][1]:
            active.append(arg)
    return summarize_reference(rows, support, active)


def summarize_reference(rows, support, active):
    keys = COUNT_KEYS + RATE_KEYS
    summary = dict(zip(keys, [list(column) for column in zip(*rows)]))
    names = ("macro_precision", "macro_recall", "macro_F1", "mAP_50")
    for name, key in zip(names, RATE_KEYS):
        values = [summary[key][arg] for arg in active]
        summary[name] = sum(values) / len(values) if values else 0.0
    weights = sum(F1 * size for F1, size in zip(summary["F1"], support))
    summary["weighted_F1"] = weights / sum(support) if sum(support) else 0.0
    return dict(summary, support=support)


def sample_boxes(random, num_boxes):
    corners = random.randint(0, 12, (num_boxes, 2))
    sizes = random.randint(2, 9, (num_boxes, 2))
    return np.concatenate([corners, corners + sizes], axis=1)


def jitter_boxes(random, boxes):
    offsets = np.tile(random.randint(-2, 3, (len(boxes), 2)), 2)
    growth = random.randint(0, 3, (len(boxes), 2))
    padding = np.concatenate([np.zeros_like(growth), growth], axis=1)
    return boxes + offsets + padding


def sample_truth(random):
    num_boxes = random.randint(0, 4)
    class_args = random.randint(0, NUM_CLASSES, (num_boxes, 1))
    boxes = sample_boxes(random, num_boxes)
    rows = np.concatenate([boxes, class_args], axis=1)
    # crowded fish: near duplicates of the same class make the fallback bite
    crowded = rows[random.rand(num_boxes) < 0.5]
    neighbours = jitter_boxes(random, crowded[:, :4])
    neighbours = np.concatenate([neighbours, crowded[:, 4:]], axis=1)
    return np.concatenate([rows, neighbours]).astype("float32")


def sample_prediction(random, ground_truth):
    repeats = random.randint(0, 3, len(ground_truth))
    copies = np.repeat(ground_truth, repeats, axis=0)
    num_extra = random.randint(0, 3)
    jittered = jitter_boxes(random, copies[:, :4])
    boxes = [jittered, sample_boxes(random, num_extra)]
    class_args = [copies[:, 4], random.randint(0, NUM_CLASSES, num_extra)]
    class_args = np.concatenate(class_args).astype("int32")
    swapped = random.rand(len(class_args)) < 0.2
    others = random.randint(0, NUM_CLASSES, len(class_args))
    class_args = np.where(swapped, others, class_args).astype("int32")
    scores = random.uniform(0.31, 1.0, len(class_args)).astype("float32")
    return np.concatenate(boxes).astype("float32"), class_args, scores


def sample_case(random):
    predictions, ground_truths = [], []
    for _ in range(random.randint(1, 5)):
        ground_truth = sample_truth(random)
        predictions.append(sample_prediction(random, ground_truth))
        ground_truths.append(ground_truth)
    return predictions, ground_truths


def assert_same_metrics(actual, expected):
    for key in COUNT_KEYS + ("support",):
        assert actual[key] == expected[key], key
    for key in RATE_KEYS + MEAN_KEYS + ("weighted_F1",):
        assert np.allclose(actual[key], expected[key], atol=1e-9), key


@pytest.mark.parametrize("seed", range(10))
def test_compute_metrics_agrees_with_a_plain_reimplementation(seed):
    random = np.random.RandomState(seed)
    for _ in range(20):
        predictions, ground_truths = sample_case(random)
        actual = compute_case(predictions, ground_truths)
        expected = compute_reference(predictions, ground_truths)
        assert_same_metrics(actual, expected)


def test_random_cases_exercise_the_fallback_rule():
    random, num_changed = np.random.RandomState(0), 0
    for _ in range(50):
        for prediction, truth in zip(*sample_case(random)):
            if len(truth) and len(prediction[2]):
                greedy = match_reference(*prediction, truth)
                num_changed += greedy != match_naively(prediction, truth)
    assert num_changed > 0
