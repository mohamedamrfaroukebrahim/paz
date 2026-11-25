"""Scores a fine-tuned RF-DETR with the metric of the reference paper.

Every query keeps its best class when that sigmoid score is above
``--score_thresh``. Detections are matched greedily per class at IOU 0.5,
AP50 is the 11-point interpolation over those detections, and precision,
recall and F1 are read at the threshold. The standard
``paz.evaluation.compute_COCO_mAP`` numbers are reported beside them.
"""
import argparse
import csv
import os
from collections import namedtuple

os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import jax
import jax.numpy as jp

import paz
from paz.datasets import coco
from paz.models import TrainableRFDETRNano, TrainableRFDETRLarge

VARIANTS = dict(nano=TrainableRFDETRNano, large=TrainableRFDETRLarge)
FIELDS = "true_positives false_positives false_negatives precision recall F1"
ClassMetrics = namedtuple("ClassMetrics", f"{FIELDS} AP_50")


def evaluate(predict, compute_COCO, image_paths, ground_truths, class_names):
    predictions = [predict(image_path) for image_path in image_paths]
    results = compute_metrics(predictions, ground_truths, class_names)
    COCO = compute_COCO(image_paths, ground_truths)
    for key in ("mAP", "mAP_50", "mAP_75"):
        results[f"COCO_{key}"] = float(COCO[key])
    return results


def compute_metrics(predictions, ground_truths, class_names):
    support = count_support(ground_truths, len(class_names)).tolist()
    class_args, scores, is_true = pool_detections(predictions, ground_truths)
    rows = compute_class_rows(class_args, scores, is_true, support)
    columns = dict(zip(ClassMetrics._fields, map(list, zip(*rows))))
    weighted_F1 = compute_weighted_F1(np.array(columns["F1"]), support)
    totals = dict(num_true_boxes=sum(support), num_detections=len(scores))
    results = dict(class_names=list(class_names), support=support, **columns)
    results = dict(results, **compute_means(rows), weighted_F1=weighted_F1)
    return dict(results, **totals)


def pool_detections(predictions, ground_truths):
    pooled = []
    for prediction, ground_truth in zip(predictions, ground_truths):
        is_true = match_detections(*prediction, ground_truth, 0.5)
        pooled.append((np.asarray(prediction[1]), prediction[2], is_true))
    return [np.concatenate(column) for column in zip(*pooled)]


def compute_class_rows(class_args, scores, is_true, support):
    rows = []
    for class_arg, num_true in enumerate(support):
        is_class = class_args == class_arg
        args = (scores[is_class], is_true[is_class], num_true)
        rows.append(compute_class_metrics(*args))
    return rows


def compute_means(rows):
    # active: the class has ground truth (TP + FN) or detections (TP + FP)
    active = [row for row in rows if sum(row[:3]) > 0]
    names = ("mAP_50", "macro_precision", "macro_recall", "macro_F1")
    fields = ("AP_50", "precision", "recall", "F1")
    means = {}
    for name, field in zip(names, fields):
        values = [getattr(row, field) for row in active]
        means[name] = float(np.mean(values)) if values else 0.0
    return means


def match_detections(boxes, class_args, scores, ground_truth, IOU_thresh):
    IOUs = compute_class_IOUs(boxes, class_args, ground_truth)
    is_free = np.ones(len(ground_truth), "bool")
    is_true = np.zeros(len(scores), "bool")
    for arg in np.argsort(-np.asarray(scores), kind="stable"):
        free_IOUs = np.where(is_free, IOUs[arg], 0.0)
        is_true[arg] = free_IOUs.max(initial=0.0) >= IOU_thresh
        if is_true[arg]:
            is_free[np.argmax(free_IOUs)] = False
    return is_true


def compute_class_IOUs(boxes, class_args, ground_truth):
    IOUs = np.asarray(paz.boxes.compute_IOUs(boxes, ground_truth[:, :4]))
    is_same_class = np.asarray(class_args)[:, None] == ground_truth[:, 4]
    return np.where(is_same_class, IOUs, 0.0)


def compute_class_metrics(scores, is_true, num_true):
    order = np.argsort(-np.asarray(scores), kind="stable")
    num_hits = np.cumsum(is_true[order], dtype="float64")
    recall = num_hits / max(num_true, 1)
    precision = num_hits / np.arange(1, len(order) + 1)
    TP, FP = int(np.sum(is_true)), int(np.sum(~is_true))
    rates = compute_rates(TP, FP, num_true)
    AP_50 = compute_11_point_AP(recall, precision)
    return ClassMetrics(TP, FP, num_true - TP, *rates, AP_50)


def compute_rates(TP, FP, num_true):
    precision = TP / max(TP + FP, 1)
    recall = TP / max(num_true, 1)
    F1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return precision, recall, F1


def compute_11_point_AP(recall, precision):
    levels = np.arange(0.0, 1.1, 0.1)
    is_reached = recall[None, :] >= levels[:, None]
    best = np.where(is_reached, precision, 0.0).max(axis=1, initial=0.0)
    return float(np.mean(best))


def compute_weighted_F1(F1, support):
    num_true = np.sum(support)
    return float(np.sum(F1 * support) / num_true) if num_true else 0.0


def count_support(ground_truths, num_classes):
    class_args = [truth[:, 4] for truth in ground_truths]
    class_args = np.concatenate(class_args).astype("int64")
    return np.bincount(class_args, minlength=num_classes)


def build_predict(detector, score_thresh):
    size = paz.image.get_input_size(detector)

    def predict(image_path):
        image = paz.image.load(image_path)
        logits, boxes = detector.predict_on_batch(preprocess(image, size))
        H, W = paz.image.get_size(image)
        return decode_queries(logits[0], boxes[0], H, W, score_thresh)
    return predict


def preprocess(image, size):
    # the input RFDETR builds, so both metrics score the same forward pass
    image = paz.image.resize_opencv(paz.cast(image, "float32") / 255.0, size)
    mean = jp.array([0.485, 0.456, 0.406])
    stdv = jp.array([0.229, 0.224, 0.225])
    return jp.expand_dims(paz.image.standardize(image, mean, stdv), axis=0)


def decode_queries(logits, boxes, H, W, score_thresh):
    scores = jax.nn.sigmoid(logits)
    class_args = jp.argmax(scores, axis=1)
    boxes = paz.boxes.to_corner_form(boxes) * jp.array([W, H, W, H])
    args = (boxes, class_args, jp.max(scores, axis=1), score_thresh)
    return select_confident(*args)


def select_confident(boxes, class_args, scores, score_thresh):
    # compared in the scores' own dtype, as the reference does
    is_kept = np.asarray(scores) > score_thresh
    boxes, class_args = np.asarray(boxes), np.asarray(class_args)
    return boxes[is_kept], class_args[is_kept], np.asarray(scores)[is_kept]


def write_summary(results, path):
    scalars = {}
    for key, value in results.items():
        if not isinstance(value, list):
            scalars[key] = str(value)
    with open(path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerows([list(scalars), list(scalars.values())])


if __name__ == "__main__":
    # imported here so pytest never resolves another example's generator.py
    from generator import compute_max_boxes

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="nano", choices=list(VARIANTS))
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--score_thresh", default=0.3, type=float)
    parser.add_argument("--num_groups", default=13, type=int)
    args = parser.parse_args()

    class_names = coco.load_class_names(args.root)
    data = coco.load(args.root, args.split, class_names)
    # the weights file is keyed by position: rebuild the graph that trained
    model = VARIANTS[args.variant](len(class_names), args.num_groups)
    model.load_weights(args.weights)
    detector = paz.models.detection.rf_detr.build_detector(model)
    predict = build_predict(detector, args.score_thresh)
    detect = paz.applications.detectors.RFDETR(detector, 0.0, None)
    kwargs = dict(num_classes=len(class_names))
    kwargs = dict(kwargs, max_objects=compute_max_boxes(data[1]))
    compute_COCO_mAP = paz.evaluation.compute_COCO_mAP
    compute_COCO = paz.partial(compute_COCO_mAP, detect, **kwargs)
    results = evaluate(predict, compute_COCO, *data, class_names)
    weights = os.path.abspath(args.weights)
    results = dict(results, split=args.split, weights=weights)

    paz.directory.make(args.output_dir)
    results_path = os.path.join(args.output_dir, "results.json")
    paz.file.write_json(results, results_path)
    write_summary(results, os.path.join(args.output_dir, "summary.csv"))
    for class_name, AP_50 in zip(class_names, results["AP_50"]):
        print(f"{class_name:>10} AP50 {AP_50:.4f}")
    print(f"{'mAP50':>10} {results['mAP_50']:.4f}")
    print(f"{'COCO mAP':>10} {results['COCO_mAP']:.4f}")
    print("wrote", results_path)
