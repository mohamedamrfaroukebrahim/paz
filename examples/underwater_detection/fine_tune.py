"""Stage-two RF-DETR fine-tuning on crab, fish and lobster.

Starts from a stage-one checkpoint (``--source_weights``), reads the class
names and the train and validation splits from a COCO root, and copies the
training images that hold a rare class ``--num_copies`` times. The recipe
is the stage-one recipe of ``train.py`` with 100 epochs, no early stopping
and ``best_total.weights.h5``.

A run lives in one fixed ``--run_dir``. Resubmitting the same command
resumes it from the last finished epoch.
"""
import argparse
import json
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import jax
import keras

import paz
from paz.datasets import coco, oversampling
from paz.models import TrainableRFDETRNano, TrainableRFDETRLarge

VARIANTS = dict(nano=TrainableRFDETRNano, large=TrainableRFDETRLarge)


def load_splits(root, rare_class_names, num_copies):
    class_names = coco.load_class_names(root)
    rare_class_args = to_class_args(class_names, rare_class_names)
    train_data = coco.load(root, "train", class_names)
    train_data = oversample(*train_data, rare_class_args, num_copies)
    validation_data = coco.load(root, "val", class_names)
    return class_names, train_data, validation_data


def parse_class_names(text):
    names = [name.strip() for name in text.split(",")]
    return [name for name in names if name]


def to_class_args(class_names, rare_class_names):
    name_to_arg = paz.datasets.build_name_to_arg(class_names)
    unknown = [name for name in rare_class_names if name not in name_to_arg]
    if unknown:
        raise ValueError(f"Unknown rare classes {unknown} in {class_names}")
    return [name_to_arg[name] for name in rare_class_names]


def oversample(image_paths, detections, rare_class_args, num_copies):
    if num_copies > 0:
        args = (image_paths, detections, rare_class_args, num_copies)
        data = oversampling.repeat_rare_images(*args)
    else:
        copy_indices = [0] * len(image_paths)
        data = (list(image_paths), list(detections), copy_indices)
    return data


def build_model(variant, num_classes, num_groups, source_weights):
    validate_source_weights(source_weights)
    validate_source_parameters(source_weights, variant, num_groups)
    model = VARIANTS[variant](num_classes, num_groups)
    # the class heads change size, so they keep their fresh values
    model.load_weights(source_weights, skip_mismatch=True)
    paz.models.detection.rf_detr.reset_class_heads(model)
    return model


def validate_source_weights(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No --source_weights file at {path}")


def validate_source_parameters(source_weights, variant, num_groups):
    # a run's parameters.json sits beside its weights; COCO weights have none
    path = os.path.join(os.path.dirname(source_weights), "parameters.json")
    if os.path.isfile(path):
        validate_same_model(read_json(path), variant, num_groups)


def validate_same_model(source, variant, num_groups):
    # keyed by position, other weights would half-load with only warnings
    source = describe_model(source["variant"], source["num_groups"])
    target = describe_model(variant, num_groups)
    if source != target:
        raise ValueError(f"Source weights are {source}; this run is {target}")


def describe_model(variant, num_groups):
    return f"variant {variant}, num_groups {num_groups}"


def read_json(path):
    with open(path) as json_file:
        data = json.load(json_file)
    return data


def build_parameters(args, steps_per_epoch, max_boxes):
    parameters = dict(vars(args), steps_per_epoch=steps_per_epoch)
    # the file lives in the run directory, so its spelling is not pinned
    del parameters["run_dir"]
    root = os.path.abspath(args.root)
    source_weights = os.path.abspath(args.source_weights)
    paths = dict(root=root, source_weights=source_weights)
    return dict(parameters, max_boxes=max_boxes, **paths)


def compute_mAP(detect, num_classes, max_boxes, image_paths, detections):
    args = (detect, image_paths, detections, num_classes)
    return paz.evaluation.compute_COCO_mAP(*args, max_objects=max_boxes)["mAP"]


if __name__ == "__main__":
    # imported here so pytest never resolves another example's modules
    from generator import TrainGenerator, ValidationGenerator
    from generator import validate_labels
    import train

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="nano", choices=list(VARIANTS))
    parser.add_argument("--root", required=True)
    parser.add_argument("--source_weights", required=True)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--rare_classes", default="crab,lobster")
    parser.add_argument("--num_copies", default=30, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--accumulation_steps", default=1, type=int)
    parser.add_argument("--learning_rate", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--clipnorm", default=0.1, type=float)
    parser.add_argument("--ema_momentum", default=0.993, type=float)
    parser.add_argument("--num_groups", default=13, type=int)
    parser.add_argument("--steps_per_epoch", default=None, type=int)
    parser.add_argument("--validation_steps", default=None, type=int)
    args = parser.parse_args()

    paz.directory.make(args.run_dir)
    train.validate_unfinished(args.run_dir)
    rare_class_names = parse_class_names(args.rare_classes)
    split_args = (args.root, rare_class_names, args.num_copies)
    class_names, train_data, validation_data = load_splits(*split_args)
    num_classes = len(class_names)
    validate_labels(train_data[1], num_classes)
    validate_labels(validation_data[1], num_classes)

    keras.utils.set_random_seed(args.seed)
    model_args = (args.variant, num_classes, args.num_groups)
    model = build_model(*model_args, args.source_weights)
    size = model.input_shape[1]
    key = jax.random.PRNGKey(args.seed)
    # one worker: prefetching would serve the previous epoch's batches
    train_args = (key, *train_data, args.batch_size, size, 1)
    train_generator = TrainGenerator(*train_args)
    validation_args = (*validation_data, args.batch_size, size, 1)
    validation_generator = ValidationGenerator(*validation_args)

    steps_per_epoch = args.steps_per_epoch or len(train_generator)
    train.validate_steps(steps_per_epoch, len(train_generator))
    max_boxes = train_generator.max_boxes
    parameters = build_parameters(args, steps_per_epoch, max_boxes)
    train.pin_parameters(args.run_dir, parameters)
    train.log_start(args.run_dir, train.read_code_sha())

    decay_steps = max(steps_per_epoch * args.epochs, 1)
    schedule_args = (args.learning_rate, decay_steps)
    schedule = keras.optimizers.schedules.CosineDecay(*schedule_args)
    decay_args = (schedule, args.weight_decay, args.clipnorm)
    step_args = (args.accumulation_steps, args.ema_momentum)
    optimizer = train.build_optimizer(*decay_args, *step_args)
    # the Hungarian matching is a pure_callback, traced into the jitted step
    losses, metrics = paz.losses.detr.call, [train.first_group_loss]
    model.compile(optimizer, losses, metrics=metrics, jit_compile=True)

    csv_path = os.path.join(args.run_dir, "log.csv")
    backup_path = os.path.join(args.run_dir, "backup")
    plot_path = os.path.join(args.run_dir, "metrics.png")
    log = keras.callbacks.CSVLogger(csv_path, append=True)
    # train.build_best_total scores one class; this run scores every class
    detector = paz.models.detection.rf_detr.build_detector(model)
    detect = paz.applications.detectors.RFDETR(detector, 0.0, None)
    max_objects = validation_generator.max_boxes
    mAP_args = (detect, num_classes, max_objects, *validation_data)
    evaluate = paz.partial(compute_mAP, *mAP_args)
    best_regular = train.read_best(csv_path, "val_regular_mAP", max) or 0.0
    best_ema = train.read_best(csv_path, "val_ema_mAP", max) or 0.0
    best_args = (evaluate, args.run_dir, best_regular, best_ema)
    best_callbacks = [train.BestTotal(*best_args), log]
    callbacks = [train.build_epoch_callback(train_generator)] + best_callbacks
    callbacks.append(paz.callbacks.PlotMetrics(plot_path))
    # last: an epoch is backed up only once its log row and best are saved;
    # kept until final_ema is written, so a late kill never restarts the run,
    # and doubled, so a kill while writing it falls back to the previous one
    kwargs = dict(delete_checkpoint=False, double_checkpoint=True)
    callbacks.append(keras.callbacks.BackupAndRestore(backup_path, **kwargs))

    # the generator shuffles by seed and epoch; Keras would reshuffle it
    kwargs = dict(epochs=args.epochs, callbacks=callbacks, shuffle=False)
    kwargs = dict(kwargs, steps_per_epoch=args.steps_per_epoch)
    kwargs = dict(kwargs, validation_data=validation_generator)
    kwargs = dict(kwargs, validation_steps=args.validation_steps)
    model.fit(train_generator, **kwargs)
    # fit has already finalized the EMA into the weights; never do it twice
    train.save_final_ema(model, args.run_dir, backup_path)
