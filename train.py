"""Train ResNet / PlainNet on CIFAR with Keras callbacks.

Example:
    python train.py --model resnet56 --epochs 180 --mixed-precision
    python train.py --model plain56  --epochs 180   # degradation experiment
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from resnet.data import load_cifar
from resnet.models import MODEL_BUILDERS, build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet20", choices=sorted(MODEL_BUILDERS))
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adam", "adamw"])
    p.add_argument("--mixed-precision", action="store_true")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs")
    return p.parse_args()


def make_optimizer(name: str, lr: float) -> keras.optimizers.Optimizer:
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    if name == "adamw":
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=5e-4)
    return keras.optimizers.Adam(learning_rate=lr)


def main() -> None:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)
    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")

    out = Path(args.out) / f"{args.model}_{args.dataset}"
    out.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, test_ds, num_classes = load_cifar(args.dataset, args.batch_size)

    model = build_model(args.model, (32, 32, 3), num_classes)
    model.compile(
        optimizer=make_optimizer(args.optimizer, args.lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")],
    )
    lines: list[str] = []
    model.summary(print_fn=lambda s, **_: lines.append(s))
    (out / "summary.txt").write_text("\n".join(lines))

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=10, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(out / "best.keras"), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.TensorBoard(log_dir=str(out / "tb"), histogram_freq=1),
        keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    loss, acc, top5 = model.evaluate(test_ds)
    result = {"model": args.model, "dataset": args.dataset, "params": int(model.count_params()),
              "test_loss": float(loss), "test_acc": float(acc), "test_top5": float(top5)}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    tf.get_logger().setLevel("ERROR")
    main()
