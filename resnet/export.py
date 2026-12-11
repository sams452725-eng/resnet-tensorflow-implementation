"""Export a trained Keras model to SavedModel and TFLite (FP32 / FP16 / INT8)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from resnet.data import _normalize


def representative_dataset(n: int = 200):
    (x, _), _ = keras.datasets.cifar10.load_data()
    for i in range(n):
        yield [tf.expand_dims(_normalize(x[i]), 0)]


def export(model_path: str, out_dir: str, quant: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(model_path)
    model.export(str(out / "saved_model"))  # TF SavedModel for TF Serving

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quant == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quant == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    tflite = converter.convert()
    path = out / f"model_{quant}.tflite"
    path.write_bytes(tflite)
    print(f"TFLite({quant}) -> {path} ({len(tflite) / 1024:.1f} KB)")


def evaluate_tflite(tflite_path: str, n: int = 1000) -> float:
    """Accuracy of a TFLite model on the CIFAR-10 test set (first n samples)."""
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
    _, (x_test, y_test) = keras.datasets.cifar10.load_data()
    correct = 0
    for i in range(n):
        x = _normalize(x_test[i])[None].numpy()
        if inp["dtype"] == np.int8:
            scale, zp = inp["quantization"]
            x = (x / scale + zp).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        correct += int(np.argmax(interp.get_tensor(outp["index"])) == y_test[i][0])
    return correct / n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="path to .keras file")
    p.add_argument("--out", default="exported")
    p.add_argument("--quant", choices=["fp32", "fp16", "int8"], default="fp32")
    p.add_argument("--eval", action="store_true")
    a = p.parse_args()
    export(a.model, a.out, a.quant)
    if a.eval:
        print("TFLite accuracy:", evaluate_tflite(str(Path(a.out) / f"model_{a.quant}.tflite")))
