"""
Convert animal_classifier.keras to model.tflite for the web server.

    python convert_to_tflite.py animal_classifier.keras model.tflite

The model gets two outputs: class probabilities and the pooled image features
(used by build_novelty.py / app.py to spot unfamiliar images).
The training-only augmentation block (RandomFlip, RandomRotation, ...) is skipped:
it does nothing at prediction time and TFLite cannot convert some of its ops.
"""
import os
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
import numpy as np
import tensorflow as tf

AUG = ("RandomFlip", "RandomRotation", "RandomZoom", "RandomContrast", "RandomBrightness",
       "RandomTranslation", "RandomCrop")

src, dst = (sys.argv[1:3] + ["animal_classifier.keras", "model.tflite"][len(sys.argv) - 1:])[:2]
model = keras.models.load_model(src, compile=False)


def is_augmentation(layer):
    if type(layer).__name__ in AUG:
        return True
    inner = getattr(layer, "layers", None)
    return bool(inner) and type(layer).__name__ == "Sequential" and \
        all(type(l).__name__ in AUG for l in inner)


inp = keras.Input(model.input_shape[1:])
x, feats = inp, None
for layer in model.layers[1:]:          # skip the InputLayer
    if not is_augmentation(layer):
        x = layer(x, training=False)
        if feats is None and type(layer).__name__ in ("GlobalAveragePooling2D", "GlobalMaxPooling2D"):
            feats = x                    # image features, used for the "unknown" check
infer = keras.Model(inp, [x, feats] if feats is not None else x)

tmp = tempfile.mkdtemp()
infer.export(tmp, format="tf_saved_model")
open(dst, "wb").write(tf.lite.TFLiteConverter.from_saved_model(tmp).convert())

# check: TFLite output must match the original Keras model
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    Interpreter = tf.lite.Interpreter
x = np.random.default_rng(0).integers(0, 255, (1,) + model.input_shape[1:]).astype("float32")
it = Interpreter(model_path=dst)
it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], x)
it.invoke()
n_cls = model.output_shape[-1]
outs = [it.get_tensor(d["index"]) for d in it.get_output_details()]
lite = next(o for o in outs if o.shape[-1] == n_cls)
ref = np.asarray(model(x, training=False))
print("outputs:", [o.shape for o in outs])
print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.1f} MB); "
      f"max difference vs Keras: {np.abs(lite - ref).max():.2e}")
