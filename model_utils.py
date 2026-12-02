"""Model loading, exact training preprocessing, and prediction helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

try:
    import keras
    from keras import layers
except ImportError:  # Fallback for TensorFlow 2.13-2.15 bundled Keras
    from tensorflow import keras
    from tensorflow.keras import layers

from disease_info import CLASS_NAMES

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.15

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_CANDIDATES = [
    "efficientnetb0_S1.keras",
    "efficientnetb0_S1.h5",
    "efficientnetb0_S1.weights.h5",
    "efficientnetb0_S1.tflite",
]


@keras.saving.register_keras_serializable(package="TomatoClassifier")
class ClipLayer(layers.Layer):
    """Serializable clipping layer matching the training notebooks."""

    def call(self, inputs):
        if hasattr(keras, "ops"):
            return keras.ops.clip(inputs, 0, 255)
        return tf.clip_by_value(inputs, 0, 255)


PREPROC_MAP = {
    "densenet121": keras.applications.densenet.preprocess_input,
    "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
    "efficientnetb0": keras.applications.efficientnet.preprocess_input,
}

BACKBONE_MAP = {
    "densenet121": keras.applications.DenseNet121,
    "mobilenetv2": keras.applications.MobileNetV2,
    "efficientnetb0": keras.applications.EfficientNetB0,
}


@keras.saving.register_keras_serializable(package="TomatoClassifier")
class PreprocessLayer(layers.Layer):
    """Serializable backbone preprocessing layer (avoids Lambda deserialization issues)."""

    def __init__(self, model_name: str = "efficientnetb0", **kwargs):
        super().__init__(**kwargs)
        self.model_name = model_name

    def call(self, inputs):
        return PREPROC_MAP[self.model_name](inputs)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"model_name": self.model_name})
        return cfg


@dataclass
class LoadedModelBundle:
    backend_type: str  # "keras", "tflite", or "demo_untrained"
    model_obj: Any
    model_path: Optional[str]
    is_trained: bool
    status_message: str


@dataclass
class PredictionResult:
    top_class: str
    top_confidence: float
    top3: List[Tuple[str, float]]
    all_probs: np.ndarray
    margin_top1_top2: float
    warnings: List[str]
    is_low_confidence: bool
    is_ambiguous: bool
    is_trained_model: bool


def build_classifier_s1(
    model_name: str = "efficientnetb0",
    num_classes: int = len(CLASS_NAMES),
    backbone_weights: Optional[str] = None,
) -> keras.Model:
    """Reconstruct exact Scenario 1 architecture matching train_all_models.ipynb."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
    x = PreprocessLayer(model_name, name="preprocess")(inputs)
    base = BACKBONE_MAP[model_name](
        weights=backbone_weights,
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(512, kernel_regularizer=keras.regularizers.L2(1e-4), name="dense_512")(x)
    x = layers.BatchNormalization(name="bn_512")(x)
    x = layers.Activation("relu", name="relu_512")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(256, kernel_regularizer=keras.regularizers.L2(1e-4), name="dense_256")(x)
    x = layers.BatchNormalization(name="bn_256")(x)
    x = layers.Activation("relu", name="relu_256")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=keras.regularizers.L2(1e-4),
        dtype="float32",
        name="output",
    )(x)
    return keras.Model(inputs, outputs, name=f"{model_name}_S1")


def build_efficientnetb0_s1(
    num_classes: int = len(CLASS_NAMES),
    backbone_weights: Optional[str] = None,
) -> keras.Model:
    """Backward-compatible wrapper for building EfficientNetB0 Scenario 1."""
    return build_classifier_s1(
        model_name="efficientnetb0",
        num_classes=num_classes,
        backbone_weights=backbone_weights,
    )


def _find_model_file() -> Optional[str]:
    if not os.path.isdir(MODELS_DIR):
        return None
    for fname in MODEL_CANDIDATES:
        candidate = os.path.join(MODELS_DIR, fname)
        if os.path.isfile(candidate):
            return candidate
    for fname in sorted(os.listdir(MODELS_DIR)):
        if fname.lower().endswith((".keras", ".h5", ".tflite")):
            return os.path.join(MODELS_DIR, fname)
    return None


def _load_keras_model(path: str) -> keras.Model:
    custom_objects = {
        "ClipLayer": ClipLayer,
        "PreprocessLayer": PreprocessLayer,
        "preprocess_input": keras.applications.efficientnet.preprocess_input,
    }
    try:
        return keras.models.load_model(
            path,
            custom_objects=custom_objects,
            compile=False,
            safe_mode=False,
        )
    except TypeError:
        # TensorFlow/Keras 2.13 does not accept safe_mode argument
        return keras.models.load_model(path, custom_objects=custom_objects, compile=False)


def load_model_bundle() -> LoadedModelBundle:
    """Load trained EfficientNetB0 S1 model if available, else explicit untrained UI demo mode."""
    model_path = _find_model_file()
    if model_path is None:
        demo_model = build_efficientnetb0_s1(backbone_weights=None)
        return LoadedModelBundle(
            backend_type="demo_untrained",
            model_obj=demo_model,
            model_path=None,
            is_trained=False,
            status_message=(
                "File model terlatih belum ditemukan di folder app/models/. "
                "Aplikasi berjalan dalam Mode Simulasi (bobot acak/belum terlatih)."
            ),
        )

    lower = model_path.lower()
    if lower.endswith(".tflite"):
        try:
            from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter  # type: ignore
        except ImportError:
            TFLiteInterpreter = tf.lite.Interpreter
        interpreter = TFLiteInterpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return LoadedModelBundle(
            backend_type="tflite",
            model_obj=interpreter,
            model_path=model_path,
            is_trained=True,
            status_message=f"Model TFLite aktif: {os.path.basename(model_path)}",
        )

    if lower.endswith(".weights.h5"):
        inferred_name = "efficientnetb0"
        for candidate_name in BACKBONE_MAP:
            if candidate_name in lower:
                inferred_name = candidate_name
                break
        model = build_classifier_s1(model_name=inferred_name, backbone_weights=None)
        model.load_weights(model_path)
        return LoadedModelBundle(
            backend_type="keras",
            model_obj=model,
            model_path=model_path,
            is_trained=True,
            status_message=f"Bobot Keras aktif ({inferred_name}): {os.path.basename(model_path)}",
        )

    try:
        model = _load_keras_model(model_path)
        return LoadedModelBundle(
            backend_type="keras",
            model_obj=model,
            model_path=model_path,
            is_trained=True,
            status_message=f"Model Keras aktif: {os.path.basename(model_path)}",
        )
    except Exception as exc:
        demo_model = build_efficientnetb0_s1(backbone_weights=None)
        return LoadedModelBundle(
            backend_type="demo_untrained",
            model_obj=demo_model,
            model_path=model_path,
            is_trained=False,
            status_message=(
                f"Gagal memuat {os.path.basename(model_path)} pada versi Keras/TF saat ini "
                f"({type(exc).__name__}: {exc}). Pastikan menjalankan dengan TensorFlow >= 2.16 "
                "atau ekspor ulang dalam format .weights.h5 / .tflite."
            ),
        )


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    Preprocess image identically to EfficientNetB0 Scenario 1 training pipeline:
    1. Apply EXIF orientation & convert to RGB.
    2. Bilinear resize to 224x224 (matching image_dataset_from_directory).
    3. Cast to uint8 then float32 in [0, 255] (matching make_ds).
    """
    rgb_img = ImageOps.exif_transpose(pil_image).convert("RGB")
    arr = np.asarray(rgb_img, dtype=np.float32)
    resized = tf.image.resize(arr, (IMG_SIZE, IMG_SIZE), method="bilinear")
    uint8_tensor = tf.cast(resized, tf.uint8)
    float_tensor = tf.cast(uint8_tensor, tf.float32)
    return tf.expand_dims(float_tensor, axis=0).numpy()


def _check_image_quality(pil_image: Image.Image) -> List[str]:
    notes: List[str] = []
    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    if min(rgb.size) < 64:
        notes.append(
            f"Resolusi gambar sangat kecil ({rgb.size[0]}×{rgb.size[1]} piksel); hasil bisa kurang akurat."
        )
    if float(np.std(arr)) < 10.0:
        notes.append("Gambar tampak hampir polos/seragam atau terlalu gelap/terang.")
    return notes


def predict_image(bundle: LoadedModelBundle, pil_image: Image.Image) -> PredictionResult:
    """Run inference and compute Top-3 classes plus confidence/ambiguity warnings."""
    input_batch = preprocess_image(pil_image)

    if bundle.backend_type == "tflite":
        interpreter = bundle.model_obj
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        input_dtype = input_details[0]["dtype"]
        interpreter.set_tensor(input_details[0]["index"], input_batch.astype(input_dtype))
        interpreter.invoke()
        raw_probs = interpreter.get_tensor(output_details[0]["index"])[0]
    else:
        raw_probs = bundle.model_obj.predict(input_batch, verbose=0)[0]

    probs = np.asarray(raw_probs, dtype=np.float64)
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    sorted_indices = np.argsort(probs)[::-1]
    top_idx = int(sorted_indices[0])
    second_idx = int(sorted_indices[1])

    top_class = CLASS_NAMES[top_idx]
    top_conf = float(probs[top_idx])
    second_class = CLASS_NAMES[second_idx]
    second_conf = float(probs[second_idx])
    margin = top_conf - second_conf

    top3 = [(CLASS_NAMES[int(i)], float(probs[int(i)])) for i in sorted_indices[:3]]

    warnings = _check_image_quality(pil_image)
    is_low_conf = top_conf < CONFIDENCE_THRESHOLD
    is_ambiguous = margin < MARGIN_THRESHOLD

    if not bundle.is_trained:
        warnings.append(
            "Model terlatih belum terpasang di app/models/; nilai probabilitas berasal dari bobot acak "
            "(hanya untuk verifikasi antarmuka)."
        )
    else:
        if is_low_conf:
            warnings.append(
                f"Confidence rendah ({top_conf * 100:.1f}% < {CONFIDENCE_THRESHOLD * 100:.0f}%). "
                "Kemungkinan gambar bukan daun tomat, buram, tertutup latar belakang ramai, atau "
                "kondisi pencahayaan jauh berbeda dari dataset PlantVillage."
            )
        if is_ambiguous:
            warnings.append(
                f"Selisih keyakinan antara peringkat ke-1 ({top_class}) dan ke-2 ({second_class}) "
                f"tipis ({margin * 100:.1f} poin persentase). Disarankan foto ulang lebih dekat pada gejala daun."
            )
        if bundle.model_path and "_s3" in os.path.basename(bundle.model_path).lower():
            warnings.append(
                "Model yang dimuat berasal dari Skenario 3 (CLAHE+Augmentasi). "
                "Aplikasi ini menerapkan preprocessing Skenario 1 tanpa CLAHE; gunakan model _S1 untuk hasil optimal."
            )

    return PredictionResult(
        top_class=top_class,
        top_confidence=top_conf,
        top3=top3,
        all_probs=probs,
        margin_top1_top2=margin,
        warnings=warnings,
        is_low_confidence=is_low_conf,
        is_ambiguous=is_ambiguous,
        is_trained_model=bundle.is_trained,
    )
