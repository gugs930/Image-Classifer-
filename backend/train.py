"""Train an image classifier:  python train.py "C:\\path\\to\\dataset" """
import json, random, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SIZE = (224, 224)
BATCH = 32

def images_in(d):
    return [p for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS]

def find_classes(root):
    """Pick the folder that holds the most class sub-folders of images."""
    best = {}
    for d in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        found = {s.name: images_in(s) for s in sorted(d.iterdir()) if s.is_dir()}
        found = {k: v for k, v in found.items() if v}
        if len(found) > len(best):
            best = found
    if len(best) < 2:
        sys.exit("Need at least 2 folders of images (one folder per class).")
    return best

def load(path, label):
    def read(p):
        with Image.open(p.numpy().decode()) as im:
            return np.array(im.convert("RGB").resize(SIZE), dtype=np.float32)
    img = tf.py_function(read, [path], tf.float32)
    img.set_shape((*SIZE, 3))
    return img, label

def make_ds(items, training=False):
    ds = tf.data.Dataset.from_tensor_slices(([p for p, _ in items], [l for _, l in items]))
    if training:
        ds = ds.shuffle(len(items))
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(1)

def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit('Usage: python train.py "path\\to\\dataset folder"')
    classes = find_classes(Path(sys.argv[1]))
    names = list(classes)
    print("Classes:", names)

    random.seed(42)
    train, val, test = [], [], []
    for label, name in enumerate(names):
        files = [str(p) for p in classes[name]]
        random.shuffle(files)
        a, b = int(len(files) * 0.7), int(len(files) * 0.85)
        train += [(f, label) for f in files[:a]]
        val += [(f, label) for f in files[a:b]]
        test += [(f, label) for f in files[b:]]

    base = tf.keras.applications.MobileNetV2(input_shape=(*SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = layers.Input((*SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(make_ds(train, True), validation_data=make_ds(val), epochs=8,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])

    test_ds = make_ds(test)
    pred = model.predict(test_ds).argmax(axis=1)
    true = np.array([l for _, l in test])
    print(f"Test accuracy: {(pred == true).mean():.2%}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(tf.math.confusion_matrix(true, pred, num_classes=len(names)).numpy())

    out = Path(__file__).parent
    model.save(out / "model.keras")
    (out / "labels.json").write_text(json.dumps(names))
    print("Saved model.keras and labels.json")

if __name__ == "__main__":
    main()
