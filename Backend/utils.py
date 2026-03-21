import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224

def load_model():
    return tf.keras.models.load_model("Model/best_model.keras")

def preprocess_image(image: Image.Image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    return np.expand_dims(image, axis=0)

def predict(image, model, class_names):
    processed = preprocess_image(image)
    preds = model.predict(processed)[0]

    top_3_idx = preds.argsort()[-3:][::-1]

    results = []
    for i in top_3_idx:
        results.append({
            "class no": str(i),
            "class": class_names[str(i)],
            "confidence": float(preds[i])
        })

    return results