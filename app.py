import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf

# ---------------------------------------------------
# MODEL PATH
# ---------------------------------------------------

MODEL_PATH = "pneumonia_model.h5"

# ---------------------------------------------------
# LOAD MODEL FUNCTION
# ---------------------------------------------------

def load_model_safe(path):

    print("Checking model path:", path)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found:\n{path}"
        )

    try:
        model = tf.keras.models.load_model(
            path,
            compile=False
        )

        print("Model loaded successfully!")

        return model

    except Exception as e:
        raise RuntimeError(
            f"Could not load model: {e}"
        )

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

print("Loading model...")

model = load_model_safe(MODEL_PATH)

# ---------------------------------------------------
# PREDICTION FUNCTION
# ---------------------------------------------------

def predict_xray(image):

    if image is None:
        return "Please upload a chest X-ray image."

    try:

        img = Image.fromarray(image).convert("RGB")

        img = img.resize((150, 150))

        img_array = np.array(img) / 255.0

        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(
            img_array,
            verbose=0
        )[0][0]

        if prediction > 0.5:

            confidence = float(prediction) * 100

            return (
                f"Result: PNEUMONIA DETECTED\n"
                f"Confidence: {confidence:.2f}%"
            )

        else:

            confidence = (1 - float(prediction)) * 100

            return (
                f"Result: NORMAL\n"
                f"Confidence: {confidence:.2f}%"
            )

    except Exception as e:

        return f"Prediction error: {e}"

# ---------------------------------------------------
# GRADIO UI
# ---------------------------------------------------

demo = gr.Interface(
    fn=predict_xray,

    inputs=gr.Image(
        type="numpy",
        label="Upload Chest X-Ray"
    ),

    outputs=gr.Textbox(
        label="Result",
        lines=5
    ),

    title="Chest X-Ray Pneumonia Detection",

    description=(
        "Upload a chest X-ray image to detect pneumonia."
    )
)

# ---------------------------------------------------
# RUN APP
# ---------------------------------------------------

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", "7860"))
)
