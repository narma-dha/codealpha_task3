import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load model
model = tf.keras.models.load_model("digit_model.h5")

st.title("Handwritten Digit Recognition")

uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=200)

    image = image.resize((28, 28))

    img_array = np.array(image)

    # Invert colors
    img_array = 255 - img_array

    # Normalize
    img_array = img_array / 255.0

    # Reshape
    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)

    digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Digit: {digit}")
    st.write(f"Confidence: {confidence:.2f}%")
