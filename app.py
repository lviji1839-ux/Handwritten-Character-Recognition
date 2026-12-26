import streamlit as st
import numpy as np
from PIL import Image

st.set_page_config(page_title="Handwritten Digit Recognition")

# Load trained model weights
data = np.load("handwritten_weights (2).npz")

weights1 = data["weights1"]
bias1 = data["bias1"]
weights2 = data["weights2"]
bias2 = data["bias2"]


def preprocess_image(image):
    image = image.convert("L")

    # Convert black handwriting into white pixels
    image_array = np.array(image)

    # Identify the digit
    digit_mask = image_array < 200

    if not np.any(digit_mask):
        return None

    # Crop extra white space
    rows = np.where(np.any(digit_mask, axis=1))[0]
    cols = np.where(np.any(digit_mask, axis=0))[0]

    cropped = image.crop((
        cols[0], rows[0],
        cols[-1] + 1, rows[-1] + 1
    ))

    # Convert digit to MNIST-style white-on-black
    cropped_array = 255 - np.array(cropped)

    # Resize while keeping proportions
    digit = Image.fromarray(cropped_array)
    digit.thumbnail((20, 20))

    # Place digit in a 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2

    canvas.paste(digit, (x, y))

    # Normalize and flatten
    final_array = np.array(canvas) / 255.0

    return final_array.reshape(1, 784)


st.title("Handwritten Digit Recognition")
st.write("Upload a handwritten digit image (0–9).")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image")

    if st.button("Predict Digit"):

        image_array = preprocess_image(image)

        if image_array is None:
            st.error("Please upload a clear handwritten digit.")
        else:
            hidden = np.maximum(
                0,
                np.dot(image_array, weights1) + bias1
            )

            output = np.dot(hidden, weights2) + bias2

            output = np.exp(output - np.max(output))
            probabilities = output / np.sum(output)

            digit = int(np.argmax(probabilities))

            st.success(f"Predicted Digit: {digit}")

            st.write(
                f"Confidence: {probabilities[0][digit] * 100:.2f}%"
            )