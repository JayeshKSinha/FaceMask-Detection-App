import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

# Load model once
@st.cache_resource
def load_model():
    model = keras.models.load_model("mask_model1.h5")
    return model

model = load_model()

st.title("Face Mask Detection App")
st.write("Upload an image and the app will predict if the face is with mask or without mask.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess: resize to 128x128 and scale to [0,1]
    img_resized = image.resize((128, 128))
    img_array = np.array(img_resized).astype("float32") / 255.0  # same scaling as X_train_scaled/X_test_scaled[file:1]
    img_array = np.expand_dims(img_array, axis=0)  # shape (1, 128, 128, 3)

    # Predict
    preds = model.predict(img_array)
    # Your model has Dense(2, activation='sigmoid') with sparse_categorical_crossentropy,
    # so take argmax as class index 0 or 1.[file:1]
    class_idx = np.argmax(preds, axis=1)[0]

    if class_idx == 1:
        label = "Face WITH Mask"
    else:
        label = "Face WITHOUT Mask"

    st.markdown(f"### Prediction: **{label}**")
    st.write(f"Raw model output: {preds[0]}")
