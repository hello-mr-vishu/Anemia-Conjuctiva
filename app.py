import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Anemia Detector", layout="centered")

@st.cache_resource
def load_anemia_model():
    # Loads the model only once to keep the app fast
    return tf.keras.models.load_model('best_anemia_model.h5')

model = load_anemia_model()

st.title("👁️ Conjunctiva Anemia Detection")
st.markdown("Upload a close-up image of the conjunctiva (inside the lower eyelid) for rapid analysis.")

uploaded_file = st.file_uploader("Choose a conjunctiva image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # 1. Display Image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', width=300)
    
    # 2. Preprocess
    img = image.resize((64, 64))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0) 
    
    # 3. Predict
    with st.spinner('Analyzing medical image...'):
        prediction = model.predict(img_array)[0][0]
    
    st.subheader("Results:")
    
    # 4. Display Logic
    if prediction > 0.5:
        confidence = prediction * 100
        st.success(f"**Classification: Non-Anemic**")
        st.progress(int(confidence))
        st.write(f"Confidence: {confidence:.2f}%")
    else:
        confidence = (1 - prediction) * 100
        st.error(f"**Classification: Anemic**")
        st.progress(int(confidence))
        st.write(f"Confidence: {confidence:.2f}%")
        st.warning("Recommendation: Please consult a healthcare professional for clinical verification.")