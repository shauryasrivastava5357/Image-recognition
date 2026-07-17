import streamlit as st
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import torch

st.set_page_config(page_title="Vision Transformer Image Recognition", layout="centered")

@st.cache_resource
def load_model():
    processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
    model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')
    return processor, model

st.title("Image Recognition with Vision Transformers")
st.write("Upload an image, and the ViT model will predict what it is.")

processor, model = load_model()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    st.write("Analyzing...")
    
    inputs = processor(images=image, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits
    top_indices = logits.topk(3).indices[0].tolist()
    
    st.subheader("Top Predictions:")
    
    for idx in top_indices:
        label = model.config.id2label[idx]
        confidence = torch.softmax(logits, dim=-1)[0, idx].item() * 100
        st.write(f"**{label.capitalize()}** ({confidence:.2f}% confidence)")
