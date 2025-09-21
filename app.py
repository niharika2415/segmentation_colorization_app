import streamlit as st
import os
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import urllib.request
from PIL import Image

# Model Loading and Caching
@st.cache_resource
def download_model_files():
    """Downloads necessary model files and returns their paths."""
    MODELS_DIR = "models"
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    prototxt_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/colorization_deploy_v2.prototxt"
    model_url = "http://eecs.berkeley.edu/~rich.zhang/projects/rbf_colorization/model/colorization_release_v2.caffemodel"
    points_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/colorization_release_v2_pts_in_hull.npy"
    
    prototxt_path = os.path.join(MODELS_DIR, "colorization_deploy_v2.prototxt")
    model_path = os.path.join(MODELS_DIR, "colorization_release_v2.caffemodel")
    points_path = os.path.join(MODELS_DIR, "pts_in_hull.npy")
    
    for url, path in [(prototxt_url, prototxt_path), (model_url, model_path), (points_url, points_path)]:
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
    return prototxt_path, model_path, points_path

@st.cache_resource
def load_colorization_model(prototxt_path, model_path, points_path):
    """Loads and returns the pre-trained colorization model."""
    color_net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    pts = np.load(points_path)
    class8 = color_net.getLayerId("class8_ab")
    conv8 = color_net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    color_net.getLayer(class8).blobs = [pts.astype("float32")]
    color_net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, cv2.CV_32F)]
    return color_net

@st.cache_resource
def load_segmentation_model():
    """Loads and returns the pre-trained segmentation model."""
    return hub.load("https://tfhub.dev/google/imagenet/mobilenet_v2_100_224/segmentation/2")

# Core Processing Logic
def get_segmentation_mask(image_data, model):
    """Generates a segmentation mask from an image."""
    img_tf = tf.image.decode_image(image_data, channels=3)
    img_tf = tf.image.resize(img_tf, (224, 224))
    img_tf = tf.cast(img_tf, tf.float32) / 255.0
    img_batch = tf.expand_dims(img_tf, 0)
    predictions = model(img_batch)
    return tf.argmax(predictions, axis=-1).numpy()[0]

def process_image(uploaded_file, selected_class_id, color_net, seg_model):
    """Performs the main targeted colorization process."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    h, w, _ = img.shape
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Get segmentation mask
    seg_mask_224 = get_segmentation_mask(file_bytes, seg_model)
    seg_mask = cv2.resize(seg_mask_224.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    # Colorization
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    L = img_lab[:, :, 0]
    L_resized = cv2.resize(L, (224, 224))
    
    color_net.setInput(cv2.dnn.blobFromImage(L_resized, 1.0, (224, 224), (50, 50, 50), False))
    ab_channels = color_net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab_channels = cv2.resize(ab_channels, (w, h), interpolation=cv2.INTER_LINEAR)
    
    colorized_img = np.concatenate([img_gray[:, :, np.newaxis], ab_channels], axis=2)
    colorized_img = cv2.cvtColor(colorized_img.astype("uint8"), cv2.COLOR_Lab2BGR)
    
    # Merge based on selected class ID
    final_img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    boolean_mask = (seg_mask == selected_class_id)
    mask_3_channel = np.stack([boolean_mask] * 3, axis=-1)
    final_img[mask_3_channel] = colorized_img[mask_3_channel]
    
    return final_img

# Streamlit UI Layout
st.set_page_config(page_title="Targeted Colorization", layout="wide")
st.title("Targeted Image Colorization 🎨")
st.markdown("Upload a grayscale image and select a region to bring to life with color!")

# Side panel for controls
with st.sidebar:
    st.header("Upload & Select")
    uploaded_file = st.file_uploader("Choose a grayscale image", type=["jpg", "jpeg", "png"])
    
    st.subheader("Select Region to Colorize")
    # This is a list of common objects from the segmentation model.
    # Expandable list with more of the 1000 ImageNet classes.
    class_options = {
        "Person": 20, "Car": 220, "Sky": 17, "Tree": 10, 
        "Grass": 13, "Dog": 65, "Bicycle": 551, "Building": 60, "Water": 978
    }
    selected_class_name = st.selectbox("Select an object or region:", list(class_options.keys()))
    selected_class_id = class_options[selected_class_name]
    
    if st.button("Apply Colorization"):
        if uploaded_file is None:
            st.error("Please upload an image first!")

# Main content area
if uploaded_file:
    # Use columns to display images side-by-side
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(uploaded_file, use_column_width=True)
    
    with col2:
        st.subheader("Colorized Result")
        # Load and process models
        with st.spinner("Processing image... this may take a moment."):
            prototxt_path, model_path, points_path = download_model_files()
            color_net = load_colorization_model(prototxt_path, model_path, points_path)
            seg_model = load_segmentation_model()
            
            # Process and display the image
            final_img_bgr = process_image(uploaded_file, selected_class_id, color_net, seg_model)
            final_img_rgb = cv2.cvtColor(final_img_bgr, cv2.COLOR_BGR2RGB)
            st.image(final_img_rgb, use_column_width=True)

    st.success("Colorization complete! 🎉")

else:
    st.info("Upload an image to get started.")
