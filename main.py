"""
Streamlit application for Fashion MNIST image classification.
This app loads a pre-trained TensorFlow model and classifies uploaded images of clothing items.
"""

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# Page configuration
st.set_page_config(
    page_title="Fashion MNIST Classifier",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("👗 Fashion MNIST Image Classifier")
st.markdown("""
This application classifies images of clothing items using a pre-trained Artificial Neural Network (ANN).
Upload an image or use an example to get predictions.
""")

# Class names
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Load model (cached)
@st.cache_resource
def load_model():
    """Load the pre-trained model."""
    model_path = os.path.join(os.path.dirname(__file__), 'model', 'fashion_mnist_model.h5')
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

# Preprocess image
def preprocess_image(image):
    """
    Preprocess the uploaded image to match the model's expected input.
    - Resize to 28x28 (Fashion MNIST input size)
    - Convert to grayscale if necessary
    - Normalize pixel values to [0, 1]
    """
    # Convert to grayscale if RGB
    if image.mode != 'L':
        image = image.convert('L')
    
    # Resize to 28x28
    image = image.resize((28, 28))
    
    # Convert to numpy array and normalize
    img_array = np.array(image) / 255.0
    
    # Add batch dimension (1, 28, 28)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array, image

# Make predictions
def predict(model, img_array):
    """Make predictions on the preprocessed image."""
    predictions = model.predict(img_array, verbose=0)
    probabilities = predictions[0]
    predicted_class_idx = np.argmax(probabilities)
    confidence = probabilities[predicted_class_idx]
    
    return predicted_class_idx, confidence, probabilities

# Sidebar for configuration
st.sidebar.header("📋 Configuration")

# Load the model
model = load_model()

if model is not None:
    # Tabs for different input methods
    tab1, tab2, tab3 = st.tabs(["📤 Upload Image", "📷 Example Images", "ℹ️ About"])
    
    with tab1:
        st.subheader("Upload an Image")
        st.write("Upload a 28x28 pixel grayscale image or any image (will be resized and converted).")
        
        uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png', 'gif', 'bmp'])
        
        if uploaded_file is not None:
            try:
                # Display the uploaded image
                image = Image.open(uploaded_file)
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Original Image")
                    st.image(image, use_column_width=True)
                
                # Preprocess
                img_array, processed_image = preprocess_image(image)
                
                with col2:
                    st.subheader("Preprocessed (28x28 Grayscale)")
                    st.image(processed_image, use_column_width=True, clamp=True)
                
                # Make prediction
                if st.button("🎯 Classify Image", key="upload"):
                    with st.spinner("Classifying..."):
                        predicted_idx, confidence, probabilities = predict(model, img_array)
                    
                    st.success("✅ Prediction Complete!")
                    
                    # Display results
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.metric("Predicted Class", class_names[predicted_idx])
                        st.metric("Confidence", f"{confidence*100:.2f}%")
                    
                    with col2:
                        st.subheader("Class Probabilities")
                        # Create bar chart
                        fig, ax = plt.subplots(figsize=(10, 6))
                        colors = ['#FF6B6B' if i == predicted_idx else '#4ECDC4' for i in range(len(class_names))]
                        bars = ax.barh(class_names, probabilities, color=colors)
                        ax.set_xlabel("Probability")
                        ax.set_xlim(0, 1)
                        ax.invert_yaxis()
                        
                        # Add value labels
                        for i, bar in enumerate(bars):
                            width = bar.get_width()
                            ax.text(width, bar.get_y() + bar.get_height()/2, 
                                   f'{probabilities[i]*100:.1f}%', 
                                   ha='left', va='center', fontsize=9)
                        
                        st.pyplot(fig, use_column_width=True)
            
            except Exception as e:
                st.error(f"❌ Error processing image: {str(e)}")
                st.info("Please make sure you uploaded a valid image file (JPG, PNG, GIF, or BMP)")
    
    with tab2:
        st.subheader("Example Images from Test Dataset")
        st.write("These are real images from the Fashion MNIST test set.")
        
        # Load test dataset
        fashion_mnist = tf.keras.datasets.fashion_mnist
        _, (test_images, test_labels) = fashion_mnist.load_data()
        
        # Select random examples
        num_examples = st.slider("Number of examples to show", 1, 10, 5)
        indices = np.random.choice(len(test_images), num_examples, replace=False)
        
        cols = st.columns(num_examples)
        
        for col_idx, idx in enumerate(indices):
            with cols[col_idx]:
                img = test_images[idx]
                true_label = test_labels[idx]
                
                # Display image
                st.image(img, use_column_width=True, clamp=True)
                st.caption(f"True: {class_names[true_label]}")
                
                # Predict
                img_normalized = img / 255.0
                img_batch = np.expand_dims(img_normalized, axis=0)
                pred_idx, confidence, _ = predict(model, img_batch)
                
                # Show prediction with color coding
                if pred_idx == true_label:
                    st.markdown(f"✅ **Predicted:** {class_names[pred_idx]}")
                else:
                    st.markdown(f"❌ **Predicted:** {class_names[pred_idx]}")
                st.caption(f"Confidence: {confidence*100:.1f}%")
    
    with tab3:
        st.subheader("About This Application")
        st.markdown("""
        ### Model Details
        - **Dataset:** Fashion MNIST (10,000 test images, 60,000 training images)
        - **Architecture:** Artificial Neural Network (ANN)
        - **Input:** 28x28 grayscale images
        - **Classes:** 10 clothing item types
        - **Framework:** TensorFlow/Keras
        
        ### Classes
        The model can classify images into these 10 categories:
        1. T-shirt/top
        2. Trouser
        3. Pullover
        4. Dress
        5. Coat
        6. Sandal
        7. Shirt
        8. Sneaker
        9. Bag
        10. Ankle boot
        
        ### How to Use
        1. **Upload an Image:** Go to the "Upload Image" tab and select an image file
        2. **View Examples:** Check the "Example Images" tab to see test set examples
        3. **Get Predictions:** Click the "Classify Image" button to see predictions
        
        ### Technical Notes
        - Images are automatically resized to 28x28 pixels
        - Color images are converted to grayscale
        - Pixel values are normalized to [0, 1]
        - Predictions show confidence scores for all 10 classes
        """)
        
        st.divider()
        st.info("Built with Streamlit, TensorFlow, and Keras")

else:
    st.error("❌ Model not found. Please ensure the model file exists at `model/fashion_mnist_model.h5`")
