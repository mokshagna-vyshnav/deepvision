"""
DeepVision - Text Detection System
==================================

A web-based OCR (Optical Character Recognition) system that extracts text from images.
Upload images through a user-friendly Streamlit interface and get accurate text extraction
with visual annotations showing detected text regions.

Features:
- Web-based interface using Streamlit
- Support for JPG, JPEG, PNG image formats
- Real-time text extraction using keras-ocr
- Visual annotation of detected text regions
- Clean text output display

Requirements:
- streamlit
- keras-ocr
- tensorflow
- matplotlib
- numpy

Usage:
    streamlit run text_detection.py
"""

import streamlit as st
import keras_ocr
import matplotlib.pyplot as plt
import numpy as np
import io

# Configure Streamlit page
st.set_page_config(
    page_title="DeepVision - Text Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .feature-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🎯 DeepVision - Text Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced OCR Technology for Text Extraction from Images</p>', unsafe_allow_html=True)

# Sidebar with information
with st.sidebar:
    st.header("📋 About DeepVision")
    st.markdown("""
    **DeepVision** is an AI-powered vision assistance system designed to help individuals with visual impairments.
    
    ### 🎯 Text Detection Features:
    - 📸 Upload images in multiple formats
    - 🔍 Advanced OCR text extraction
    - 📝 Clean text output
    - 🎨 Visual text annotations
    - 💡 Real-time processing
    
    ### 📁 Supported Formats:
    - JPG / JPEG
    - PNG
    
    ### 🚀 How to Use:
    1. Upload an image using the file uploader
    2. Wait for processing to complete
    3. View extracted text and annotations
    """)
    
    st.markdown("---")
    st.markdown("**🌟 Part of the DeepVision Suite:**")
    st.markdown("- Face Recognition System")
    st.markdown("- Object Detection System") 
    st.markdown("- Text Detection System (Current)")

# Main content area
st.header("📤 Upload an Image for Text Detection")

# Create columns for better layout
col1, col2 = st.columns([2, 1])

with col1:
    # File uploader
    image_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png"],
        help="Select an image containing text that you want to extract"
    )

with col2:
    if image_file is not None:
        st.markdown("### 📊 File Information")
        st.markdown(f"**Filename:** {image_file.name}")
        st.markdown(f"**File Size:** {len(image_file.getvalue())} bytes")
        st.markdown(f"**File Type:** {image_file.type}")

# Process the uploaded image
if image_file is not None:
    try:
        # Show processing message
        with st.spinner("🔄 Processing image and extracting text..."):
            # Convert uploaded file to BytesIO
            image_bytes = io.BytesIO(image_file.read())
            
            # Initialize the OCR pipeline
            pipeline = keras_ocr.pipeline.Pipeline()
            
            # Read and process the image
            images = keras_ocr.tools.read(image_bytes)
            images = images.reshape((-1,) + images.shape)
            
            # Perform text recognition
            prediction_groups = pipeline.recognize(images)
            
            # Extract text predictions
            text_predictions = []
            for predictions in prediction_groups:
                prediction_text = []
                for word in predictions:
                    prediction_text.append(word[0])
                text_predictions.append(" ".join(prediction_text))
        
        st.success("✅ Text extraction completed successfully!")
        
        # Display results in two columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎨 Annotated Image with Text Predictions")
            
            # Create the annotated image
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.imshow(images[0])
            keras_ocr.tools.drawAnnotations(image=images[0], predictions=prediction_groups[0], ax=ax)
            ax.axis("off")
            ax.set_title("Detected Text Regions", fontsize=14, fontweight='bold')
            
            # Display the plot
            st.pyplot(fig)
        
        with col2:
            st.subheader("📝 Extracted Text")
            
            if text_predictions and text_predictions[0].strip():
                # Display extracted text in a nice box
                st.markdown(
                    f'<div class="feature-box"><h4>🔍 Detected Text:</h4><p style="font-size: 1.1rem; line-height: 1.6;">{text_predictions[0]}</p></div>',
                    unsafe_allow_html=True
                )
                
                # Option to copy text
                if st.button("📋 Copy Text to Clipboard"):
                    st.code(text_predictions[0], language=None)
                    st.info("💡 Text displayed above - you can select and copy it!")
                    
                # Text statistics
                word_count = len(text_predictions[0].split())
                char_count = len(text_predictions[0])
                
                st.markdown("### 📊 Text Statistics")
                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.metric("Words", word_count)
                with metric_col2:
                    st.metric("Characters", char_count)
                    
            else:
                st.warning("⚠️ No text detected in the image. Please try:")
                st.markdown("""
                - An image with clearer text
                - Better lighting/contrast
                - Higher resolution image
                - Text in supported languages
                """)
        
        # Additional information section
        st.markdown("---")
        st.subheader("🛠️ Processing Details")
        
        detail_col1, detail_col2, detail_col3 = st.columns(3)
        
        with detail_col1:
            st.metric("Text Regions Found", len(prediction_groups[0]) if prediction_groups[0] else 0)
        
        with detail_col2:
            confidence_scores = [pred[1] for pred in prediction_groups[0]] if prediction_groups[0] else []
            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
            st.metric("Avg. Confidence", f"{avg_confidence:.2f}")
            
        with detail_col3:
            st.metric("Processing Status", "✅ Complete")
            
    except Exception as e:
        st.error(f"❌ Error processing image: {str(e)}")
        st.markdown("""
        **Possible solutions:**
        - Ensure the image file is not corrupted
        - Try a different image format
        - Check if the image contains readable text
        - Verify all required packages are installed
        """)
        
        # Show error details in expander
        with st.expander("🔧 Technical Error Details"):
            st.code(str(e))

else:
    # Show instructions when no file is uploaded
    st.markdown("""
    <div class="feature-box">
        <h3>📋 Instructions</h3>
        <ol>
            <li><strong>Upload Image:</strong> Click the file uploader above and select an image containing text</li>
            <li><strong>Wait for Processing:</strong> The system will automatically detect and extract text</li>
            <li><strong>View Results:</strong> See the annotated image and extracted text below</li>
            <li><strong>Copy Text:</strong> Use the copy button to get the extracted text</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Sample images or tips section
    st.markdown("### 💡 Tips for Better Results")
    
    tip_col1, tip_col2 = st.columns(2)
    
    with tip_col1:
        st.markdown("""
        **📸 Image Quality:**
        - Use high-resolution images
        - Ensure good lighting
        - Avoid blurry or distorted text
        - Clear contrast between text and background
        """)
    
    with tip_col2:
        st.markdown("""
        **📝 Text Format:**
        - Horizontal text works best
        - Standard fonts are more accurate
        - Avoid heavily stylized text
        - Multiple languages supported
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        <p><strong>DeepVision - Text Detection System</strong></p>
        <p>Powered by Keras OCR and Streamlit | Seeing Beyond Sight 👁️✨</p>
    </div>
    """,
    unsafe_allow_html=True
)

