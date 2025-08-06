# DeepVision - AI-Powered Vision Assistance System

DeepVision is a cutting-edge AI solution designed to assist individuals with visual impairments. Our system integrates advanced computer vision technologies to provide real-time assistance through multiple AI-powered features.

## 🎯 Key Features

### 1. **Face Recognition System**
- Register and recognize people in real-time
- Camera-based face detection and identification
- Image capture and storage capabilities
- User-friendly menu interface

### 2. **Object Detection System** 
- Real-time object detection using YOLOv5
- Voice announcements for detected objects
- Live camera feed with bounding box visualization
- Supports 80+ object classes

### 3. **Text Detection System**
- Optical Character Recognition (OCR) from images
- Extract text from photos and documents
- Web-based interface for easy image uploads
- Real-time text extraction and display

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- Webcam/Camera access
- Windows/Mac/Linux compatible

### Quick Installation
```bash
# Clone the repository
git clone <repository-url>
cd deepvision

# Install dependencies
pip install -r requirements.txt

# Run face recognition system
python face_recognition.py

# Run object detection system  
python object_detection.py

# Run text detection system
streamlit run text_detection.py
```

## 🛠️ System Requirements

- **Face Recognition**: PyTorch, OpenCV, facenet-pytorch
- **Object Detection**: PyTorch, YOLOv5, gTTS
- **Text Detection**: TensorFlow, keras-ocr, Streamlit

## 💡 Usage

Each system can be run independently:

1. **Face Recognition**: `python face_recognition.py` - Interactive menu for registration and recognition
2. **Object Detection**: `python object_detection.py` - Real-time object detection with voice
3. **Text Detection**: `streamlit run text_detection.py` - Web interface for OCR

## 🎭 Project Vision

DeepVision empowers individuals with visual impairments to lead independent and fulfilling lives through:
- **Person Recognition**: Identify family, friends, and colleagues
- **Environment Awareness**: Understand surroundings through object detection
- **Text Access**: Read documents, signs, and written content
- **Voice Integration**: Audio feedback for seamless interaction

## 📊 Impact

With over 285 million people worldwide being visually impaired (39 million blind), DeepVision aims to provide accessible technology that enhances independence and quality of life.

## 🤝 Contributing

We welcome contributions to make DeepVision even better! Please feel free to submit issues, feature requests, or pull requests.

## 📜 License

This project is open source and available under the MIT License.

---

**DeepVision - Seeing Beyond Sight** 👁️✨
