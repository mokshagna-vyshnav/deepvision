# DeepVision Project Structure

```
deepvision/
├── README.md                    # Main project documentation
├── requirements.txt             # Python dependencies
├── face_recognition.py          # Face Recognition System (main)
├── object_detection.py          # Object Detection System (main)
├── text_detection.py            # Text Detection System (main)
├── yolov5s.pt                  # YOLOv5 model weights
├── database/                    # Face recognition database (auto-created)
│   ├── faces.pkl               # Face embeddings database
│   └── images/                 # Captured face images
├── yolov5-env/                 # Python virtual environment
└── legacy/                     # Original files (backup)
    ├── face_recognition_legacy.py
    ├── object_detection_legacy.py
    └── database_backup/
```

## Core System Files:

### 1. face_recognition.py
- **Purpose**: Complete face registration and recognition system
- **Features**: Menu interface, camera capture, face detection, database management
- **Dependencies**: PyTorch, facenet-pytorch, OpenCV, PIL, matplotlib

### 2. object_detection.py  
- **Purpose**: Real-time object detection with voice announcements
- **Features**: YOLOv5 detection, gTTS voice synthesis, live camera feed
- **Dependencies**: PyTorch, OpenCV, gTTS, numpy

### 3. text_detection.py
- **Purpose**: OCR text extraction from uploaded images
- **Features**: Streamlit web interface, keras-ocr processing, visual annotations
- **Dependencies**: Streamlit, keras-ocr, TensorFlow, matplotlib

## Quick Start:

```bash
# Install dependencies
pip install -r requirements.txt

# Run individual systems
python face_recognition.py      # Face Recognition
python object_detection.py      # Object Detection  
streamlit run text_detection.py # Text Detection (web interface)
```

## Environment:
- Python 3.8+
- Virtual environment: yolov5-env/
- Platform: Windows/Mac/Linux compatible
