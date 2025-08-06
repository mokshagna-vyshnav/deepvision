"""
DeepVision - Face Recognition System
====================================

A comprehensive face recognition system that allows users to:
1. Register new people with their faces
2. Recognize registered people in real-time
3. View captured images
4. Manage face database

Features:
- Real-time face detection using MTCNN
- Face recognition using FaceNet embeddings
- User-friendly menu interface
- Error handling and validation
- Image storage and viewing capabilities

Requirements:
- PyTorch
- facenet-pytorch  
- OpenCV
- PIL/Pillow
- matplotlib

Usage:
    python face_recognition.py
"""

import os
import torch
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from facenet_pytorch import MTCNN, InceptionResnetV1
import pickle
from pathlib import Path

class DeepVisionFaceRecognition:
    def __init__(self):
        """Initialize the face recognition system."""
        print("🎯 Initializing DeepVision Face Recognition System...")
        
        # Check if CUDA is available
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f"📱 Using device: {self.device}")
        
        # Initialize MTCNN for face detection
        self.mtcnn = MTCNN(
            image_size=160, 
            margin=0, 
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7], 
            factor=0.709, 
            post_process=True,
            device=self.device
        )
        
        # Initialize InceptionResnet for face recognition
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        
        # Setup directories
        self.database_dir = Path("database")
        self.images_dir = self.database_dir / "images"
        self.database_file = self.database_dir / "faces.pkl"
        
        # Create directories if they don't exist
        self.database_dir.mkdir(exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)
        
        # Load existing database
        self.face_database = self.load_database()
        
        print("✅ DeepVision Face Recognition System initialized successfully!")

    def load_database(self):
        """Load the face database from file."""
        if self.database_file.exists():
            try:
                with open(self.database_file, 'rb') as f:
                    database = pickle.load(f)
                print(f"📊 Loaded {len(database)} people from database")
                return database
            except Exception as e:
                print(f"⚠️ Error loading database: {e}")
                return {}
        return {}

    def save_database(self):
        """Save the face database to file."""
        try:
            with open(self.database_file, 'wb') as f:
                pickle.dump(self.face_database, f)
            print("💾 Database saved successfully")
        except Exception as e:
            print(f"❌ Error saving database: {e}")

    def validate_camera(self):
        """Check if camera is available."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not access camera. Please check:")
            print("   • Camera is connected")
            print("   • No other applications are using the camera")
            print("   • Camera permissions are granted")
            return False
        cap.release()
        return True

    def capture_face(self, person_name):
        """Capture and process a face for registration."""
        if not self.validate_camera():
            return False
            
        print(f"📸 Starting face capture for: {person_name}")
        print("🎯 Position your face in front of the camera")
        print("📋 Instructions:")
        print("   • Look directly at the camera")
        print("   • Ensure good lighting")
        print("   • Keep face centered in frame")
        print("   • Press SPACE to capture, ESC to cancel")
        
        cap = cv2.VideoCapture(0)
        face_captured = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Could not read frame from camera")
                break
                
            # Display the frame
            cv2.imshow('DeepVision - Face Capture (SPACE: capture, ESC: cancel)', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space key to capture
                print("📸 Capturing face...")
                
                # Convert BGR to RGB for face detection
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                boxes, probs = self.mtcnn.detect(rgb_frame)
                
                if boxes is not None and len(boxes) > 0:
                    # Check face detection confidence
                    max_prob = max(probs) if probs is not None else 0
                    print(f"🎯 Face detection confidence: {max_prob:.3f}")
                    
                    if max_prob > 0.90:  # High confidence threshold
                        # Get face embedding
                        face_tensor = self.mtcnn(rgb_frame)
                        
                        if face_tensor is not None:
                            face_tensor = face_tensor.unsqueeze(0).to(self.device)
                            embedding = self.resnet(face_tensor).detach().cpu().numpy()
                            
                            # Save to database
                            self.face_database[person_name] = embedding[0]
                            
                            # Save image
                            image_path = self.images_dir / f"{person_name}.jpg"
                            cv2.imwrite(str(image_path), frame)
                            
                            print(f"✅ Face registered successfully for {person_name}")
                            print(f"💾 Image saved: {image_path}")
                            face_captured = True
                            break
                        else:
                            print("❌ Could not extract face features. Try again.")
                    else:
                        print(f"⚠️ Low face detection confidence ({max_prob:.3f}). Please:")
                        print("   • Ensure good lighting")
                        print("   • Face the camera directly") 
                        print("   • Move closer to camera")
                else:
                    print("❌ No face detected. Please:")
                    print("   • Position face in center of frame")
                    print("   • Ensure adequate lighting")
                    print("   • Try again")
                    
            elif key == 27:  # ESC key to cancel
                print("❌ Face capture cancelled")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if face_captured:
            self.save_database()
            
        return face_captured

    def recognize_faces(self):
        """Real-time face recognition from camera."""
        if not self.validate_camera():
            return
            
        if not self.face_database:
            print("❌ No faces in database. Please register faces first.")
            return
            
        print("🔍 Starting real-time face recognition")
        print("📋 Instructions:")
        print("   • Position faces in camera view")
        print("   • Recognition results will appear on screen")
        print("   • Press ESC to exit")
        
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error reading frame")
                break
                
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            boxes, probs = self.mtcnn.detect(rgb_frame)
            
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if prob > 0.90:  # High confidence threshold
                        # Extract face
                        face_tensor = self.mtcnn.extract(rgb_frame, [box], save_path=None)
                        
                        if face_tensor is not None and len(face_tensor) > 0:
                            face_tensor = face_tensor[0].unsqueeze(0).to(self.device)
                            embedding = self.resnet(face_tensor).detach().cpu().numpy()
                            
                            # Compare with database
                            min_distance = float('inf')
                            recognized_person = "Unknown"
                            
                            for person_name, stored_embedding in self.face_database.items():
                                distance = np.linalg.norm(embedding[0] - stored_embedding)
                                if distance < min_distance:
                                    min_distance = distance
                                    if distance < 0.6:  # Recognition threshold
                                        recognized_person = person_name
                            
                            # Draw bounding box and label
                            x1, y1, x2, y2 = [int(coord) for coord in box]
                            color = (0, 255, 0) if recognized_person != "Unknown" else (0, 0, 255)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            
                            # Add label
                            label = f"{recognized_person} ({min_distance:.2f})"
                            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                      0.5, color, 1)
            
            # Display frame
            cv2.imshow('DeepVision - Face Recognition (ESC to exit)', frame)
            
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Face recognition session ended")

    def view_images(self):
        """Display captured images."""
        image_files = list(self.images_dir.glob("*.jpg"))
        
        if not image_files:
            print("📁 No images found in database")
            return
            
        print(f"🖼️ Found {len(image_files)} images")
        
        # Display images in a grid
        num_images = len(image_files)
        cols = min(3, num_images)
        rows = (num_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, image_path in enumerate(image_files):
            if idx < len(axes):
                img = Image.open(image_path)
                axes[idx].imshow(img)
                axes[idx].set_title(f"{image_path.stem}", fontsize=12, fontweight='bold')
                axes[idx].axis('off')
        
        # Hide empty subplots
        for idx in range(num_images, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.suptitle('DeepVision - Registered Faces', fontsize=16, fontweight='bold', y=0.98)
        plt.show()

    def list_registered_people(self):
        """Display list of registered people."""
        if not self.face_database:
            print("📁 No people registered in database")
            return
            
        print("\n👥 Registered People:")
        print("=" * 30)
        for idx, person_name in enumerate(self.face_database.keys(), 1):
            print(f"{idx}. {person_name}")
        print("=" * 30)
        print(f"Total: {len(self.face_database)} people")

    def delete_person(self):
        """Delete a person from the database."""
        if not self.face_database:
            print("📁 No people to delete")
            return
            
        self.list_registered_people()
        
        try:
            person_name = input("\n🗑️ Enter name to delete (or 'cancel' to abort): ").strip()
            
            if person_name.lower() == 'cancel':
                print("❌ Deletion cancelled")
                return
                
            if person_name in self.face_database:
                # Remove from database
                del self.face_database[person_name]
                
                # Remove image file
                image_path = self.images_dir / f"{person_name}.jpg"
                if image_path.exists():
                    image_path.unlink()
                    
                self.save_database()
                print(f"✅ {person_name} deleted successfully")
            else:
                print(f"❌ {person_name} not found in database")
                
        except Exception as e:
            print(f"❌ Error during deletion: {e}")

    def main_menu(self):
        """Main menu interface."""
        print("\n" + "="*50)
        print("🎯 DEEPVISION FACE RECOGNITION SYSTEM")
        print("="*50)
        
        while True:
            print("\n🔧 Main Menu:")
            print("1. 📝 Register New Person")
            print("2. 🔍 Start Face Recognition")
            print("3. 🖼️ View Registered Images")
            print("4. 👥 List Registered People")
            print("5. 🗑️ Delete Person")
            print("6. 🚪 Exit")
            
            try:
                choice = input("\n✨ Enter your choice (1-6): ").strip()
                
                if choice == '1':
                    person_name = input("👤 Enter person's name: ").strip()
                    if person_name:
                        if person_name in self.face_database:
                            print(f"⚠️ {person_name} already exists. Please use a different name.")
                        else:
                            self.capture_face(person_name)
                    else:
                        print("❌ Please enter a valid name")
                        
                elif choice == '2':
                    self.recognize_faces()
                    
                elif choice == '3':
                    self.view_images()
                    
                elif choice == '4':
                    self.list_registered_people()
                    
                elif choice == '5':
                    self.delete_person()
                    
                elif choice == '6':
                    print("👋 Thank you for using DeepVision!")
                    print("💫 Goodbye!")
                    break
                    
                else:
                    print("❌ Invalid choice. Please enter 1-6")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                print("🔄 Returning to main menu...")

def main():
    """Main function to run the face recognition system."""
    try:
        # Create and run the face recognition system
        face_recognition_system = DeepVisionFaceRecognition()
        face_recognition_system.main_menu()
        
    except ImportError as e:
        print("❌ Missing required packages. Please install:")
        print("   pip install torch torchvision facenet-pytorch opencv-python pillow matplotlib")
        print(f"   Error: {e}")
    except Exception as e:
        print(f"❌ System error: {e}")
        print("💡 Please ensure camera is connected and accessible")

if __name__ == "__main__":
    main()
