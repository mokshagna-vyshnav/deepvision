"""
DeepVision - Object Detection System
====================================

Real-time object detection system using YOLOv5 with voice announcements.
Detects objects in the camera feed and provides audio feedback for accessibility.

Features:
- Real-time object detection using YOLOv5
- Voice announcements using gTTS (Google Text-to-Speech)
- Live camera feed with bounding box visualization
- Supports 80+ object classes from COCO dataset
- Accessibility-focused design
- Confidence threshold filtering

Requirements:
- torch
- cv2 (opencv-python)
- gtts
- numpy
- matplotlib

Usage:
    python object_detection.py
"""

import torch
import cv2
import numpy as np
from gtts import gTTS
import os
import time
import tempfile
import threading
from pathlib import Path

class DeepVisionObjectDetection:
    def __init__(self):
        """Initialize the object detection system."""
        print("🎯 Initializing DeepVision Object Detection System...")
        
        # Configuration
        self.confidence_threshold = 0.5
        self.announcement_cooldown = 3.0  # Seconds between announcements
        self.max_detected_objects = 5  # Maximum objects to remember
        
        # Initialize YOLOv5 model
        print("📦 Loading YOLOv5 model...")
        try:
            self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
            print("✅ YOLOv5 model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading YOLOv5 model: {e}")
            raise
        
        # Track detected objects to avoid repeated announcements
        self.detected_objects = []
        self.last_announcement_time = {}
        
        # Audio settings
        self.language = 'en'
        self.speech_speed = False  # Normal speed
        
        # Create temp directory for audio files
        self.temp_dir = Path(tempfile.gettempdir()) / "deepvision_audio"
        self.temp_dir.mkdir(exist_ok=True)
        
        print("🔊 Text-to-speech system initialized")
        print("✅ DeepVision Object Detection System ready!")

    def validate_camera(self):
        """Check if camera is available."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not access camera. Please check:")
            print("   • Camera is connected")
            print("   • No other applications are using the camera")
            print("   • Camera permissions are granted")
            cap.release()
            return False
        cap.release()
        return True

    def speak_text(self, text):
        """Convert text to speech and play it."""
        try:
            # Create gTTS object
            tts = gTTS(text=text, lang=self.language, slow=self.speech_speed)
            
            # Save to temporary file
            audio_file = self.temp_dir / f"detection_{int(time.time())}.mp3"
            tts.save(str(audio_file))
            
            # Play audio (platform-specific)
            if os.name == 'nt':  # Windows
                os.system(f'start "" "{audio_file}"')
            elif os.name == 'posix':  # macOS/Linux
                os.system(f'open "{audio_file}" 2>/dev/null || xdg-open "{audio_file}" 2>/dev/null')
            
            # Clean up old audio files
            self.cleanup_audio_files()
            
        except Exception as e:
            print(f"⚠️ Error with text-to-speech: {e}")

    def cleanup_audio_files(self):
        """Remove old audio files to prevent storage buildup."""
        try:
            audio_files = list(self.temp_dir.glob("detection_*.mp3"))
            # Keep only the 5 most recent files
            if len(audio_files) > 5:
                audio_files.sort(key=lambda x: x.stat().st_mtime)
                for old_file in audio_files[:-5]:
                    old_file.unlink()
        except Exception as e:
            print(f"⚠️ Error cleaning up audio files: {e}")

    def should_announce(self, object_name):
        """Check if we should announce this object detection."""
        current_time = time.time()
        
        # Check if enough time has passed since last announcement
        if object_name in self.last_announcement_time:
            time_since_last = current_time - self.last_announcement_time[object_name]
            if time_since_last < self.announcement_cooldown:
                return False
        
        return True

    def announce_detection(self, object_name):
        """Announce detected object with voice."""
        if self.should_announce(object_name):
            announcement = f"I detect a {object_name}"
            print(f"🔊 {announcement}")
            
            # Speak in separate thread to avoid blocking
            speech_thread = threading.Thread(target=self.speak_text, args=(announcement,))
            speech_thread.daemon = True
            speech_thread.start()
            
            # Update tracking
            self.last_announcement_time[object_name] = time.time()
            
            # Update detected objects list
            if object_name not in self.detected_objects:
                self.detected_objects.append(object_name)
                
                # Keep list size manageable
                if len(self.detected_objects) > self.max_detected_objects:
                    self.detected_objects.pop(0)

    def run_detection(self):
        """Run real-time object detection with voice announcements."""
        if not self.validate_camera():
            return
        
        print("🚀 Starting real-time object detection...")
        print("📋 Instructions:")
        print("   • Point camera at objects to detect them")
        print("   • Voice announcements will play for detected objects")
        print("   • Press 'q' to quit")
        print("   • Press 's' to toggle silence mode")
        print("   • Press 'r' to reset detected objects list")
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # State variables
        silent_mode = False
        frame_count = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error reading frame from camera")
                    break
                
                frame_count += 1
                
                # Run detection (process every frame for smooth video, but announce less frequently)
                results = self.model(frame)
                
                # Process detections
                for detection in results.pred[0]:
                    x1, y1, x2, y2, confidence, class_id = detection.tolist()
                    
                    if confidence > self.confidence_threshold:
                        object_name = self.model.names[int(class_id)]
                        
                        # Announce detection if not in silent mode
                        if not silent_mode:
                            self.announce_detection(object_name)
                        
                        # Add detection info to frame
                        label = f"{object_name}: {confidence:.2f}"
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(frame, label, (int(x1), int(y1)-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Add status information to frame
                status_text = f"Objects: {len(self.detected_objects)} | Silent: {silent_mode}"
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Add instructions
                cv2.putText(frame, "Press 'q' to quit, 's' for silent, 'r' to reset", 
                           (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('DeepVision - Object Detection', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("👋 Exiting object detection...")
                    break
                elif key == ord('s'):
                    silent_mode = not silent_mode
                    status = "enabled" if silent_mode else "disabled"
                    print(f"🔇 Silent mode {status}")
                elif key == ord('r'):
                    self.detected_objects.clear()
                    self.last_announcement_time.clear()
                    print("🔄 Detected objects list reset")
                    
        except KeyboardInterrupt:
            print("\n👋 Object detection interrupted by user")
        except Exception as e:
            print(f"❌ Error during detection: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("📹 Camera released")

    def list_detected_objects(self):
        """Display currently detected objects."""
        if not self.detected_objects:
            print("📁 No objects detected yet")
            return
        
        print("\n🎯 Recently Detected Objects:")
        print("=" * 30)
        for idx, obj in enumerate(self.detected_objects, 1):
            print(f"{idx}. {obj}")
        print("=" * 30)

    def test_voice_system(self):
        """Test the text-to-speech system."""
        print("🔊 Testing voice system...")
        test_message = "DeepVision object detection system is working correctly"
        print(f"📢 Playing: {test_message}")
        self.speak_text(test_message)

    def configure_settings(self):
        """Configure detection settings."""
        print("\n⚙️ Configuration Settings:")
        print(f"1. Confidence Threshold: {self.confidence_threshold}")
        print(f"2. Announcement Cooldown: {self.announcement_cooldown}s")
        print(f"3. Max Detected Objects: {self.max_detected_objects}")
        print(f"4. Language: {self.language}")
        print(f"5. Speech Speed: {'Slow' if self.speech_speed else 'Normal'}")
        
        try:
            choice = input("\n🔧 Enter setting number to change (or Enter to continue): ").strip()
            
            if choice == '1':
                new_threshold = float(input(f"Enter new confidence threshold (0.1-0.9, current: {self.confidence_threshold}): "))
                if 0.1 <= new_threshold <= 0.9:
                    self.confidence_threshold = new_threshold
                    print(f"✅ Confidence threshold set to {new_threshold}")
                else:
                    print("❌ Invalid threshold. Must be between 0.1 and 0.9")
                    
            elif choice == '2':
                new_cooldown = float(input(f"Enter new announcement cooldown in seconds (1-10, current: {self.announcement_cooldown}): "))
                if 1 <= new_cooldown <= 10:
                    self.announcement_cooldown = new_cooldown
                    print(f"✅ Announcement cooldown set to {new_cooldown}s")
                else:
                    print("❌ Invalid cooldown. Must be between 1 and 10 seconds")
                    
            elif choice == '3':
                new_max = int(input(f"Enter max detected objects (3-10, current: {self.max_detected_objects}): "))
                if 3 <= new_max <= 10:
                    self.max_detected_objects = new_max
                    print(f"✅ Max detected objects set to {new_max}")
                else:
                    print("❌ Invalid number. Must be between 3 and 10")
                    
            elif choice == '5':
                self.speech_speed = not self.speech_speed
                speed = "slow" if self.speech_speed else "normal"
                print(f"✅ Speech speed set to {speed}")
                
        except ValueError:
            print("❌ Invalid input")
        except Exception as e:
            print(f"❌ Error updating settings: {e}")

    def main_menu(self):
        """Main menu interface."""
        print("\n" + "="*50)
        print("🎯 DEEPVISION OBJECT DETECTION SYSTEM")
        print("="*50)
        
        while True:
            print("\n🔧 Main Menu:")
            print("1. 🚀 Start Object Detection")
            print("2. 🎯 List Detected Objects")
            print("3. 🔊 Test Voice System")
            print("4. ⚙️ Configure Settings")
            print("5. 📋 Show Help")
            print("6. 🚪 Exit")
            
            try:
                choice = input("\n✨ Enter your choice (1-6): ").strip()
                
                if choice == '1':
                    self.run_detection()
                    
                elif choice == '2':
                    self.list_detected_objects()
                    
                elif choice == '3':
                    self.test_voice_system()
                    
                elif choice == '4':
                    self.configure_settings()
                    
                elif choice == '5':
                    self.show_help()
                    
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

    def show_help(self):
        """Display help information."""
        print("\n" + "="*50)
        print("📋 DEEPVISION OBJECT DETECTION - HELP")
        print("="*50)
        
        print("\n🎯 About:")
        print("This system uses YOLOv5 AI to detect objects in real-time through your camera.")
        print("It provides voice announcements to help visually impaired users understand their environment.")
        
        print("\n🔧 Controls during detection:")
        print("• Press 'q' - Quit detection")
        print("• Press 's' - Toggle silent mode (disable voice)")
        print("• Press 'r' - Reset detected objects list")
        
        print("\n📊 Features:")
        print("• Detects 80+ object types (people, furniture, vehicles, etc.)")
        print("• Voice announcements with cooldown to prevent spam")
        print("• Visual bounding boxes around detected objects")
        print("• Confidence threshold filtering")
        print("• Real-time performance")
        
        print("\n🛠️ Troubleshooting:")
        print("• Camera not working: Check camera connections and permissions")
        print("• No voice: Check speakers/headphones and volume")
        print("• Slow performance: Lower detection confidence threshold")
        print("• Too many announcements: Increase announcement cooldown")

def main():
    """Main function to run the object detection system."""
    try:
        # Create and run the object detection system
        detection_system = DeepVisionObjectDetection()
        detection_system.main_menu()
        
    except ImportError as e:
        print("❌ Missing required packages. Please install:")
        print("   pip install torch torchvision opencv-python gtts")
        print(f"   Error: {e}")
    except Exception as e:
        print(f"❌ System error: {e}")
        print("💡 Please ensure camera is connected and accessible")

if __name__ == "__main__":
    main()
