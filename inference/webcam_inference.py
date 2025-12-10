import cv2
import argparse
from ultralytics import YOLO
from utils.visualization import create_segmentation_overlay

def webcam_inference(model_path, camera_id=0, imgsz=640, conf=0.25):
    """Webcam-specific inference with optimizations"""
    
    print(f"📷 Starting webcam inference on camera {camera_id}")
    
    # Load model
    model = YOLO(model_path, task='segment')
    
    # Open webcam with optimized settings
    cap = cv2.VideoCapture(camera_id)
    
    # Optimize webcam settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
    

    if not cap.isOpened():
        print(f"❌ Could not open camera {camera_id}")
        return
    
    print("✅ Webcam opened successfully")
    print("   Press 'q' to quit")
    print("   Press 's' to save screenshot")
    print("   Press 'b' to toggle bounding boxes")
    
    show_boxes = False
    frame_count = 0
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to capture frame")
                break
            
            # Run inference (using smaller size for better FPS)
            results = model(frame, imgsz=imgsz, conf=conf, verbose=False)
            
            # Process results
            if len(results) > 0:
                overlay_frame = create_segmentation_overlay(frame, results[0], show_boxes=show_boxes)
                
                # Display info
                cv2.putText(overlay_frame, 'Road Segmentation - Webcam', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(overlay_frame, f'Boxes: {"ON" if show_boxes else "OFF"}', (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Road Segmentation - Webcam', overlay_frame)
            else:
                cv2.imshow('Road Segmentation - Webcam', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f'webcam_capture_{frame_count}.jpg', frame)
                print(f"💾 Screenshot saved: webcam_capture_{frame_count}.jpg")
            elif key == ord('b'):
                show_boxes = not show_boxes
                print(f"🔲 Bounding boxes: {'ON' if show_boxes else 'OFF'}")
            
            frame_count += 1
            
    except KeyboardInterrupt:
        print("\n🛑 Inference interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Webcam inference stopped")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Webcam inference for road segmentation')
    parser.add_argument('--model', type=str, required=True, help='Model path')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--imgsz', type=int, default=480, help='Inference size (smaller for better FPS)')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    
    args = parser.parse_args()
    webcam_inference(args.model, args.camera, args.imgsz, args.conf)