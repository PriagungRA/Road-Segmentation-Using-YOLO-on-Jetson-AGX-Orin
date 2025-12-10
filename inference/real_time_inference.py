import cv2
import argparse
from ultralytics import YOLO
import numpy as np
from utils.visualization import create_segmentation_overlay

def main():
    parser = argparse.ArgumentParser(description='Real-time Road Segmentation Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (.pt or .engine file)')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source (0 for webcam, or video file path)')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Inference image size')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--show-boxes', action='store_true',
                       help='Show bounding boxes')
    
    args = parser.parse_args()
    
    # Load model
    print(f"🚀 Loading model: {args.model}")
    model = YOLO(args.model, task='segment')
    
    # Open video source
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print("❌ Error: Could not open video source")
        return
    
    print("🎥 Starting real-time inference...")
    print("   Press 'q' to quit")
    print("   Press 's' to save current frame")
    print("   Press 'b' to toggle bounding boxes")
    
    show_boxes = args.show_boxes
    frame_count = 0
    start_time = cv2.getTickCount()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Run inference
        results = model(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)
        
        # Process results
        if len(results) > 0:
            # Create segmentation overlay
            overlay_frame = create_segmentation_overlay(frame, results[0], show_boxes=show_boxes)
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % 30 == 0:
                end_time = cv2.getTickCount()
                fps = 30 / ((end_time - start_time) / cv2.getTickFrequency())
                start_time = end_time
            
            cv2.putText(overlay_frame, f'FPS: {fps:.1f}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(overlay_frame, f'Boxes: {"ON" if show_boxes else "OFF"}', (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.imshow('Road Segmentation - Real Time', overlay_frame)
        else:
            cv2.imshow('Road Segmentation - Real Time', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save frame
            cv2.imwrite(f'saved_frame_{frame_count}.jpg', frame)
            print(f"💾 Frame saved as 'saved_frame_{frame_count}.jpg'")
        elif key == ord('b'):
            show_boxes = not show_boxes
            print(f"🔲 Bounding boxes: {'ON' if show_boxes else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Inference stopped")

if __name__ == "__main__":
    main()