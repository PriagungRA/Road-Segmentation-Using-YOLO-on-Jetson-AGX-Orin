"""
Camera Calibration Module for Speed Detection
Handles pixel-to-meter conversion based on camera parameters
"""

import numpy as np
import cv2


class CameraCalibration:
    """
    Camera calibration for perspective transformation and distance estimation
    
    Camera specs:
    - Height: 95cm (0.95m) from ground
    - Angle: 15° downward
    - Vehicle: 2m length, 1.5m width
    """
    
    def __init__(self, camera_height=0.95, camera_angle=15, frame_width=640, frame_height=480):
        """
        Initialize camera calibration
        
        Args:
            camera_height: Height of camera from ground in meters (default: 0.95m)
            camera_angle: Downward angle in degrees (default: 15°)
            frame_width: Video frame width in pixels
            frame_height: Video frame height in pixels
        """
        self.camera_height = camera_height
        self.camera_angle = np.radians(camera_angle)  # Convert to radians
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Reference points from zone system (y-coordinate in pixels -> distance in meters)
        # These are from the existing zone system in video_processor.py
        self.distance_references = {
            518.91: 0,    # 0m zone
            400.42: 2,    # 2m zone
            289.20: 4,    # 4m zone
            255.03: 6,    # 6m zone
            227.41: 8,    # 8m zone
            214.32: 10    # 10m zone
        }
        
        # Create interpolation function for pixel-to-meter conversion
        self._create_conversion_function()
        
    def _create_conversion_function(self):
        """Create interpolation function for pixel Y to distance conversion"""
        y_pixels = sorted(self.distance_references.keys(), reverse=True)
        distances = [self.distance_references[y] for y in y_pixels]
        
        # Create polynomial fit for smooth conversion
        # Using 2nd degree polynomial for better accuracy
        self.conversion_coeffs = np.polyfit(y_pixels, distances, 2)
        
    def pixel_to_distance(self, y_pixel):
        """
        Convert pixel Y-coordinate to real-world distance in meters
        
        Args:
            y_pixel: Y-coordinate in frame (0 = top, frame_height = bottom)
            
        Returns:
            Distance in meters from camera position
        """
        # Clamp y_pixel to valid range
        y_pixel = np.clip(y_pixel, 214.32, 518.91)
        
        # Use polynomial conversion
        distance = np.polyval(self.conversion_coeffs, y_pixel)
        
        # Ensure non-negative distance
        return max(0, distance)
    
    def pixels_to_meters(self, pixel_distance, y_position):
        """
        Convert pixel distance to meters based on Y position in frame
        
        Args:
            pixel_distance: Distance in pixels
            y_position: Y-coordinate where measurement is taken
            
        Returns:
            Distance in meters
        """
        # Get scale factor at this Y position
        # Objects farther away (smaller Y) have different pixel/meter ratio
        
        # Calculate distances at y_position and y_position + pixel_distance
        dist1 = self.pixel_to_distance(y_position)
        dist2 = self.pixel_to_distance(y_position + pixel_distance)
        
        # Return the difference
        return abs(dist2 - dist1)
    
    def get_scale_factor(self, y_position):
        """
        Get meters-per-pixel scale factor at given Y position
        
        Args:
            y_position: Y-coordinate in frame
            
        Returns:
            Scale factor (meters per pixel)
        """
        # Calculate scale by checking distance change over 10 pixels
        dist1 = self.pixel_to_distance(y_position)
        dist2 = self.pixel_to_distance(y_position + 10)
        
        scale = abs(dist2 - dist1) / 10.0
        return scale
    
    def get_horizon_line(self):
        """
        Get approximate horizon line Y-coordinate
        
        Returns:
            Y-coordinate of horizon in pixels
        """
        # Based on camera angle and height, estimate horizon
        # For 15° down angle from 0.95m height
        return int(self.frame_height * 0.3)  # Approximately 30% from top
    
    def get_roi_for_speed_detection(self):
        """
        Get Region of Interest for optical flow speed detection
        
        Returns:
            (x1, y1, x2, y2) coordinates of ROI
        """
        # Focus on center-bottom area where road is most visible
        # and perspective distortion is minimal
        
        x1 = int(self.frame_width * 0.3)   # 30% from left
        x2 = int(self.frame_width * 0.7)   # 70% from left
        y1 = int(self.frame_height * 0.5)  # 50% from top
        y2 = int(self.frame_height * 0.9)  # 90% from top
        
        return (x1, y1, x2, y2)
    
    def draw_calibration_info(self, frame):
        """
        Draw calibration information on frame for debugging
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with calibration info drawn
        """
        overlay = frame.copy()
        
        # Draw distance reference lines
        for y_pixel, distance in self.distance_references.items():
            y = int(y_pixel)
            cv2.line(overlay, (0, y), (self.frame_width, y), (0, 255, 255), 1)
            cv2.putText(overlay, f"{distance}m", (10, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Draw ROI for speed detection
        roi = self.get_roi_for_speed_detection()
        cv2.rectangle(overlay, (roi[0], roi[1]), (roi[2], roi[3]), 
                     (255, 0, 255), 2)
        cv2.putText(overlay, "Speed Detection ROI", (roi[0], roi[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        # Blend with original
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        return frame


if __name__ == "__main__":
    # Test calibration
    calib = CameraCalibration(frame_width=640, frame_height=480)
    
    print("Camera Calibration Test")
    print("=" * 50)
    print(f"Camera Height: {calib.camera_height}m")
    print(f"Camera Angle: {np.degrees(calib.camera_angle)}°")
    print("\nDistance Conversion Test:")
    print("-" * 50)
    
    for y_pixel, expected_dist in calib.distance_references.items():
        calculated_dist = calib.pixel_to_distance(y_pixel)
        print(f"Y={y_pixel:.1f}px -> {calculated_dist:.2f}m (expected: {expected_dist}m)")
    
    print("\nScale Factor Test:")
    print("-" * 50)
    test_y_positions = [518, 400, 289, 255, 227, 214]
    for y in test_y_positions:
        scale = calib.get_scale_factor(y)
        print(f"Y={y}px -> Scale: {scale:.4f} m/px")
    
    print("\nROI for Speed Detection:")
    print("-" * 50)
    roi = calib.get_roi_for_speed_detection()
    print(f"ROI: x1={roi[0]}, y1={roi[1]}, x2={roi[2]}, y2={roi[3]}")
