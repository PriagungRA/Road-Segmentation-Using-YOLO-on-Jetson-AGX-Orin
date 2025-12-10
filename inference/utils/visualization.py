import cv2
import numpy as np
import sys
import os

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, current_dir)

from utils.safety_calculator import RiskLevel

# Color palette for 10 classes
CLASS_COLORS = [
    (255, 0, 0),    # BUS - Red
    (0, 255, 0),    # car - Green
    (0, 0, 255),    # cone - Blue
    (255, 255, 0),  # jalan - Cyan
    (255, 0, 255),  # mobil - Magenta
    (0, 255, 255),  # motor - Yellow
    (128, 0, 128),  # orang - Purple
    (255, 165, 0),  # sepedah - Orange
    (0, 128, 128),  # tepi jalan kanan - Teal
    (128, 128, 0),  # tepi jalan kiri - Olive
]

# Class names from your data.yaml
CLASS_NAMES = ['BUS', 'car', 'cone', 'jalan', 'mobil', 'motor', 'orang', 'sepedah', 'tepi jalan kanan', 'tepi jalan kiri']

def create_segmentation_overlay(image, results, alpha=0.3, show_boxes=False):
    """
    Create segmentation mask overlay on image for road segmentation
    """
    overlay = image.copy()
    
    if results.masks is not None:
        masks = results.masks.data.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy() if results.boxes is not None else []
        
        # Create colored mask for each detection
        for i, mask in enumerate(masks):
            class_id = int(class_ids[i]) if i < len(class_ids) else 0
            color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
            
            # Create colored mask
            mask_colored = np.zeros_like(image)
            mask_colored[mask > 0] = color
            
            # Blend with original image
            overlay = cv2.addWeighted(overlay, 1 - alpha, mask_colored, alpha, 0)
    
    # Draw bounding boxes if requested
    if show_boxes and results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            class_id = int(box.cls[0])
            
            color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
            label = f"{CLASS_NAMES[class_id]}: {conf:.2f}"
            
            # Draw rectangle
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(overlay, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(overlay, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return overlay

def create_legend(image_width=300, image_height=400):
    """Create legend image showing class colors"""
    legend = np.ones((image_height, image_width, 3), dtype=np.uint8) * 50
    
    y_offset = 30
    for i, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        # Draw color box
        cv2.rectangle(legend, (20, y_offset), (50, y_offset + 20), color, -1)
        cv2.rectangle(legend, (20, y_offset), (50, y_offset + 20), (255, 255, 255), 1)
        
        # Draw class name
        cv2.putText(legend, class_name, (60, y_offset + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_offset += 35
    
    cv2.putText(legend, "ROAD SEGMENTATION", (20, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(legend, "CLASS LEGEND", (20, 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    return legend


def draw_speed_dashboard(frame, speed_info, safe_dist_info, risk_assessment, position='top-left'):
    """
    Draw speed and safety information dashboard on frame
    
    Args:
        frame: Input frame
        speed_info: Dictionary from SpeedDetector.calculate_speed()
        safe_dist_info: Dictionary from SafetyCalculator.calculate_safe_distance()
        risk_assessment: Dictionary from SafetyCalculator.assess_risk()
        position: Dashboard position ('top-left', 'top-right', 'bottom-left', 'bottom-right')
        
    Returns:
        Frame with dashboard drawn
    """
    height, width = frame.shape[:2]
    
    # Dashboard dimensions
    dash_width = 320
    dash_height = 200
    padding = 15
    
    # Calculate position
    if position == 'top-left':
        x, y = padding, padding
    elif position == 'top-right':
        x, y = width - dash_width - padding, padding
    elif position == 'bottom-left':
        x, y = padding, height - dash_height - padding
    else:  # bottom-right
        x, y = width - dash_width - padding, height - dash_height - padding
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + dash_width, y + dash_height), 
                 (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Draw border
    border_color = risk_assessment['risk_color']
    cv2.rectangle(frame, (x, y), (x + dash_width, y + dash_height), 
                 border_color, 3)
    
    # Draw content
    text_x = x + 15
    text_y = y + 30
    line_height = 28
    
    # Title
    cv2.putText(frame, "SPEED & SAFETY MONITOR", (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    text_y += line_height + 5
    
    # Speed
    speed_kmh = speed_info['speed_kmh']
    speed_color = (0, 255, 0) if speed_kmh < 30 else (0, 255, 255) if speed_kmh < 50 else (0, 0, 255)
    cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, speed_color, 2)
    text_y += line_height
    
    # Safe distance
    safe_dist = safe_dist_info['total_safe_distance']
    cv2.putText(frame, f"Safe Dist: {safe_dist:.1f} m", (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    text_y += line_height
    
    # Braking distance
    brake_dist = safe_dist_info['braking_distance']
    cv2.putText(frame, f"Brake Dist: {brake_dist:.1f} m", (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    text_y += line_height - 5
    
    # Current distance to obstacle
    if risk_assessment is not None:
        curr_dist = risk_assessment['current_distance']
        cv2.putText(frame, f"Current Dist: {curr_dist:.1f} m", (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        text_y += line_height
        
        # Distance margin
        margin = risk_assessment['distance_margin']
        margin_color = (0, 255, 0) if margin > 0 else (0, 0, 255)
        margin_text = f"Margin: {abs(margin):.1f} m"
        if margin < 0:
            margin_text = f"Margin: -{abs(margin):.1f} m"
        cv2.putText(frame, margin_text, (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, margin_color, 1)
        text_y += line_height + 5
    
    # Status
    status_text = risk_assessment['risk_message'] if risk_assessment else "🟢 SAFE"
    cv2.putText(frame, status_text, (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, border_color, 2)
    
    # Confidence indicator
    if 'confidence' in speed_info:
        conf = speed_info['confidence']
        conf_width = int(280 * conf)
        cv2.rectangle(frame, (text_x, y + dash_height - 25), 
                     (text_x + conf_width, y + dash_height - 15),
                     (0, 255, 0), -1)
        cv2.putText(frame, f"Confidence: {conf*100:.0f}%", (text_x, y + dash_height - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    return frame


def draw_safety_warning(frame, risk_assessment, position='center'):
    """
    Draw large safety warning overlay when in danger
    
    Args:
        frame: Input frame
        risk_assessment: Dictionary from SafetyCalculator.assess_risk()
        position: Warning position ('center', 'top', 'bottom')
        
    Returns:
        Frame with warning drawn
    """
    if risk_assessment is None:
        return frame
    
    risk_level = risk_assessment['risk_level']
    
    # Only show warning for DANGER and BRAKE_NOW
    if risk_level not in [RiskLevel.DANGER, RiskLevel.BRAKE_NOW]:
        return frame
    
    height, width = frame.shape[:2]
    
    # Create pulsing effect (can be enhanced with frame counter)
    alpha = 0.6 if risk_level == RiskLevel.BRAKE_NOW else 0.4
    
    # Warning box dimensions
    warn_height = 100
    
    if position == 'center':
        y_start = (height - warn_height) // 2
    elif position == 'top':
        y_start = 50
    else:  # bottom
        y_start = height - warn_height - 50
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_start), (width, y_start + warn_height),
                 risk_assessment['risk_color'], -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Draw warning text
    warning_text = risk_assessment['risk_message']
    
    # Calculate text size for centering
    font_scale = 1.5 if risk_level == RiskLevel.BRAKE_NOW else 1.2
    thickness = 3 if risk_level == RiskLevel.BRAKE_NOW else 2
    text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                font_scale, thickness)[0]
    
    text_x = (width - text_size[0]) // 2
    text_y = y_start + (warn_height + text_size[1]) // 2
    
    # Draw text with outline
    cv2.putText(frame, warning_text, (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, warning_text, (text_x, text_y),
               cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    
    return frame


def draw_braking_zone_visualization(frame, camera_calib, safe_dist_info, current_distance=None):
    """
    Draw visual representation of braking zones on the road
    
    Args:
        frame: Input frame
        camera_calib: CameraCalibration instance
        safe_dist_info: Dictionary from SafetyCalculator.calculate_safe_distance()
        current_distance: Current distance to obstacle (optional)
        
    Returns:
        Frame with braking zones drawn
    """
    height, width = frame.shape[:2]
    
    # Get distances
    braking_dist = safe_dist_info['braking_distance']
    safe_dist = safe_dist_info['total_safe_distance']
    
    # Convert distances to Y-coordinates (approximate)
    # Using inverse of pixel_to_distance
    def distance_to_y(distance):
        # Find Y coordinate for given distance
        # This is approximate - iterating to find closest match
        for y in range(height):
            if camera_calib.pixel_to_distance(y) >= distance:
                return y
        return height
    
    # Get Y coordinates for zones
    y_brake = distance_to_y(braking_dist)
    y_safe = distance_to_y(safe_dist)
    
    # Draw zones
    overlay = frame.copy()
    
    # Danger zone (0 to braking distance) - Red
    if y_brake < height:
        cv2.rectangle(overlay, (0, y_brake), (width, height), (0, 0, 255), -1)
    
    # Caution zone (braking to safe distance) - Yellow
    if y_safe < y_brake:
        cv2.rectangle(overlay, (0, y_safe), (width, y_brake), (0, 255, 255), -1)
    
    # Blend with original
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    
    # Draw zone lines
    if y_brake < height:
        cv2.line(frame, (0, y_brake), (width, y_brake), (0, 0, 255), 2)
        cv2.putText(frame, f"Brake: {braking_dist:.1f}m", (10, y_brake - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    if y_safe < height:
        cv2.line(frame, (0, y_safe), (width, y_safe), (0, 255, 255), 2)
        cv2.putText(frame, f"Safe: {safe_dist:.1f}m", (10, y_safe - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    # Draw current distance marker if provided
    if current_distance is not None:
        y_current = distance_to_y(current_distance)
        if y_current < height:
            cv2.line(frame, (0, y_current), (width, y_current), (255, 255, 255), 3)
            cv2.putText(frame, f"Current: {current_distance:.1f}m", 
                       (width - 200, y_current - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame


def draw_speed_history_graph(frame, speed_history, position='bottom-right', max_speed=80):
    """
    Draw speed history graph
    
    Args:
        frame: Input frame
        speed_history: List or deque of speed values
        position: Graph position
        max_speed: Maximum speed for Y-axis scaling
        
    Returns:
        Frame with graph drawn
    """
    if len(speed_history) < 2:
        return frame
    
    height, width = frame.shape[:2]
    
    # Graph dimensions
    graph_width = 250
    graph_height = 100
    padding = 15
    
    # Calculate position
    if position == 'bottom-right':
        x, y = width - graph_width - padding, height - graph_height - padding
    elif position == 'bottom-left':
        x, y = padding, height - graph_height - padding
    elif position == 'top-right':
        x, y = width - graph_width - padding, padding
    else:  # top-left
        x, y = padding, padding
    
    # Create semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + graph_width, y + graph_height),
                 (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Draw border
    cv2.rectangle(frame, (x, y), (x + graph_width, y + graph_height),
                 (255, 255, 255), 2)
    
    # Draw graph
    speeds = list(speed_history)
    num_points = len(speeds)
    
    if num_points > 1:
        # Calculate points
        x_step = graph_width / (num_points - 1)
        
        for i in range(num_points - 1):
            # Scale speed to graph height
            y1 = y + graph_height - int((speeds[i] / max_speed) * graph_height)
            y2 = y + graph_height - int((speeds[i + 1] / max_speed) * graph_height)
            
            x1 = x + int(i * x_step)
            x2 = x + int((i + 1) * x_step)
            
            # Clamp Y values
            y1 = max(y, min(y + graph_height, y1))
            y2 = max(y, min(y + graph_height, y2))
            
            # Color based on speed
            if speeds[i + 1] < 30:
                color = (0, 255, 0)  # Green
            elif speeds[i + 1] < 50:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 0, 255)  # Red
            
            cv2.line(frame, (x1, y1), (x2, y2), color, 2)
    
    # Draw title
    cv2.putText(frame, "Speed History", (x + 5, y + 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return frame
