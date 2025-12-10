"""
Safety Calculator Module for Adaptive Braking Distance
Calculates safe braking distance based on current speed
"""

import numpy as np
from enum import Enum


class RiskLevel(Enum):
    """Risk level enumeration"""
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    DANGER = "DANGER"
    BRAKE_NOW = "BRAKE_NOW"


class SafetyCalculator:
    """
    Calculate safe braking distance and assess collision risk
    
    Vehicle specs:
    - Weight: 70kg (light vehicle)
    - Length: 2m
    - Width: 1.5m
    
    Road condition: Dry (μ = 0.7)
    """
    
    def __init__(self, 
                 vehicle_weight=70,
                 friction_coefficient=0.7,
                 reaction_time=0.7,
                 safety_margin=3.0,
                 gravity=9.8):
        """
        Initialize safety calculator
        
        Args:
            vehicle_weight: Vehicle weight in kg (default: 70kg)
            friction_coefficient: Road friction coefficient (default: 0.7 for dry road)
            reaction_time: Driver/system reaction time in seconds (default: 0.7s)
            safety_margin: Additional safety buffer in meters (default: 3m)
            gravity: Gravitational acceleration (default: 9.8 m/s²)
        """
        self.vehicle_weight = vehicle_weight
        self.friction_coeff = friction_coefficient
        self.reaction_time = reaction_time
        self.safety_margin = safety_margin
        self.gravity = gravity
        
        # Risk thresholds (in meters from safe distance)
        self.caution_threshold = 2.0  # Warning when within 2m of safe distance
        self.danger_threshold = 0.0   # Danger when at safe distance
        
    def calculate_braking_distance(self, speed_kmh):
        """
        Calculate pure braking distance (without reaction time)
        
        Formula: d = v² / (2 × μ × g)
        
        Args:
            speed_kmh: Speed in km/h
            
        Returns:
            Braking distance in meters
        """
        # Convert km/h to m/s
        speed_ms = speed_kmh / 3.6
        
        # Calculate braking distance
        # d = v² / (2 × μ × g)
        braking_distance = (speed_ms ** 2) / (2 * self.friction_coeff * self.gravity)
        
        return braking_distance
    
    def calculate_reaction_distance(self, speed_kmh):
        """
        Calculate distance traveled during reaction time
        
        Formula: d = v × t
        
        Args:
            speed_kmh: Speed in km/h
            
        Returns:
            Reaction distance in meters
        """
        # Convert km/h to m/s
        speed_ms = speed_kmh / 3.6
        
        # Calculate reaction distance
        reaction_distance = speed_ms * self.reaction_time
        
        return reaction_distance
    
    def calculate_safe_distance(self, speed_kmh):
        """
        Calculate total safe stopping distance
        
        Total = Braking Distance + Reaction Distance + Safety Margin
        
        Args:
            speed_kmh: Current speed in km/h
            
        Returns:
            Dictionary with distance breakdown
        """
        braking_dist = self.calculate_braking_distance(speed_kmh)
        reaction_dist = self.calculate_reaction_distance(speed_kmh)
        total_safe_dist = braking_dist + reaction_dist + self.safety_margin
        
        return {
            'braking_distance': braking_dist,
            'reaction_distance': reaction_dist,
            'safety_margin': self.safety_margin,
            'total_safe_distance': total_safe_dist,
            'speed_kmh': speed_kmh
        }
    
    def assess_risk(self, current_distance, speed_kmh):
        """
        Assess collision risk based on current distance and speed
        
        Args:
            current_distance: Distance to obstacle/undetected road in meters
            speed_kmh: Current speed in km/h
            
        Returns:
            Dictionary with risk assessment
        """
        safe_dist_info = self.calculate_safe_distance(speed_kmh)
        safe_distance = safe_dist_info['total_safe_distance']
        braking_only = safe_dist_info['braking_distance']
        
        # Calculate distance margin
        distance_margin = current_distance - safe_distance
        
        # Determine risk level
        if current_distance < braking_only:
            risk_level = RiskLevel.BRAKE_NOW
            risk_color = (0, 0, 255)  # Red
            risk_message = "🚨 BRAKE NOW!"
        elif current_distance < safe_distance:
            risk_level = RiskLevel.DANGER
            risk_color = (0, 69, 255)  # Orange-Red
            risk_message = "🔴 DANGER - SLOW DOWN"
        elif current_distance < safe_distance + self.caution_threshold:
            risk_level = RiskLevel.CAUTION
            risk_color = (0, 255, 255)  # Yellow
            risk_message = "🟡 CAUTION"
        else:
            risk_level = RiskLevel.SAFE
            risk_color = (0, 255, 0)  # Green
            risk_message = "🟢 SAFE"
        
        return {
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_message': risk_message,
            'current_distance': current_distance,
            'safe_distance': safe_distance,
            'distance_margin': distance_margin,
            'braking_distance': braking_only,
            'speed_kmh': speed_kmh
        }
    
    def get_recommended_speed(self, available_distance):
        """
        Calculate recommended maximum speed for given available distance
        
        Args:
            available_distance: Available distance in meters
            
        Returns:
            Recommended maximum speed in km/h
        """
        # Work backwards from safe distance formula
        # available_distance = braking + reaction + margin
        # available_distance - margin = braking + reaction
        
        effective_distance = max(0, available_distance - self.safety_margin)
        
        # Iteratively find speed that gives this distance
        # Start from 0 and increment
        for speed in range(0, 100):  # Test speeds from 0 to 100 km/h
            safe_dist_info = self.calculate_safe_distance(speed)
            required_dist = safe_dist_info['braking_distance'] + safe_dist_info['reaction_distance']
            
            if required_dist > effective_distance:
                return max(0, speed - 1)  # Return previous safe speed
        
        return 100  # Max speed if distance is very large
    
    def get_warning_zone(self, speed_kmh):
        """
        Get the zone distance where warning should be issued
        
        Args:
            speed_kmh: Current speed in km/h
            
        Returns:
            Warning zone distance in meters
        """
        safe_dist_info = self.calculate_safe_distance(speed_kmh)
        # Warning should be issued at safe distance + caution threshold
        return safe_dist_info['total_safe_distance'] + self.caution_threshold
    
    def format_distance_info(self, safe_dist_info):
        """
        Format distance information for display
        
        Args:
            safe_dist_info: Dictionary from calculate_safe_distance()
            
        Returns:
            Formatted string
        """
        return (
            f"Speed: {safe_dist_info['speed_kmh']:.1f} km/h\n"
            f"Braking: {safe_dist_info['braking_distance']:.1f}m\n"
            f"Reaction: {safe_dist_info['reaction_distance']:.1f}m\n"
            f"Margin: {safe_dist_info['safety_margin']:.1f}m\n"
            f"Total Safe: {safe_dist_info['total_safe_distance']:.1f}m"
        )


if __name__ == "__main__":
    # Test safety calculator
    calculator = SafetyCalculator()
    
    print("Safety Calculator Test")
    print("=" * 60)
    print(f"Vehicle Weight: {calculator.vehicle_weight}kg")
    print(f"Friction Coefficient: {calculator.friction_coeff} (dry road)")
    print(f"Reaction Time: {calculator.reaction_time}s")
    print(f"Safety Margin: {calculator.safety_margin}m")
    print()
    
    # Test different speeds
    test_speeds = [10, 15, 20, 30, 40, 50, 60]
    
    print("Safe Distance Calculations:")
    print("-" * 60)
    print(f"{'Speed':<10} {'Braking':<12} {'Reaction':<12} {'Total Safe':<12}")
    print("-" * 60)
    
    for speed in test_speeds:
        info = calculator.calculate_safe_distance(speed)
        print(f"{speed:<10} {info['braking_distance']:<12.2f} "
              f"{info['reaction_distance']:<12.2f} {info['total_safe_distance']:<12.2f}")
    
    print("\n" + "=" * 60)
    print("Risk Assessment Examples:")
    print("-" * 60)
    
    # Test risk assessment scenarios
    scenarios = [
        (15, 10, "15 km/h, 10m ahead"),
        (15, 5, "15 km/h, 5m ahead"),
        (30, 15, "30 km/h, 15m ahead"),
        (30, 8, "30 km/h, 8m ahead"),
        (45, 25, "45 km/h, 25m ahead"),
        (45, 15, "45 km/h, 15m ahead"),
    ]
    
    for speed, distance, description in scenarios:
        risk = calculator.assess_risk(distance, speed)
        print(f"\n{description}:")
        print(f"  Risk Level: {risk['risk_level'].value}")
        print(f"  Message: {risk['risk_message']}")
        print(f"  Safe Distance: {risk['safe_distance']:.1f}m")
        print(f"  Distance Margin: {risk['distance_margin']:.1f}m")
    
    print("\n" + "=" * 60)
    print("Recommended Speed for Available Distance:")
    print("-" * 60)
    
    test_distances = [5, 8, 10, 15, 20, 30]
    for dist in test_distances:
        recommended = calculator.get_recommended_speed(dist)
        print(f"Available: {dist}m -> Max Speed: {recommended} km/h")
