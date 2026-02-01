import numpy as np
from beam_engine import calculate_diagrams

def test_engine():
    print("Testing Beam Engine...")
    
    # Test Case: Simply Supported Beam with Center Point Load
    # Length = 10, Load at 5, Mag = -10 (Down)
    # Reactions at 0 and 10 should be +5 each.
    
    L = 10.0
    point_loads = [
        {'position': 0, 'magnitude': 5},
        {'position': 5, 'magnitude': -10},
        {'position': 10, 'magnitude': 5}
    ]
    dist_loads = []
    
    x, shear, moment, key_points = calculate_diagrams(L, point_loads, dist_loads)
    
    # Check Equilibrium
    last_shear = shear[-1]
    print(f"Shear at end (should be 0 or close): {last_shear:.4f}")
    
    # Check Max Moment
    # M_max = P*L/4 = 10*10/4 = 25
    max_moment = np.max(moment)
    print(f"Max Moment (should be ~25): {max_moment:.4f}")
    
    # Check Shear Values
    # 0 to 5: V = +5
    # 5 to 10: V = -5
    mid_idx_left = int(len(shear) * 0.25)
    mid_idx_right = int(len(shear) * 0.75)
    
    print(f"Shear at x=2.5: {shear[mid_idx_left]:.2f}")
    print(f"Shear at x=7.5: {shear[mid_idx_right]:.2f}")

if __name__ == "__main__":
    test_engine()
