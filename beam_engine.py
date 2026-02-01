import numpy as np
import pandas as pd

def calculate_diagrams(length, point_loads, distributed_loads, num_points=1000):
    """
    Calculates Shear Force and Bending Moment arrays.
    
    Args:
        length (float): Total beam length.
        point_loads (list of dict): [{'position': x, 'magnitude': F}, ...] 
                                    (upward positive, downward negative)
        distributed_loads (list of dict): [{'start': x1, 'end': x2, 'magnitude': w}, ...]
                                          (magnitude is Force/Length, typically downward is negative)
        num_points (int): Discretization resolution. (default 2000 for better precision)
        
    Returns:
        x (np.array): Position array
        shear (np.array): Shear force array
        moment (np.array): Bending moment array
    """
    # Increase resolution for better peak finding
    x = np.linspace(0, length, num_points)
    dx = length / (num_points - 1)
    
    # Initialize Load Intensity Array (for distributed loads)
    w_x = np.zeros(num_points)
    
    for load in distributed_loads:
        mask = (x >= load['start']) & (x <= load['end'])
        w_x[mask] += load['magnitude']
        
    # Shear calculation
    # Shear V(x) is integral of load w(x) + sum of point loads up to x
    # We'll rely on the nature of point loads being discontinuities.
    
    shear = np.zeros(num_points)
    
    # Integrate distributed load to get contribution to shear
    # We use cumulative sum * dx. 
    # Technically V(x) = V(0) + integral(0 to x) w(t) dt + Sum(P)
    # We assume V(0-) = 0. If there is a reaction at 0, it should be in point_loads at 0.
    
    # Cumulative integral of distributed load
    shear_dist = np.cumsum(w_x) * dx
    
    shear = shear_dist.copy()
    
    # Add point loads
    for load in point_loads:
        # Find index where x >= load position
        # We add the load to all points AFTER the load application
        idx = np.searchsorted(x, load['position'], side='right')
        if idx < num_points:
            shear[idx:] += load['magnitude']
            
    # Bending Moment calculation
    # M(x) = M(0) + integral(0 to x) V(t) dt
    moment = np.cumsum(shear) * dx
    
    # --- Identify Key Points for Annotation & Plotting ---
    # 1. Start and End
    key_points = {0.0, length}
    
    # 2. Point Load Locations
    for pl in point_loads:
        key_points.add(pl['position'])
        
    # 3. Distributed Load Start/End
    for dl in distributed_loads:
        key_points.add(dl['start'])
        key_points.add(dl['end'])
        
    # 4. Zero Shear Crossings (where Moment is max/min)
    # detecting sign change
    sign_changes = np.where(np.diff(np.signbit(shear)))[0]
    for idx in sign_changes:
        # Interpolate x where shear is 0
        v1 = shear[idx]
        v2 = shear[idx+1]
        x1 = x[idx]
        x2 = x[idx+1]
        if v1 != v2: # Avoid division by zero
            x_zero = x1 - v1 * (x2 - x1) / (v2 - v1)
            # Only add if it's not super close to an existing point
            key_points.add(round(x_zero, 2))
            
    # Sort key points
    sorted_key_points = sorted(list(key_points))
    
    return x, shear, moment, sorted_key_points
    points = []
    
    # Peaks
    # Using simple comparison for now, or just taking significant changes
    # For SFD (step functions), peaks happen at load points.
    # For BMD, peaks happen where shear is zero.
    
    # Add Start and End
    points.append((x[0], y[0]))
    points.append((x[-1], y[-1]))
    
    # Zero crossings (Sign changes)
    sign_change_indices = np.where(np.diff(np.signbit(y)))[0]
    for idx in sign_change_indices:
        # Linear interpolation for zero crossing
        y1, y2 = y[idx], y[idx+1]
        x1, x2 = x[idx], x[idx+1]
        
        if y1 != y2:
            x_zero = x1 - y1 * (x2 - x1) / (y2 - y1)
            points.append((x_zero, 0))
            
    return points
