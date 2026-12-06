"""
Data Normalization Module
=========================
Handles wrist-centric normalization to ensure scale and translation invariance.
Also provides multi-hand feature vector concatenation.
"""
import numpy as np

def normalize_landmarks(landmarks_array):
    """
    Apply wrist-centric normalization.
    Centers landmarks at the wrist and scales by maximum distance.
    Input: (N, 3) array.
    """
    if landmarks_array.size == 0:
        return np.zeros(63)
        
    wrist = landmarks_array[0]
    
    # Translation invariance: relative to wrist
    centered = landmarks_array - wrist
    
    # Scale invariance: divide by max Euclidean distance
    distances = np.linalg.norm(centered, axis=1)
    max_dist = np.max(distances)
    
    if max_dist == 0:
        return centered.flatten() # All points at same spot
        
    normalized = centered / max_dist
    return normalized.flatten().astype(np.float32)


def extract_landmark_array(landmarks):
    """Convert MediaPipe landmark objects to a (21, 3) NumPy array."""
    coords = []
    # Tasks API returns a plain list; legacy has .landmark attribute
    items = getattr(landmarks, 'landmark', landmarks)
    for lm in items:
        coords.append([lm.x, lm.y, lm.z])
    return np.array(coords, dtype=np.float32)


def process_hands(hand_landmarks_list, handedness_list=None) -> np.ndarray:
    """
    Process up to MAX_HANDS and return a 126-D feature vector.
    Includes handedness correction (mirrors left hand to look like right hand).
    """
    from config import MAX_HANDS, FEATURE_VECTOR_SIZE
    
    all_features = []
    
    for i in range(min(len(hand_landmarks_list), MAX_HANDS)):
        hand = hand_landmarks_list[i]
        
        # Determine if we need to flip (Normalization domain is traditionally Right Hand)
        is_left = False
        if handedness_list and i < len(handedness_list):
            # category_name is 'Left' or 'Right'
            # Support both Tasks API and legacy
            try:
                label = handedness_list[i][0].category_name if isinstance(handedness_list[i], list) else handedness_list[i].category_name
            except (AttributeError, IndexError):
                label = "Right"
            if label == "Left":
                is_left = True
        
        # Convert landmarks to numpy
        landmarks_array = extract_landmark_array(hand)
        
        # --- TECHNICAL FIX: Handedness/Mirroring ---
        if is_left:
            # Mirror X-coordinates relative to the wrist (P0) 
            # to make it look like a Right hand to the classifier
            wrist_x = landmarks_array[0, 0]
            landmarks_array[:, 0] = wrist_x - (landmarks_array[:, 0] - wrist_x)
            
        all_features.append(normalize_landmarks(landmarks_array))
    
    # Concatenate
    if all_features:
        final_vector = np.concatenate(all_features)
    else:
        final_vector = np.array([], dtype=np.float32)
        
    # Pad with zeros to reach FEATURE_VECTOR_SIZE
    if final_vector.size < FEATURE_VECTOR_SIZE:
        padding = np.zeros(FEATURE_VECTOR_SIZE - final_vector.size, dtype=np.float32)
        final_vector = np.concatenate([final_vector, padding])
        
    return final_vector[:FEATURE_VECTOR_SIZE]
