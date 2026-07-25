import cv2
import sys
import numpy as np
from scipy.spatial import distance as dist
import time

mp_face_mesh = None
mp_hands = None
mp_drawing = None
mp_drawing_styles = None

# Attempt 1: Standard mp.solutions
try:
    import mediapipe as mp
    if hasattr(mp, 'solutions'):
        mp_face_mesh = mp.solutions.face_mesh
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
except Exception:
    pass

# Attempt 2: Explicit module import of mediapipe.solutions
if mp_face_mesh is None:
    try:
        import mediapipe.solutions.face_mesh as mp_face_mesh
        import mediapipe.solutions.hands as mp_hands
        import mediapipe.solutions.drawing_utils as mp_drawing
        import mediapipe.solutions.drawing_styles as mp_drawing_styles
    except Exception:
        pass

# Attempt 3: Import from mediapipe.python.solutions
if mp_face_mesh is None:
    try:
        from mediapipe.python.solutions import face_mesh as mp_face_mesh
        from mediapipe.python.solutions import hands as mp_hands
        from mediapipe.python.solutions import drawing_utils as mp_drawing
        from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
    except Exception:
        pass

if mp_face_mesh is None:
    print("\n[DEBUG] MediaPipe details:")
    try:
        import mediapipe as mp
        print(f"  mediapipe version: {getattr(mp, '__version__', 'unknown')}")
        print(f"  mediapipe attributes: {dir(mp)}")
    except Exception as e:
        print(f"  Could not import mediapipe: {e}")
    print("\nTo fix, run: pip install mediapipe==0.10.14\n")
    sys.exit(1)

# --- Landmark Indices for Eye Aspect Ratio (EAR) ---
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

def calculate_ear(eye_landmarks):
    # Vertical distance 1: P2 to P6 (index 1 to index 5)
    v1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    # Vertical distance 2: P3 to P5 (index 2 to index 4)
    v2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    # Horizontal distance: P1 to P4 (index 0 to index 3)
    h = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    if h == 0:
        return 0.0
    ear = (v1 + v2) / (2.0 * h)
    return ear

def main():
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    EAR_THRESHOLD = 0.23
    CONSEC_FRAMES = 1
    
    frame_counter = 0
    blink_counter = 0
    avg_ear = 0.0
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return
    print("Vision Detector Running... Press 'q' to quit.")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        face_results = face_mesh.process(rgb_frame)
        hand_results = hands.process(rgb_frame)
        face_status = "No Face"
        if face_results.multi_face_landmarks:
            face_status = "Face Detected"
            for face_landmarks in face_results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                left_eye_pts = np.array([
                    [face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h] 
                    for i in LEFT_EYE_INDICES
                ])
                right_eye_pts = np.array([
                    [face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h] 
                    for i in RIGHT_EYE_INDICES
                ])
                
                left_ear = calculate_ear(left_eye_pts)
                right_ear = calculate_ear(right_eye_pts)
                avg_ear = (left_ear + right_ear) / 2.0
                
                for pt in np.vstack((left_eye_pts, right_eye_pts)):
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)
                    
                if avg_ear < EAR_THRESHOLD:
                    frame_counter += 1
                else:
                    if frame_counter >= CONSEC_FRAMES:
                        blink_counter += 1
                    frame_counter = 0
                    
        # 2. Hand Detection
        hand_count = 0
        if hand_results.multi_hand_landmarks:
            hand_count = len(hand_results.multi_hand_landmarks)
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
        # 3. HUD Overlay
        cv2.rectangle(frame, (10, 10), (340, 190), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (340, 190), (0, 255, 255), 2)
        cv2.putText(frame, f"Status: {face_status}", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if face_status == "Face Detected" else (0, 0, 255), 2)
        cv2.putText(frame, f"Blink Count: {blink_counter}", (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0) if avg_ear >= EAR_THRESHOLD else (0, 0, 255), 2)
        cv2.putText(frame, f"Hands Detected: {hand_count}", (30, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("AddictionSense - Vision Module", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    hands.close()
if __name__ == "__main__":
    main()