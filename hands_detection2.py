import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ChatGPT solution -- Will look through documentation to figure out whats happening beneath the hood

# ------------------------
# Setup MediaPipe HandLandmarker
# ------------------------
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)

# Drawing utils (Tasks API)
drawing_utils = mp.tasks.vision.drawing_utils
drawing_styles = mp.tasks.vision.drawing_styles
hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

# ------------------------
# Open webcam
# ------------------------
capture = cv2.VideoCapture(0)
capture.set(cv2.CAP_PROP_FRAME_WIDTH, 600)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 500)

while True:
    success, frame = capture.read()
    if not success:
        break

    # Flip for selfie view
    frame = cv2.flip(frame, 1)

    # Convert BGR → RGB and wrap as MediaPipe Image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Detect hands
    result = detector.detect(mp_image)

    # Draw landmarks if any
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            drawing_utils.draw_landmarks(
                frame,
                hand_landmarks,
                hand_connections,
                drawing_styles.get_default_hand_landmarks_style(),
                drawing_styles.get_default_hand_connections_style()
            )

    # Show frame
    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()