import cv2
import mediapipe as mp
import math
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

# --------------------------------
# MediaPipe configuration
# --------------------------------

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")

options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)


# --------------------------------
# Start camera
# --------------------------------

camera = cv2.VideoCapture(0)
screen_width, screen_height = pyautogui.size()

smooth_x = 0
smooth_y = 0
last_zoom = 50
previous_gesture = "NONE"
current_gesture = "NONE"
was_pinching = False


def handle_gesture(gesture):
    if gesture == "PINCH":
        print("Pinch detected!")
        # pyautogui.press("q")
        pyautogui.hotkey("ctrl","winright","right")

    elif gesture == "OPEN":
        print("Hand opened!")
        pyautogui.hotkey("ctrl","winright","left")

    elif gesture == "FIST":
        print("Music: Play/Pause")
        pyautogui.press("playpause")


def is_fist(hand):
    fingers = [(8, 6), (12, 10), (16, 14), (20, 18)]

    curled = 0

    for tip, middle in fingers:

        if hand[tip].y > hand[middle].y:
            curled += 1

    return curled >= 3


# --------------------------------
# Start hand detector
# --------------------------------

with vision.HandLandmarker.create_from_options(options) as detector:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not access camera")
            break
        frame = cv2.flip(frame, 1)
        # OpenCV gives us BGR.
        # MediaPipe expects RGB.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert OpenCV image to MediaPipe Image.
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hands.
        detection_result = detector.detect(mp_image)

        # --------------------------------
        # Inspect detected hands
        # --------------------------------

        if not detection_result.hand_landmarks:
            current_gesture = "NONE"

            if current_gesture != previous_gesture:
                print(f"Gesture changed: {previous_gesture} -> {current_gesture}")
                previous_gesture = current_gesture

            was_pinching = False

        else:
            height, width, _ = frame.shape

            for hand in detection_result.hand_landmarks:

                points = []
                thumb = hand[4]
                index = hand[8]

                dx = thumb.x - index.x
                dy = thumb.y - index.y
                min_distance = 0.04
                max_distance = 0.22
                bar_x = 30
                bar_y = 100
                bar_width = 300
                bar_height = 25

                thumb_x = int(thumb.x * width)
                thumb_y = int(thumb.y * height)
                index_x = int(index.x * width)
                index_y = int(index.y * height)
                target_x = index.x * screen_width
                target_y = index.y * screen_height
                smooth_x = smooth_x * 0.8 + target_x * 0.2
                smooth_y = smooth_y * 0.8 + target_y * 0.2

                distance = math.sqrt(dx**2 + dy**2)

                if is_fist(hand):

                    current_gesture = "FIST"
                elif distance < 0.06:
                    current_gesture = "PINCH"
                else:
                    current_gesture = "OPEN"
                zoom = (distance - min_distance) / (max_distance - min_distance)
                zoom = max(0, min(1, zoom))
                zoom_percent = int(zoom * 100)
                # if abs(zoom_percent - last_zoom) >= 10:

                #     if zoom_percent > last_zoom:
                #         pyautogui.hotkey("ctrl", "+")

                #     else:
                #         pyautogui.hotkey("ctrl", "-")

                # last_zoom = zoom_percent
                fill_width = int(bar_width * zoom)
                pyautogui.moveTo(smooth_x, smooth_y)
                # Convert landmarks to screen coordinates.
                for landmark in hand:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                # Draw the connections only when
                # both landmark indexes actually exist.
                for start, end in HAND_CONNECTIONS:
                    if start < len(points) and end < len(points):
                        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

                if distance < 0.06:
                    mode = "ZOOM"

                else:
                    mode = "MOUSE"

                is_pinching = distance < 0.06

                if is_pinching and not was_pinching:

                    pyautogui.click()

                was_pinching = is_pinching

                if current_gesture != previous_gesture:
                    print(f"Gesture changed: {previous_gesture} -> {current_gesture}")
                    handle_gesture(current_gesture)
                    previous_gesture = current_gesture

                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + bar_width, bar_y + bar_height),
                    (255, 255, 255),
                    2,
                )
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + fill_width, bar_y + bar_height),
                    (0, 255, 0),
                    -1,
                )

                cv2.putText(
                    frame,
                    f"Distance: {distance:.3f}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Gesture: {current_gesture}",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"MODE: {mode}",
                    (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f" {zoom_percent}%",
                    (330, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

        cv2.imshow("Gesture Control", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


camera.release()
cv2.destroyAllWindows()
