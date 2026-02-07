import cv2
import mediapipe as mp
import time
import math


# CONFIG
LOCK_TIME = 1.5
SAMPLE_INTERVAL = 1.5
CLOSE_LOOP_DISTANCE = 50
MAP_EXIT_PREVIEW_TIME = 2.0
MAP_TOGGLE_COOLDOWN = 0.7

# MediaPipe Setup
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# ACTION FUNCTIONS
def takeOff(): return "TAKE OFF"
def land(): return "LAND"
def up(): return "MOVE UP"
def down(): return "MOVE DOWN"
def left(): return "MOVE LEFT"
def right(): return "MOVE RIGHT"
def frontFlip(): return "FRONT FLIP"
def backFlip(): return "BACK FLIP"
def leftFlip(): return "LEFT FLIP"
def rightFlip(): return "RIGHT FLIP"
def rotate_yaw_left(): return "YAW LEFT"
def rotate_yaw_right(): return "YAW RIGHT"
def circle(): return "CIRCLE"
def tackle(): return "TACKLE"
def forward(): return "FORWARD"
def backward(): return "BACKWARD"

# FINGER MAP
def get_finger_map(hand_landmarks, hand_label):
    lm = hand_landmarks.landmark
    thumb = 1 if (
        lm[4].x > lm[3].x if hand_label == "Right"
        else lm[4].x < lm[3].x
    ) else 0

    return (
        thumb,
        1 if lm[8].y  < lm[6].y  else 0,
        1 if lm[12].y < lm[10].y else 0,
        1 if lm[16].y < lm[14].y else 0,
        1 if lm[20].y < lm[18].y else 0
    )


# GESTURES
MAP_TOGGLE_GESTURE = (0,1,0,0,1)
DRAW_PATH_GESTURE  = (1,1,0,0,0)

NORMAL_ACTIONS = {
    (1,1,0,0,0): up,
    (1,0,0,0,0): land,
    (0,1,1,1,1): takeOff,
    (1,0,1,0,0): down,
    (1,0,0,1,0): left,
    (1,0,0,0,1): right,
    (0,0,0,1,0): forward,
    (0,0,0,0,1): backward,
    (1,1,1,0,0): frontFlip,
    (1,0,1,1,0): backFlip,
    (1,1,0,1,0): leftFlip,
    (1,1,0,0,1): rightFlip,
    (0,0,0,0,0): rotate_yaw_right,
    (0,1,0,0,0): rotate_yaw_left,
    (0,0,1,0,0): circle,
    (0,0,0,1,1): tackle,
}

# STATE
map_mode = False
map_exit_preview = False
map_exit_time = 0
map_points = []
last_sample_time = 0
last_toggle_time = 0

gesture_start_time = None
active_gesture = None

last_command = "None"
shown_action = "None"


# HELPERS
def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])


# MAIN LOOP
with mp_hands.Hands(min_detection_confidence=0.8,
                    min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        now = time.time()

        progress = 0.0
        shown_action = "None"

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # MAP EXIT PREVIEW 
        if map_exit_preview:
            last_command = "MAP PREVIEW"
            if now - map_exit_time >= MAP_EXIT_PREVIEW_TIME:
                map_exit_preview = False
                map_points.clear()
                map_mode = False

        # NORMAL SAFE STATE 
        if not map_mode and not map_exit_preview:
            last_command = "None"

        if results.multi_hand_landmarks and results.multi_handedness:
            hand = results.multi_hand_landmarks[0]
            label = results.multi_handedness[0].classification[0].label
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            gesture = get_finger_map(hand, label)

            index_tip = hand.landmark[8]
            ix, iy = int(index_tip.x * w), int(index_tip.y * h)

            #MAP TOGGLE
            if (
                gesture == MAP_TOGGLE_GESTURE
                and now - last_toggle_time > MAP_TOGGLE_COOLDOWN
            ):
                last_toggle_time = now

                if map_mode:
                    # EXIT MAP MODE
                    if len(map_points) > 2 and distance(map_points[0], map_points[-1]) < CLOSE_LOOP_DISTANCE:
                        map_points.append(map_points[0])

                    print("\n--- MAP MODE EXITED ---")
                    print("WAYPOINTS:", map_points)

                    map_mode = False
                    map_exit_preview = True
                    map_exit_time = now

                elif not map_exit_preview:
                    # ENTER MAP MODE
                    map_mode = True
                    map_points.clear()
                    last_sample_time = now
                    print("\n--- MAP MODE ENTERED ---")

            # MAP MODE
            if map_mode:
                last_command = "STABLE (HOLD ALTITUDE & POSITION)"

                if gesture == DRAW_PATH_GESTURE:
                    shown_action = "DRAW PATH"
                    progress = min((now - last_sample_time) / SAMPLE_INTERVAL, 1.0)

                    if now - last_sample_time >= SAMPLE_INTERVAL:
                        map_points.append((ix, iy))
                        last_sample_time = now
                else:
                    shown_action = "MAP IDLE"

            #  NORMAL MODE 
            elif not map_exit_preview:
                if gesture != active_gesture:
                    active_gesture = gesture
                    gesture_start_time = now

                if gesture in NORMAL_ACTIONS:
                    shown_action = NORMAL_ACTIONS[gesture].__name__.replace("_", " ").upper()
                    hold_time = now - gesture_start_time
                    progress = min(hold_time / LOCK_TIME, 1.0)

                    if hold_time >= LOCK_TIME:
                        last_command = NORMAL_ACTIONS[gesture]()

        # DRAW PATH
        for i in range(1, len(map_points)):
            cv2.line(frame, map_points[i-1], map_points[i], (0,255,255), 2)
        for p in map_points:
            cv2.circle(frame, p, 6, (0,0,255), -1)

        # PROGRESS BAR
        bar_x, bar_y = 10, 130
        bar_w, bar_h = 220, 14
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (255,255,255), 2)
        if progress > 0:
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x+int(bar_w*progress), bar_y+bar_h),
                          (0,255,0), -1)

        #UI
        mode_label = "MAP" if map_mode else "MAP PREVIEW" if map_exit_preview else "NORMAL"

        cv2.putText(frame, f"MODE: {mode_label}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.putText(frame, f"ACTIVE COMMAND: {last_command}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,255), 2)

        cv2.putText(frame, f"GESTURE (RAW): {shown_action}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow("Gesture Drone Control", frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
