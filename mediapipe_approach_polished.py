import cv2
import mediapipe as mp
import time
import math

LOCK_TIME = 1.5
SAMPLE_INTERVAL = 1.2
MAP_TOGGLE_COOLDOWN = 0.7

SCALE_CM = 1.0
CYBER_GLOW_PASSES = 4
REPLAY_STEP = 5

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

def takeOff(): return "TAKE OFF"
def land(): return "LAND"
def up(): return "MOVE UP"
def down(): return "MOVE DOWN"
def left(): return "MOVE LEFT"
def right(): return "MOVE RIGHT"
def forward(): return "FORWARD"
def backward(): return "BACKWARD"
def frontFlip(): return "FRONT FLIP"
def backFlip(): return "BACK FLIP"
def leftFlip(): return "LEFT FLIP"
def rightFlip(): return "RIGHT FLIP"
def rotate_yaw_left(): return "YAW LEFT"
def rotate_yaw_right(): return "YAW RIGHT"
def circle(): return "CIRCLE"
def tackle(): return "TACKLE"

def get_finger_map(hand_landmarks, label):
    lm = hand_landmarks.landmark
    thumb = 1 if (lm[4].x > lm[3].x if label == "Right" else lm[4].x < lm[3].x) else 0
    return (
        thumb,
        lm[8].y < lm[6].y,
        lm[12].y < lm[10].y,
        lm[16].y < lm[14].y,
        lm[20].y < lm[18].y
    )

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

map_mode = False
replay_active = False

map_points = []
movement_plan = []

last_sample_time = 0
last_toggle_time = 0

gesture_start_time = None
active_gesture = None

replay_pos = None
replay_index = 0

last_command = "NONE"
progress = 0.0

def dist(p1, p2): 
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def dist_cm(p1, p2): 
    return dist(p1, p2) * SCALE_CM

def angle(p1, p2): 
    return math.degrees(math.atan2(p2[1]-p1[1], p2[0]-p1[0]))

def axis_split(p1, p2):
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    moves = []
    if dx:
        moves.append(("RIGHT" if dx > 0 else "LEFT", abs(dx)*SCALE_CM))
    if dy:
        moves.append(("DOWN" if dy > 0 else "UP", abs(dy)*SCALE_CM))
    return moves

with mp_hands.Hands(min_detection_confidence=0.8,
                    min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        now = time.time()
        pulse = int((math.sin(now*4)+1)*40)
        progress = 0.0

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

      
        if results.multi_hand_landmarks and not replay_active:
            hand = results.multi_hand_landmarks[0]
            label = results.multi_handedness[0].classification[0].label
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            gesture = get_finger_map(hand, label)
            ix, iy = int(hand.landmark[8].x * w), int(hand.landmark[8].y * h)

           
            if gesture == MAP_TOGGLE_GESTURE and now - last_toggle_time > MAP_TOGGLE_COOLDOWN:
                last_toggle_time = now

                if map_mode:
                    map_mode = False

                    if len(map_points) >= 2:
                        replay_active = True
                        replay_pos = map_points[0]
                        replay_index = 0
                        movement_plan.clear()
                        for i in range(1, len(map_points)):
                            movement_plan.extend(axis_split(map_points[i-1], map_points[i]))
                    else:
                        map_points.clear()

                else:
                    map_mode = True
                    map_points.clear()
                    last_sample_time = now

          
            if map_mode and gesture == DRAW_PATH_GESTURE:
                progress = min((now - last_sample_time) / SAMPLE_INTERVAL, 1.0)
                if now - last_sample_time >= SAMPLE_INTERVAL:
                    map_points.append((ix, iy))
                    last_sample_time = now

            
            elif not map_mode:
                if gesture != active_gesture:
                    active_gesture = gesture
                    gesture_start_time = now

                if gesture in NORMAL_ACTIONS:
                    hold = now - gesture_start_time
                    progress = min(hold / LOCK_TIME, 1.0)
                    if hold >= LOCK_TIME:
                        last_command = NORMAL_ACTIONS[gesture]()

    
        for i in range(1, len(map_points)):
            p1, p2 = map_points[i-1], map_points[i]
            for g in range(CYBER_GLOW_PASSES):
                cv2.line(frame, p1, p2, (255,0,255), 2+g*2)
            mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
            cv2.putText(frame, f"{dist_cm(p1,p2):.1f}cm | {angle(p1,p2):.1f}°",
                        mid, cv2.FONT_HERSHEY_PLAIN, 0.9, (0,255,255), 1)

        for p in map_points:
            cv2.circle(frame, p, 6+pulse//10, (0,255,255), -1)

        
        if replay_active and replay_index < len(map_points)-1:
            tgt = map_points[replay_index+1]
            dx, dy = tgt[0]-replay_pos[0], tgt[1]-replay_pos[1]

            if abs(dx) > REPLAY_STEP:
                replay_pos = (replay_pos[0] + REPLAY_STEP*(1 if dx>0 else -1), replay_pos[1])
            elif abs(dy) > REPLAY_STEP:
                replay_pos = (replay_pos[0], replay_pos[1] + REPLAY_STEP*(1 if dy>0 else -1))
            else:
                replay_index += 1

            cv2.circle(frame, replay_pos, 14, (0,255,0), -1)
        elif replay_active:
         
            replay_active = False
            map_points.clear()
            replay_pos = None
            replay_index = 0

       
        mode = "MAP" if map_mode else "REPLAY" if replay_active else "NORMAL"
        cv2.putText(frame, f"MODE: {mode}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.putText(frame, f"COMMAND: {last_command}", (10,65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

      
        cv2.rectangle(frame, (10,100), (230,115), (255,255,255), 2)
        cv2.rectangle(frame, (10,100),
                      (10+int(220*progress),115), (0,255,0), -1)

        cv2.imshow("CYBERPUNK DRONE CONTROL", frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
