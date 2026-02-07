import cv2
import os
import time


GESTURE_NAME = "land"     # name of the gesture
NUM_IMAGES   = 200             # total images to capture
BASE_DIR     = "dataset"       # main dataset folder


os.makedirs(BASE_DIR, exist_ok=True)


existing = [
    d for d in os.listdir(BASE_DIR)
    if d.startswith(GESTURE_NAME + "_")
]

gesture_id = len(existing) + 1
gesture_dir = os.path.join(BASE_DIR, f"{GESTURE_NAME}_{gesture_id}")
os.makedirs(gesture_dir)

print(f"[INFO] Saving images to: {gesture_dir}")


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

print("\nINSTRUCTIONS:")
print("Press 'c' to capture image")
print("Press 'q' to quit early\n")

time.sleep(2)

count = 0

while count < NUM_IMAGES:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    display = frame.copy()

    cv2.putText(
        display,
        f"Gesture: {GESTURE_NAME}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Images: {count}/{NUM_IMAGES}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.imshow("Dataset Collection", display)

    key = cv2.waitKey(1) & 0xFF

 
    if key == ord('c'):
        img_path = os.path.join(
            gesture_dir,
            f"img_{count:04d}.jpg"
        )
        cv2.imwrite(img_path, frame)
        print(f"[SAVED] {img_path}")
        count += 1

   
    elif key == ord('q'):
        print("[INFO] Early exit")
        break

cap.release()
cv2.destroyAllWindows()

print("\nDataset collection finished")
print(f"Total images saved: {count}")
