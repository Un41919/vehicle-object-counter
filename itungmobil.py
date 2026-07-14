import numpy as np
import cv2
import Cars
import time

# ==========================
# Counter
# ==========================
cnt_up = 0
cnt_down = 0

# ==========================
# Video
# ==========================
cap = cv2.VideoCapture("highway.mp4")

if not cap.isOpened():
    raise RuntimeError("Tidak dapat membuka file highway.mp4")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

frameArea = h * w
areaTH = frameArea / 500

print("Area Threshold:", areaTH)

# ==========================
# Garis
# ==========================
line_up = int(1.85 * (h / 3))
line_down = int(3 * (h / 4))
up_limit = int(2.65 * (h / 5))
down_limit = int(3.5 * (h / 4))

line_down_color = (255, 0, 0)
line_up_color = (0, 0, 255)

pts_L1 = np.array([[0, line_down], [w, line_down]], np.int32).reshape((-1, 1, 2))
pts_L2 = np.array([[0, line_up], [w, line_up]], np.int32).reshape((-1, 1, 2))
pts_L3 = np.array([[0, up_limit], [w, up_limit]], np.int32).reshape((-1, 1, 2))
pts_L4 = np.array([[0, down_limit], [w, down_limit]], np.int32).reshape((-1, 1, 2))

# ==========================
# Background subtraction
# ==========================
fgbg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)

kernelOp = np.ones((3, 3), np.uint8)
kernelCl = np.ones((11, 11), np.uint8)

font = cv2.FONT_HERSHEY_SIMPLEX

cars = []
max_p_age = 5
pid = 1

cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Frame", 960, 540)

cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Mask", 960, 540)

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("EOF")
        break

    for car in cars:
        car.age_one()

    fgmask = fgbg.apply(frame)

    _, imBin = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    mask = cv2.morphologyEx(imBin, cv2.MORPH_OPEN, kernelOp)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernelCl)

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area <= areaTH:
            continue

        M = cv2.moments(cnt)

        if M["m00"] == 0:
            continue

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        x, y, bw, bh = cv2.boundingRect(cnt)

        if cy not in range(up_limit, down_limit):
            continue

        new = True

        for car in cars:

            if abs(cx - car.getX()) <= bw and abs(cy - car.getY()) <= bh:

                new = False
                car.updateCoords(cx, cy)

                if car.going_UP(line_down, line_up):
                    cnt_up += 1
                    print(f"ID {car.getId()} crossed UP at {time.strftime('%c')}")

                elif car.going_DOWN(line_down, line_up):
                    cnt_down += 1
                    print(f"ID {car.getId()} crossed DOWN at {time.strftime('%c')}")

                break

        if new:
            cars.append(Cars.MyCars(pid, cx, cy, max_p_age))
            pid += 1

        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

    # hapus object timeout
    alive = []
    for car in cars:
        if not car.timedOut():
            alive.append(car)
    cars = alive

    for car in cars:
        cv2.putText(
            frame,
            str(car.getId()),
            (car.getX(), car.getY()),
            font,
            0.5,
            car.getRGB(),
            1,
            cv2.LINE_AA,
        )

    frame = cv2.polylines(frame, [pts_L1], False, line_down_color, 2)
    frame = cv2.polylines(frame, [pts_L2], False, line_up_color, 2)
    frame = cv2.polylines(frame, [pts_L3], False, (255, 255, 255), 1)
    frame = cv2.polylines(frame, [pts_L4], False, (255, 255, 255), 1)

    cv2.putText(frame, f"Keluar: {cnt_up}", (15, 40),
                font, 0.6, (0, 200, 0), 2)

    cv2.putText(frame, f"Masuk: {cnt_down}", (15, 70),
                font, 0.6, (0, 0, 200), 2)

    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(30) & 0xFF

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
