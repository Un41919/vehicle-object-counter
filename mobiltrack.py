import numpy as np
import cv2
import Cars
cap = cv2.VideoCapture('highway.mp4')
fgbg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
kernelOp = np.ones((6, 6), np.uint8)
kernelCl = np.ones((11, 11), np.uint8)
font = cv2.FONT_HERSHEY_SIMPLEX
cars = []
max_p_age = 5
pid = 1
areaTH = 600
cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Frame", 960, 540)
cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Mask", 960, 540)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("EOF")
        break
    fgmask = fgbg.apply(frame)
    _, imBin = cv2.threshold(fgmask, 240, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(imBin, cv2.MORPH_OPEN, kernelOp)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernelCl)
    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )
    # umur tiap mobil bertambah setiap frame
    for car in cars:
        car.age_one()
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > areaTH:
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            new = True
            for car in cars:
                if abs(cx - car.getX()) <= w and abs(cy - car.getY()) <= h:
                    new = False
                    car.updateCoords(cx, cy)
                    break
            if new:
                p = Cars.MyCars(pid, cx, cy, max_p_age)
                cars.append(p)
                pid += 1
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
    # gambar trajectory
    for car in cars:
        if len(car.getTracks()) >= 2:
            pts = np.array(car.getTracks(), np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(
                frame,
                [pts],
                False,
                car.getRGB(),
                2
            )
        cv2.putText(
            frame,
            str(car.getId()),
            (car.getX(), car.getY()),
            font,
            0.5,
            car.getRGB(),
            1,
            cv2.LINE_AA
        )
    # hapus mobil yang sudah timeout
    cars = [car for car in cars if not car.timedOut()]
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)
    key = cv2.waitKey(30) & 0xff
    if key == 27:
        break
cap.release()
cv2.destroyAllWindows()