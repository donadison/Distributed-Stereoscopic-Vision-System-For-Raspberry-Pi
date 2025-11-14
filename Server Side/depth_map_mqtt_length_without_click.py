import cv2
import numpy as np
import paho.mqtt.client as mqtt
import threading
import time

# Konfiguracja
image_size = (640, 480)
frame_left, frame_right = None, None
clicked_point = None

# Wczytaj dane kalibracyjne
calib = np.load("stereo_calib_data.npz")
map1L, map2L = cv2.initUndistortRectifyMap(calib['mtxL'], calib['distL'], calib['R1'], calib['P1'], image_size, cv2.CV_16SC2)
map1R, map2R = cv2.initUndistortRectifyMap(calib['mtxR'], calib['distR'], calib['R2'], calib['P2'], image_size, cv2.CV_16SC2)
Q = calib['Q']

# Stereo matcher
stereo = cv2.StereoSGBM_create(
    minDisparity=0, 
    numDisparities=128, 
    blockSize=7,
    P1=8 * 3 * 7**2, 
    P2=32 * 3 * 7**2, 
    disp12MaxDiff=1,
    uniquenessRatio=5, 
    speckleWindowSize=50, 
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# Callback MQTT
def on_message(client, userdata, msg):
    global frame_left, frame_right
    frame = cv2.imdecode(np.frombuffer(msg.payload, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return
    if msg.topic == "stereo/left":
        frame_left = frame
    elif msg.topic == "stereo/right":
        frame_right = frame

# Callback myszy
def on_mouse(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

# Połącz z brokerem MQTT
client = mqtt.Client()
client.on_message = on_message
client.connect("localhost", 1883, 60)
client.subscribe("stereo/#")
client.loop_start()

cv2.namedWindow("Mapa Głębi")
cv2.setMouseCallback("Mapa Głębi", on_mouse)

# Główna pętla
disparity = None
points_3D = None

while True:
    if frame_left is None or frame_right is None:
        continue

    left = cv2.resize(frame_left, image_size)
    right = cv2.resize(frame_right, image_size)
    frame_left, frame_right = None, None

    rect_left = cv2.remap(left, map1L, map2L, cv2.INTER_LINEAR)
    rect_right = cv2.remap(right, map1R, map2R, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    disparity[disparity < 1.0] = 0
    disparity = cv2.medianBlur(disparity, 5)
    points_3D = cv2.reprojectImageTo3D(disparity, Q)

    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_color = cv2.applyColorMap(np.uint8(disp_vis), cv2.COLORMAP_JET)

    if clicked_point is not None:
        x, y = clicked_point
        d = disparity[y, x]
        if d > 0:
            Z = points_3D[y, x][2]
            if 0 < Z < 10:
                cv2.circle(disp_color, (x, y), 6, (255, 255, 255), -1)
                cv2.putText(disp_color, f"{Z:.2f} m", (x + 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                print(f"Klik: x={x}, y={y}, rozwarcie={d:.2f}, Z ≈ {Z:.2f} m")
        clicked_point = None

    cv2.imshow("Lewy | Prawy", np.hstack((rect_left, rect_right)))
    cv2.imshow("Mapa Głębi", disp_color)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == ord('s') and disparity is not None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename_base = f"disparity_mqtt_{timestamp}"
        np.save(f"{filename_base}.npy", disparity)
        cv2.imwrite(f"{filename_base}.png", disp_color)
        print(f"✅ Zapisano: {filename_base}.npy i .png")

client.loop_stop()
client.disconnect()
cv2.destroyAllWindows()