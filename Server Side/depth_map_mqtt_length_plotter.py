import cv2
import numpy as np
import paho.mqtt.client as mqtt
import struct
import time
import threading

frame_w, frame_h = 640, 480
block_w, block_h = 80, 80

left_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
right_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

# Kalibracja stereo
calib = np.load("stereo_calib_data.npz")
map1L, map2L = cv2.initUndistortRectifyMap(calib['mtxL'], calib['distL'], calib['R1'], calib['P1'], (frame_w, frame_h), cv2.CV_16SC2)
map1R, map2R = cv2.initUndistortRectifyMap(calib['mtxR'], calib['distR'], calib['R2'], calib['P2'], (frame_w, frame_h), cv2.CV_16SC2)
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

disparity = None
last_update = time.time()
update_interval = 0.5  # przetwarzaj stereo co 0.5 sekundy

def on_message(client, userdata, msg):
    global left_frame, right_frame

    if len(msg.payload) < 10:
        return

    topic = msg.topic.split("/")[-1]  # 'left' or 'right'
    x, y, frame_id, data_len = struct.unpack(">HHHI", msg.payload[:10])
    jpeg_data = msg.payload[10:]

    if len(jpeg_data) != data_len:
        return

    block = cv2.imdecode(np.frombuffer(jpeg_data, np.uint8), cv2.IMREAD_COLOR)
    if block is None:
        return

    if topic == "left":
        left_frame[y:y+block_h, x:x+block_w] = block
    elif topic == "right":
        right_frame[y:y+block_h, x:x+block_w] = block

def process_stereo():
    global disparity, last_update
    while True:
        if time.time() - last_update >= update_interval:
            last_update = time.time()

            rect_left = cv2.remap(left_frame, map1L, map2L, cv2.INTER_LINEAR)
            rect_right = cv2.remap(right_frame, map1R, map2R, cv2.INTER_LINEAR)

            grayL = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
            grayR = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

            disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
            disparity[disparity < 1.0] = 0
            disparity = cv2.medianBlur(disparity, 5)

            points_3D = cv2.reprojectImageTo3D(disparity, Q)
            disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
            disp_color = cv2.applyColorMap(np.uint8(disp_vis), cv2.COLORMAP_JET)

            mask = np.uint8(disparity > 10)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                M = cv2.moments(largest)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    Z = points_3D[cy, cx][2]
                    if 0 < Z < 10:
                        cv2.circle(disp_color, (cx, cy), 6, (255, 255, 255), -1)
                        cv2.putText(disp_color, f"{Z:.2f} m", (cx + 10, cy - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Mapa Głębi", disp_color)
            cv2.imshow("Lewy | Prawy", np.hstack((rect_left, rect_right)))
            if cv2.waitKey(1) & 0xFF == 27:
                break
        time.sleep(0.05)

# MQTT setup
client = mqtt.Client()
client.on_message = on_message
client.connect("localhost", 1883, 60)
client.subscribe("blocks/#")

threading.Thread(target=process_stereo, daemon=True).start()
client.loop_forever()
