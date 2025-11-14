import socket
import struct
import numpy as np
import cv2
import threading
import time

frame_w, frame_h = 640, 480
block_w, block_h = 80, 80
blocks_per_frame = (frame_w // block_w) * (frame_h // block_h)

# Bufory obrazów
left_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
right_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
left_ready = False
right_ready = False
lock = threading.Lock()

# Kalibracja
calib = np.load("stereo_calib_data.npz")
map1L, map2L = cv2.initUndistortRectifyMap(calib['mtxL'], calib['distL'], calib['R1'], calib['P1'], (frame_w, frame_h), cv2.CV_16SC2)
map1R, map2R = cv2.initUndistortRectifyMap(calib['mtxR'], calib['distR'], calib['R2'], calib['P2'], (frame_w, frame_h), cv2.CV_16SC2)
Q = calib['Q']

# Stereo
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

def recv_exact(conn, size):
    data = b''
    while len(data) < size:
        packet = conn.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data

def receive_blocks(conn, is_left=True):
    global left_frame, right_frame, left_ready, right_ready

    block_counter = 0

    try:
        while True:
            header = recv_exact(conn, 8)
            if not header:
                break
            x, y, length = struct.unpack(">HHI", header)
            block_data = recv_exact(conn, length)
            if not block_data:
                break

            block = cv2.imdecode(np.frombuffer(block_data, np.uint8), cv2.IMREAD_COLOR)
            if block is None:
                continue

            with lock:
                if is_left:
                    left_frame[y:y+block_h, x:x+block_w] = block
                else:
                    right_frame[y:y+block_h, x:x+block_w] = block

            block_counter += 1

            if block_counter >= blocks_per_frame:
                with lock:
                    if is_left:
                        left_ready = True
                    else:
                        right_ready = True
                block_counter = 0

    except Exception as e:
        print(f"Błąd odbioru: {e}")

# Serwery
HOST = '0.0.0.0'
PORT_LEFT = 9999
PORT_RIGHT = 9998

sock_left = socket.socket()
sock_left.bind((HOST, PORT_LEFT))
sock_left.listen(1)
print("Czekam na lewą kamerę...")
conn_left, _ = sock_left.accept()
print("Połączono z lewą kamerą.")

sock_right = socket.socket()
sock_right.bind((HOST, PORT_RIGHT))
sock_right.listen(1)
print("Czekam na prawą kamerę...")
conn_right, _ = sock_right.accept()
print("Połączono z prawą kamerą.")

threading.Thread(target=receive_blocks, args=(conn_left, True), daemon=True).start()
threading.Thread(target=receive_blocks, args=(conn_right, False), daemon=True).start()

clicked_point = None

def click_callback(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

cv2.namedWindow("Mapa Głębi")
cv2.setMouseCallback("Mapa Głębi", click_callback)

disparity = None
points_3D = None

while True:
    with lock:
        if left_ready and right_ready:
            rect_left = cv2.remap(left_frame, map1L, map2L, cv2.INTER_LINEAR)
            rect_right = cv2.remap(right_frame, map1R, map2R, cv2.INTER_LINEAR)

            grayL = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
            grayR = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

            disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
            disparity[disparity < 1.0] = 0
            disparity = cv2.medianBlur(disparity, 5)

            points_3D = cv2.reprojectImageTo3D(disparity, Q)

            disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
            disp_vis = np.uint8(disp_vis)
            disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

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

            left_ready = False
            right_ready = False

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == ord('s') and disparity is not None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename_base = f"disparity_plotter_{timestamp}"
        np.save(f"{filename_base}.npy", disparity)
        cv2.imwrite(f"{filename_base}.png", disp_color)
        print(f"✅ Zapisano: {filename_base}.npy i .png")

conn_left.close()
conn_right.close()
cv2.destroyAllWindows()
