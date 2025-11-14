import socket
import struct
import numpy as np
import cv2
import threading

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

            # Zakładamy, że nowa klatka jest gotowa po otrzymaniu wszystkich bloków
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

# Klikanie po głębi
def click_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and disparity is not None:
        d = disparity[y, x]
        if d > 0:
            z = Q[2, 3] / (d + 1e-5)
            print(f"Klik: x={x}, y={y}, rozwarcie={d:.2f}, Z ≈ {z:.2f} m")

cv2.namedWindow("Mapa Głębi")
cv2.setMouseCallback("Mapa Głębi", click_callback)

disparity = None

# Główna pętla
cv2.namedWindow("Mapa Głębi")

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

            # Rekonstrukcja 3D
            points_3D = cv2.reprojectImageTo3D(disparity, Q)

            # Kolorowa mapa głębi
            disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
            disp_vis = np.uint8(disp_vis)
            disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

            # Automatyczne wykrycie obiektu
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

            # Wyświetlenie wszystkiego
            cv2.imshow("Lewy | Prawy", np.hstack((rect_left, rect_right)))
            cv2.imshow("Mapa Głębi", disp_color)

            left_ready = False
            right_ready = False

    if cv2.waitKey(1) & 0xFF == 27:
        break


conn_left.close()
conn_right.close()
cv2.destroyAllWindows()
