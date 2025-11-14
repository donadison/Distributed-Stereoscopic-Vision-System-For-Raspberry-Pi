import socket
import struct
import numpy as np
import cv2
import time

def recv_image(sock):
    try:
        data_len_bytes = sock.recv(4)
        if not data_len_bytes:
            return None
        data_len = struct.unpack(">L", data_len_bytes)[0]
        data = b''
        while len(data) < data_len:
            packet = sock.recv(data_len - len(data))
            if not packet:
                return None
            data += packet
        np_data = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(np_data, cv2.IMREAD_COLOR)
    except:
        return None

# Konfiguracja
image_size = (640, 480)

# Wczytaj dane kalibracyjne
calib = np.load("stereo_calib_subpix.npz")
mtxL, distL = calib['mtxL'], calib['distL']
mtxR, distR = calib['mtxR'], calib['distR']
R1, R2 = calib['R1'], calib['R2']
P1, P2 = calib['P1'], calib['P2']
Q = calib['Q']

map1L, map2L = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, image_size, cv2.CV_16SC2)
map1R, map2R = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, image_size, cv2.CV_16SC2)

# Stereo matcher
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=7,
    P1=8 * 3 * 7 ** 2,
    P2=32 * 3 * 7 ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=5,
    speckleWindowSize=50,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# Serwery
sock_left = socket.socket()
sock_left.bind(('0.0.0.0', 9999))
sock_left.listen(1)
print("▶️ Oczekiwanie na LEWĄ kamerę...")
conn_left, _ = sock_left.accept()

sock_right = socket.socket()
sock_right.bind(('0.0.0.0', 9998))
sock_right.listen(1)
print("▶️ Oczekiwanie na PRAWĄ kamerę...")
conn_right, _ = sock_right.accept()

print("✅ Połączono! Przesył danych...")

cv2.namedWindow("Mapa Głębi")
clicked_point = None

def on_mouse(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

cv2.setMouseCallback("Mapa Głębi", on_mouse)
save_counter = 0

while True:
    conn_left.sendall(b"S")
    conn_right.sendall(b"S")

    frame_left = recv_image(conn_left)
    frame_right = recv_image(conn_right)

    if frame_left is None or frame_right is None:
        print("⚠️ Brak ramki.")
        continue

    frame_left = cv2.resize(frame_left, image_size)
    frame_right = cv2.resize(frame_right, image_size)

    rect_left = cv2.remap(frame_left, map1L, map2L, cv2.INTER_LINEAR)
    rect_right = cv2.remap(frame_right, map1R, map2R, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)

    # Disparity
    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    disparity[disparity < 1.0] = 0
    disparity = cv2.medianBlur(disparity, 5)

    # Rekonstrukcja 3D
    points_3D = cv2.reprojectImageTo3D(disparity, Q)

    # Wizualizacja
    disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # Kliknięcie myszką
    if clicked_point is not None:
        x, y = clicked_point
        d = disparity[y, x]
        if d > 0:
            Z = points_3D[y, x][2]
            if 0 < Z < 10:
                cv2.circle(disp_color, (x, y), 6, (255, 255, 255), -1)
                cv2.putText(disp_color, f"{Z:.2f} m", (x + 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                print(f"Klik: x={x}, y={y}, disparity={d:.2f}, Z ≈ {Z:.2f} m")
        clicked_point = None

    # Pokaż
    cv2.imshow("Mapa Głębi", disp_color)
    cv2.imshow("Lewy | Prawy", np.hstack((rect_left, rect_right)))

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break
    elif key == ord('s'):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename_base = f"disparity_tcp_{timestamp}"
        np.save(f"{filename_base}.npy", disparity)
        cv2.imwrite(f"{filename_base}.png", disp_color)
        print(f"✅ Zapisano: {filename_base}.npy i .png")

cv2.destroyAllWindows()
conn_left.close()
conn_right.close()
