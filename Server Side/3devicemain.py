import socket
import struct
import numpy as np
import cv2
import threading

# Program for simple testing of working stereoscopic vision with displaying vision from cameras, stereoscopiv vision and overlaying stereo vision display on standard display

# Funkcja odbierająca obraz JPEG z klienta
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
    except Exception as e:
        print("Błąd odbierania obrazu:", e)
        return None

# Inicjalizacja gniazd
sock_left = socket.socket()
sock_left.bind(('0.0.0.0', 9999))
sock_left.listen(1)
print("[SERWER] Oczekiwanie na połączenie z kamerą lewą...")

conn_left, addr_left = sock_left.accept()
print(f"[SERWER] Połączono z lewą kamerą: {addr_left}")

sock_right = socket.socket()
sock_right.bind(('0.0.0.0', 9998))
sock_right.listen(1)
print("[SERWER] Oczekiwanie na połączenie z kamerą prawą...")

conn_right, addr_right = sock_right.accept()
print(f"[SERWER] Połączono z prawą kamerą: {addr_right}")

# StereoBM konfiguracja
stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)

# Pętla główna
while True:
    conn_left.sendall(b"S")
    conn_right.sendall(b"S")

    frame_left = recv_image(conn_left)
    frame_right = recv_image(conn_right)

    if frame_left is not None and frame_right is not None:
        # Dopasowanie rozmiarów (opcjonalne)
        frame_left = cv2.resize(frame_left, (640, 480))
        frame_right = cv2.resize(frame_right, (640, 480))

        # Konwersja do skali szarości
        grayL = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)

        # Stereo matching
        stereo = cv2.StereoSGBM_create(
            minDisparity=1,
            numDisparities=96,
            blockSize=5,
            P1=8 * 3 * 5 ** 2,
            P2=32 * 3 * 5 ** 2,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            disp12MaxDiff=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)
        disparity = stereo.compute(grayR, grayL)
        min_disp = 0
        max_disp = 64
        # Normalizacja dla lepszej wizualizacji
        disp_norm = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
        disp_uint8 = np.uint8(disp_norm)
        colored_depth = cv2.applyColorMap(disp_uint8, cv2.COLORMAP_JET)
        depth_filtered = cv2.medianBlur(colored_depth, 5)

        disp_scaled = (disparity - min_disp)*(255.0/(max_disp-min_disp))
        disp_scaled[disp_scaled<0] = 0
        disp_scaled[disp_scaled>255] = 255
        disp_uint8_2 = disp_scaled.astype(np.uint8)
        colored_depth_2 = cv2.applyColorMap(disp_uint8_2, cv2.COLORMAP_JET)
        depth_filtered_2 = cv2.medianBlur(colored_depth_2, 5)

        # Wyświetlanie
        cv2.imshow("Lewy", frame_left)
        cv2.imshow("Prawy", frame_right)
        cv2.imshow("Mapa głębi", colored_depth)
        cv2.imshow("Mapa głębi 2", colored_depth_2)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break
    else:
        print("Brak obrazu z jednej z kamer.")

cv2.destroyAllWindows()
conn_left.close()
conn_right.close()
