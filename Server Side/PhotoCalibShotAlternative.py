import cv2
import socket
import struct
import numpy as np
import os
import time
from threading import Event, Thread

class StereoTrigger:
    def __init__(self, conn_left, conn_right):
        self.conn_left = conn_left
        self.conn_right = conn_right
        self.left_ready = Event()
        self.right_ready = Event()
        
        # Ustawienie timeout na socketach
        self.conn_left.settimeout(0.01)
        self.conn_right.settimeout(0.01)

    def wait_for_ready(self):
        """Czeka na gotowość obu kamer (wersja kompatybilna z Windows)"""
        while True:
            # Sprawdzanie lewej kamery
            try:
                data = self.conn_left.recv(1)
                if data == b'R':
                    self.left_ready.set()
            except socket.timeout:
                pass
                
            # Sprawdzanie prawej kamery
            try:
                data = self.conn_right.recv(1)
                if data == b'R':
                    self.right_ready.set()
            except socket.timeout:
                pass
                
            if self.left_ready.is_set() and self.right_ready.is_set():
                return True
                
            time.sleep(0.001)  # Zapobiega 100% CPU usage

    def send_go(self):
        """Wysyła sygnał GO"""
        self.conn_left.sendall(b'G')
        self.conn_right.sendall(b'G')
        self.left_ready.clear()
        self.right_ready.clear()

def recv_image(conn, timeout=2.0):
    """Wersja z timeoutem i debugowaniem"""
    conn.settimeout(timeout)
    try:
        # Odbierz rozmiar danych
        data_len_bytes = conn.recv(4)
        if not data_len_bytes:
            print("Błąd: Brak danych o rozmiarze")
            return None

        data_len = struct.unpack(">L", data_len_bytes)[0]
        if data_len > 10_000_000:  # Zabezpieczenie przed błędnymi danymi
            print(f"Błąd: Nieprawidłowy rozmiar danych: {data_len} bajtów")
            return None

        # Odbieranie danych
        data = bytearray()
        start_time = time.time()
        while len(data) < data_len:
            remaining_time = timeout - (time.time() - start_time)
            if remaining_time <= 0:
                print("Timeout podczas odbierania danych")
                return None

            conn.settimeout(remaining_time)
            packet = conn.recv(min(4096, data_len - len(data)))
            if not packet:
                print("Połączenie zamknięte przed otrzymaniem wszystkich danych")
                return None
            data.extend(packet)

        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Błąd recv_image: {str(e)}")
        return None

# --------------------------------------------------
# Główna pętla kalibracji
# --------------------------------------------------
os.makedirs("calib_images", exist_ok=True)

# Inicjalizacja połączeń
sock_left = socket.socket()
sock_left.bind(('0.0.0.0', 9999))
sock_left.listen(1)

sock_right = socket.socket()
sock_right.bind(('0.0.0.0', 9998))
sock_right.listen(1)

print("Waiting for LEFT camera (port 9999)...")
conn_left, _ = sock_left.accept()
print("Waiting for RIGHT camera (port 9998)...")
conn_right, _ = sock_right.accept()

trigger_system = StereoTrigger(conn_left, conn_right)
idx = 0

try:
    while True:
        #print("Waiting for cameras to be ready...")
        if trigger_system.wait_for_ready():
            #print("Both cameras ready! Triggering...")
            trigger_system.send_go()
            
            # Odbierz obrazy
            frame_left = recv_image(conn_left)
            frame_right = recv_image(conn_right)
            
            if frame_left is not None and frame_right is not None:
                # Wyświetl podgląd
                cv2.imshow("Left", cv2.resize(frame_left, (640, 480)))
                cv2.imshow("Right", cv2.resize(frame_right, (640, 480)))
                
                key = cv2.waitKey(1)
                if key == ord('s'):
                    cv2.imwrite(f"calib_images/left_{idx:03d}.jpg", frame_left)
                    cv2.imwrite(f"calib_images/right_{idx:03d}.jpg", frame_right)
                    print(f"Saved synchronized pair {idx}")
                    idx += 1
                elif key == 27:  # ESC
                    break
finally:
    conn_left.close()
    conn_right.close()
    cv2.destroyAllWindows()