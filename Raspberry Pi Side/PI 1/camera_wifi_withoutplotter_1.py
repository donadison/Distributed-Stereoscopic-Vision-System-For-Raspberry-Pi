import socket
import cv2
import time
from picamera2 import Picamera2
import numpy as np

SERVER_IP = 'XXXXXXXXX'  # <- IP twojego serwera
SERVER_PORT = 9999         # lub 9998 dla drugiej kamery

# Inicjalizacja kamery
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)}))
picam2.start()

def connect_to_server():
    while True:
        try:
            sock = socket.socket()
            sock.connect((SERVER_IP, SERVER_PORT))
            return sock
        except Exception as e:
            time.sleep(2)

def wait_for_trigger(sock):
	try:
		trigger = sock.recv(1)
		if not trigger or trigger !=b"S":
			return False
		return True
	except:
		return False


def send_frame(sock):
    try:
        frame = picam2.capture_array()
        print(frame.shape)
        _, jpeg = cv2.imencode('.jpg', frame)
        data = jpeg.tobytes()
        sock.sendall(len(data).to_bytes(4, byteorder='big') + data)
        return True
    except Exception as e:
        return False


while True:
	sock = connect_to_server()
	while True:
		if not wait_for_trigger(sock):
			print("blad")
			break
		success = send_frame(sock)
		if not success:
			print("blad")
			break
	sock.close()
	time.sleep(1)  
