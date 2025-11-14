import cv2
import numpy as np
import glob
import os

#Callibration without subpixel, testing app- its fast and give you calib file

# Ustawienia
chessboard_size = (9, 6)  # liczba "wewnętrznych" kratek
square_size = 0.025       # długość boku kratki (w metrach)

# Przygotowanie punktów 3D
objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []
imgpoints_left = []
imgpoints_right = []

images_left = sorted(glob.glob("calib_images/left_*.jpg"))
images_right = sorted(glob.glob("calib_images/right_*.jpg"))

assert len(images_left) == len(images_right), "Niezgodna liczba obrazów lewy/prawy"

for left_img, right_img in zip(images_left, images_right):
    imgL = cv2.imread(left_img)
    imgR = cv2.imread(right_img)
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, chessboard_size, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, chessboard_size, None)

    if retL and retR:
        objpoints.append(objp)
        imgpoints_left.append(cornersL)
        imgpoints_right.append(cornersR)

        # Rysuj siatkę
        visL = imgL.copy()
        visR = imgR.copy()
        cv2.drawChessboardCorners(visL, chessboard_size, cornersL, retL)
        cv2.drawChessboardCorners(visR, chessboard_size, cornersR, retR)

        # Rysuj przekątne
        # Lewa kamera – przekątna
        pt1L = tuple(map(int, cornersL[0][0]))
        pt2L = tuple(map(int, cornersL[-1][0]))
        cv2.line(visL, pt1L, pt2L, (0, 255, 0), 2)

        # Prawa kamera – przekątna
        pt1R = tuple(map(int, cornersR[0][0]))
        pt2R = tuple(map(int, cornersR[-1][0]))
        cv2.line(visR, pt1R, pt2R, (0, 255, 0), 2)



        # Pokaż
        cv2.imshow("Siatka Lewa", visL)
        cv2.imshow("Siatka Prawa", visR)
        cv2.waitKey(300)

cv2.destroyAllWindows()

# Kalibracja stereo
print("➡️ Rozpoczynam kalibrację...")

ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    None, None, None, None, grayL.shape[::-1],
    flags=0,  # lub dodaj flagi jeśli chcesz
    criteria=(cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)
)

# Rectification
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtxL, distL, mtxR, distR, grayL.shape[::-1], R, T, alpha=-1
)

np.savez("stereo_calib_data.npz",
         mtxL=mtxL, distL=distL, mtxR=mtxR, distR=distR,
         R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)

print("Kalibracja zakończona. Dane zapisane do stereo_calib_data.npz")
print("Błąd reprojekcji stereo:", ret)