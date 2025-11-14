import cv2
import numpy as np
import glob
import os

#Callibration with subpixel corner detection. Its more for visual undersdanding what its inside this code. Use this if you only want subpixel calib file

# Ustawienia
chessboard_size = (9, 6)  # liczba "wewnętrznych" kratek
square_size = 0.025       # długość boku kratki (w metrach)
MIN_IMAGES = 10           # minimalna zalecana liczba obrazów

# Przygotowanie punktów 3D
objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []
imgpoints_left = []
imgpoints_right = []

# Kryteria subpikselowej optymalizacji
subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Wczytanie i przetwarzanie obrazów
images_left = sorted(glob.glob("calib_images/left_*.jpg"))
images_right = sorted(glob.glob("calib_images/right_*.jpg"))

assert len(images_left) == len(images_right), "Niezgodna liczba obrazów lewy/prawy"
assert len(images_left) >= MIN_IMAGES, f"Zbyt mało obrazów ({len(images_left)}). Wymagane minimum {MIN_IMAGES}."

for left_img, right_img in zip(images_left, images_right):
    imgL = cv2.imread(left_img)
    imgR = cv2.imread(right_img)
    if imgL is None or imgR is None:
        print(f"Ostrzeżenie: Nie udało się wczytać obrazów {left_img} lub {right_img}")
        continue
        
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, chessboard_size, None)
    retR, cornersR = cv2.findChessboardCorners(grayR, chessboard_size, None)

    if retL and retR:
        # Subpikselowa optymalizacja
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), subpix_criteria)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), subpix_criteria)
        
        objpoints.append(objp)
        imgpoints_left.append(cornersL)
        imgpoints_right.append(cornersR)

        # Wizualizacja wykrytych narożników
        visL = imgL.copy()
        visR = imgR.copy()
        cv2.drawChessboardCorners(visL, chessboard_size, cornersL, retL)
        cv2.drawChessboardCorners(visR, chessboard_size, cornersR, retR)
        
        # Rysuj przekątne
        cv2.line(visL, tuple(map(int, cornersL[0][0])), 
                        tuple(map(int, cornersL[-1][0])), (0,255,0), 2)
        cv2.line(visR, tuple(map(int, cornersR[0][0])), 
                        tuple(map(int, cornersR[-1][0])), (0,255,0), 2)

        cv2.imshow("Lewa kamera", visL)
        cv2.imshow("Prawa kamera", visR)
        cv2.waitKey(300)

cv2.destroyAllWindows()

# Sprawdzenie liczby zebranych punktów
assert len(objpoints) >= MIN_IMAGES, f"Zbyt mało udanych detekcji ({len(objpoints)}). Wymagane minimum {MIN_IMAGES}."

# Kalibracja stereo
print("Rozpoczynam kalibrację stereo...")
calib_criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)

ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    None, None, None, None,
    grayL.shape[::-1],
    flags=0,
    criteria=calib_criteria
)

# Rectification
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    mtxL, distL, mtxR, distR,
    grayL.shape[::-1], R, T,
    alpha=-1  # -1 = przycięcie, 0 = brak czarnych obszarów, 1 = pełne widzenie
)

# Zapisz parametry kalibracji
np.savez("stereo_calib_data.npz",
         mtxL=mtxL, distL=distL, mtxR=mtxR, distR=distR,
         R=R, T=T, E=E, F=F,
         R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
         validPixROI1=validPixROI1, validPixROI2=validPixROI2)

# Wyświetl wyniki
print("\nKalibracja zakończona pomyślnie!")
print("Błąd reprojekcji stereo:", ret)
print("\nMacierz rotacji (R):\n", R)
print("\nWektor translacji (T):\n", T)
print("\nMacierz fundamentalna (F):\n", F)

# Wizualizacja rectification (dla pierwszego obrazu)
imgL = cv2.imread(images_left[0])
imgR = cv2.imread(images_right[0])

# Mapy transformacji dla rectification
mapL1, mapL2 = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, grayL.shape[::-1], cv2.CV_16SC2)
mapR1, mapR2 = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, grayR.shape[::-1], cv2.CV_16SC2)

rectifiedL = cv2.remap(imgL, mapL1, mapL2, cv2.INTER_LINEAR)
rectifiedR = cv2.remap(imgR, mapR1, mapR2, cv2.INTER_LINEAR)

# Połącz obrazy rectified dla wizualizacji
combined = np.hstack((rectifiedL, rectifiedR))

# Narysuj linie do weryfikacji rectification
for y in range(0, combined.shape[0], 30):
    cv2.line(combined, (0, y), (combined.shape[1], y), (0, 255, 0), 1)

cv2.imshow("Rectified Images (linie powinny się pokrywać)", combined)
cv2.waitKey(3000)
cv2.destroyAllWindows()