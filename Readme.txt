POLISH:

Rozproszony system widzenia stereoskopowego oparty na 2 różnych metodach komunikacji bezprzewodowej (klasyczny TCP oraz MQTT) z wykorzystaniem techniki Klatkowego przesyłu danych (tzw. Plotter). 

Praca magisterska (nieskromnie powiem że obroniona na 5.0) ale też projekt hobbystyczny do rozwoju w przyszłości. Po okresie następnych 3 miesięcy udostępnię swoją pracę magisterską w której opisałem badania oraz schemat działania tego programu. 

LR:

Program dostosowany do działania w trybie 2 raspbery pi, 2 kamery i jeden serwer wykonawczy. Celem kalibracji obrazu z kamer należy wykonać X określonych zdjęć (najlepiej ponad 40 zdjęć w dobrze naświetlonym pomieszczeniu). Rozdzielczość dowolona w zależności od użytego sprzętu i kamer. Im wyższa tym gorzej działa stereoskopia w czasie rzeczywistym. Celem najlepszej kalibracji i najpłynniejszej stereoskopii polecam robić zdjęcia kalibracyjne w wyższej rozdzielczości a potem je skalować. Proszę pamiętać aby rozdzielczości były swoją wielokrotnością! 

Zdjęcia wykonywać należy programem PhotoCalibShot który synchronizuje obrazy z kamer celem uzyskania najlepszego efektu. Zdjęcia wykonujemy naciskając odpowiedni przycisk na klawiaturze. Polecam nakleić siatkę kalibracyjną na obudowę laptopa, musi być stabilna i sztywna.

Pliki kalibracyjne możecie uzyskać poszczególnymi skryptami:

1. Newcalib- bez wykrywania subpixelowego narożników, Prosty i szybki, daje jakieś efekty
2. newer_calibration - to samo, ale z subpixelowymi narożnikami i wyświetlaniem wykrywania narożników 
3. Calibration_tester - dubel z obu + testowanie. Bardziej do badań. 

Plik kalibracyjny należy umieścić w folderze projektu. 

Każdy plik "depth_map" to jeden z rodzajów komunikacji, przeplotu obrazów i sposobu pomiarów. Pliki z opisem "click" pokazują odległość po kliknięciu myszką na dany rejon. 

Raspberry Pi:
Po pobraniu i skonfigurowaniu odpowiednich bibliotek (mqtt, opencv, picamera, numpy) przekopiować pliki do folderu wykonywalnego. Pliki należy otwierać bezpośrednio na raspberry Pi. W zależności od updoobań, weźcie ten plik który pasuje do projektu i komendami w bashu zróbcie to jako skrypt wykonywalny od razu po bootcie systemu. Pamiętać o ustawieniu stałego adresu IP!!!!!

ENGLISH:

A distributed stereoscopic vision system based on two different wireless communication methods (classic TCP and MQTT), using a frame-based data transmission technique (the so-called Plotter).

This is my master’s thesis (I’ll immodestly add that I defended it with a 5.0), but also a hobby project to be developed further in the future. In about three months I will publish my thesis, in which I describe the research and the operational scheme of this program.

LR:

The program is designed to operate in a setup with 2 Raspberry Pis, 2 cameras, and one execution server. For camera image calibration, you must take X specified photos (preferably more than 40 photos in a well-lit environment). The resolution is optional and depends on the hardware and cameras used. The higher the resolution, the worse real-time stereoscopy performs. For the best calibration and smoothest stereoscopy, I recommend taking calibration photos at a high resolution and scaling them afterward. Please remember that the resolutions must be multiples of each other!

The photos must be taken using the PhotoCalibShot program, which synchronizes the camera images to achieve the best effect. You take pictures by pressing the appropriate keyboard key. I recommend sticking the calibration grid onto the laptop casing—it must be stable and rigid.

You can obtain calibration files with the following scripts:

Newcalib – without subpixel corner detection. Simple and fast; produces some results.

newer_calibration – same as above, but with subpixel corner detection and corner-detection preview.

Calibration_tester – includes both methods + testing. More suitable for research.

The calibration file must be placed in the project folder.

Each depth_map file corresponds to one type of communication, image interleaving method, or measurement approach. Files with the description "click" show the distance after clicking on a chosen area with the mouse.

Raspberry Pi:
After downloading and configuring the required libraries (MQTT, OpenCV, PiCamera, NumPy), copy the files into the executable folder. The files must be opened directly on the Raspberry Pi. Depending on your preferences, choose the file that fits your project and use Bash commands to make it an executable script that launches automatically on system boot. Remember to set a static IP address!!!