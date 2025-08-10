Eye Dilation Detection System
This project is a real-time eye and pupil detection system built using Python and OpenCV. It detects eyes, measures pupil size (dilation), and issues warnings if eyes remain closed for more than 3 seconds — useful for driver drowsiness detection or human-computer interaction research.

Features
Detects eyes and faces using Haar Cascade classifiers

Measures pupil diameter in real-time

Detects prolonged eye closure (>3 seconds)

Displays a blinking red warning on the screen when eyes remain closed

Requirements
Python 3.x

OpenCV

NumPy

Install dependencies:

pip install opencv-python numpy
How It Works
Captures video from the webcam.

Detects eyes and face using Haar Cascade classifiers.

Tracks pupil dilation by detecting the largest contour in the eye region.

Issues a warning if eyes remain closed for more than 3 seconds.

Running the Project
Clone the repository.

Run the script:
python main.py
Press q to exit the program.
