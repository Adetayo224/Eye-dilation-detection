import cv2
import numpy as np
import time

# Load Haar Cascade for eye detection
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize the camera
cap = cv2.VideoCapture(0)

# Variables to track eye closure time
eyes_closed = False
close_start_time = None
warning_displayed = False

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect face for warning display
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Detect eyes
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

    if len(eyes) == 0:  # If no eyes are detected, assume eyes are closed
        if not eyes_closed:  # Start the timer if eyes are closed
            eyes_closed = True
            close_start_time = time.time()
        else:
            # Check if eyes have been closed for more than 3 seconds
            elapsed_time = time.time() - close_start_time
            if elapsed_time > 3:
                # Toggle the red warning to make it blink
                warning_displayed = not warning_displayed
                if warning_displayed:
                    for (x, y, w, h) in faces:
                        # Draw a blinking red rectangle around the face
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 4)
                    cv2.putText(frame, "WARNING: Eyes closed!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        # Reset if eyes are detected
        eyes_closed = False
        warning_displayed = False

    # Draw rectangle around detected eyes and track pupil dilation
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

        # Extract the eye region
        eye_region = gray[ey:ey + eh, ex:ex + ew]

        # Process to find the pupil size (dilation)
        _, thresh = cv2.threshold(eye_region, 30, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Find the largest contour which should be the pupil
        if contours:
            pupil = max(contours, key=cv2.contourArea)
            (x, y), radius = cv2.minEnclosingCircle(pupil)
            pupil_diameter = radius * 2  # Measure diameter

            # Draw circle around the pupil
            cv2.circle(frame, (ex + int(x), ey + int(y)), int(radius), (255, 0, 0), 2)
            print("Pupil diameter:", pupil_diameter)

    # Display the resulting frame
    cv2.imshow('Eye Dilation Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# When everything is done, release the capture
cap.release()
cv2.destroyAllWindows()
