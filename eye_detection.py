import cv2
import numpy as np

def detect_pupil(eye_frame):

    blur = cv2.GaussianBlur(eye_frame,(7,7),0)

    _,thresh = cv2.threshold(blur,30,255,cv2.THRESH_BINARY_INV)

    contours,_ = cv2.findContours(
        thresh,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    pupil_radius = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 50:

            (x,y),radius = cv2.minEnclosingCircle(cnt)

            pupil_radius = radius

            return int(radius), thresh

    return pupil_radius, thresh



def start_eye_detection():

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    cap = cv2.VideoCapture(0)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray,1.3,5)

        left_radius = 0
        right_radius = 0

        for (x,y,w,h) in faces:

            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            eyes = eye_cascade.detectMultiScale(roi_gray)

            eye_index = 0

            for (ex,ey,ew,eh) in eyes:

                eye_frame = roi_gray[ey:ey+eh, ex:ex+ew]

                radius, thresh = detect_pupil(eye_frame)

                cv2.rectangle(
                    roi_color,
                    (ex,ey),
                    (ex+ew,ey+eh),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    roi_color,
                    f"Radius:{radius}",
                    (ex,ey-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    1
                )

                if eye_index == 0:
                    left_radius = radius
                else:
                    right_radius = radius

                eye_index += 1

                cv2.imshow("Pupil Threshold",thresh)

                if eye_index >= 2:
                    break


        abnormal = False

        if left_radius > 0 and right_radius > 0:

            diff = abs(left_radius - right_radius)

            if diff > 5:
                abnormal = True


        if abnormal:

            cv2.putText(
                frame,
                "Possible Abnormal Eye Condition",
                (30,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                3
            )

        else:

            cv2.putText(
                frame,
                "Eyes Normal",
                (30,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                3
            )


        cv2.imshow("Eye Abnormality Detection",frame)

        if cv2.waitKey(1) == 27:
            break


    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_eye_detection()