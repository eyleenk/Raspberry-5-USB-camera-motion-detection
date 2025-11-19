from gpiozero import DistanceSensor
from time import sleep
import cv2
import os
from datetime import datetime
import smtplib
from email.message import EmailMessage

# --- GPIO setup ---
TRIG = 23
ECHO = 24
sensor = DistanceSensor(echo=ECHO, trigger=TRIG, max_distance=4)

# --- Camera setup ---
cap = cv2.VideoCapture(0)

# --- Output folder ---
folder = "videos"
os.makedirs(folder, exist_ok=True)

# --- Video writer ---
out = None
recording = False

# --- Object detection model (MobileNet SSD) ---
prototxt = os.path.expanduser("~/opencv-data/models/deploy.prototxt")
model = os.path.expanduser("~/opencv-data/models/mobilenet_iter_73000.caffemodel")
net = cv2.dnn.readNetFromCaffe(prototxt, model)

# Class labels for MobileNet SSD
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
           "sofa", "train", "tvmonitor"]

# --- Email settings ---
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
EMAIL_ADDRESS = "hobugreif@gmail.com"
EMAIL_PASSWORD = "rbxk ugpg arvj wdof"   # Gmail app password
TO_ADDRESS = "hobugreif@example.com"

def send_email_with_picture(image_path, detected_objects):
    msg = EmailMessage()
    msg["Subject"] = "Motion detected - Video started"
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = TO_ADDRESS

    # Build message body with detected objects
    if detected_objects:
        objects_str = ", ".join(detected_objects)
        msg.set_content(f"An object was detected within 100 cm.\nDetected: {objects_str}\nSee attached picture.")
    else:
        msg.set_content("An object was detected within 100 cm. See attached picture.")

    with open(image_path, "rb") as f:
        msg.add_attachment(f.read(), maintype="image", subtype="jpeg", filename=os.path.basename(image_path))

    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        server.send_message(msg)
    print(f"Notification email sent with {image_path}")

try:
    while True:
        dist_cm = sensor.distance * 100
        #print(f"Distance: {dist_cm:.2f} cm")

        ret, frame = cap.read()
        if not ret:
            continue

        # --- Object detection ---
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        net.setInput(blob)
        detections = net.forward()

        detected_objects = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:  # threshold
                idx = int(detections[0, 0, i, 1])
                label = CLASSES[idx] if idx < len(CLASSES) else "unknown"
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                (startX, startY, endX, endY) = box.astype("int")
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                y = startY - 15 if startY - 15 > 15 else startY + 15
                cv2.putText(frame, f"{label}: {confidence:.2f}", (startX, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                detected_objects.append(label)

        cv2.imshow("Kaamera", frame)

        # --- Recording logic ---
        if dist_cm < 100 and detected_objects:
            if not recording:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(folder, f"video_{timestamp}.avi")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(filename, fourcc, 20.0,
                                      (frame.shape[1], frame.shape[0]))
                recording = True
                print(f"Started recording: {filename}")

                # Save snapshot and send email with detected objects
                snapshot = os.path.join(folder, f"snapshot_{timestamp}.jpg")
                cv2.imwrite(snapshot, frame)
                send_email_with_picture(snapshot, detected_objects)

            out.write(frame)

        else:
            if recording:
                recording = False
                out.release()
                out = None
                print("Stopped recording")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        sleep(0.05)

except KeyboardInterrupt:
    print("Measurement stopped by user")

finally:
    if recording and out is not None:
        out.release()
    cap.release()
    cv2.destroyAllWindows()
