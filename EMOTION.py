import cv2
from deepface import DeepFace

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture image")
        break

    try:
        # Analyze emotion
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        # Get dominant emotion
        emotion = result[0]['dominant_emotion']

        # Display emotion on screen
        cv2.putText(frame,
                    f"Emotion: {emotion}",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

    except Exception as e:
        print("Error:", e)

    # Show webcam
    cv2.imshow("Emotion Detection", frame)

    # Quit with q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()