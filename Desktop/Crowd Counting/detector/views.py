import cv2
import numpy as np
from PIL import Image
from django.shortcuts import render
from django.http import StreamingHttpResponse
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from ultralytics import YOLO

# Load YOLOv8 model once when Django starts
try:
    model = YOLO('yolov8m.pt')  # Use medium model for better accuracy
    print("YOLOv8 model loaded successfully")
except Exception as e:
    print(f"Error loading YOLOv8 model: {e}")
    model = None

# Define your index view
def index(request):
    return render(request, 'detector/index.html')

def about(request):
    return render(request, 'detector/about.html')

def upload_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']
        # Save the uploaded image temporarily
        file_name = default_storage.save('temp.jpg', ContentFile(image_file.read()))
        file_path = default_storage.path(file_name)

        # Process the image
        image = Image.open(file_path).convert('RGB')
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Use YOLO for person detection and counting
        count, percentage, _ = detect_persons(image)

        # Draw bounding boxes and text
        cv2.putText(image, f"Total People: {count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(image, f"Percentage: {percentage:.2f}%", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Resize to 640x640 for consistent output size
        image = cv2.resize(image, (640, 640))

        # Save the processed image
        processed_path = default_storage.path('processed.jpg')
        cv2.imwrite(processed_path, image)

        # Clean up temp file
        default_storage.delete(file_name)

        return render(request, 'detector/result.html', {'count': count, 'percentage': percentage, 'image_url': '/media/processed.jpg'})

    return render(request, 'detector/index.html')

def detect_persons(image):
    if model is None:
        return 0, 0.0

    # Run YOLO detection with adjusted thresholds for better accuracy in dense crowds
    results = model(image, classes=[0], conf=0.25, iou=0.5)  # Class 0 is person

    count = 0
    total_area = 0
    image_area = image.shape[0] * image.shape[1]

    for result in results:
        boxes = result.boxes
        count = len(boxes)
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            area = (x2 - x1) * (y2 - y1)
            total_area += area
            # Draw bounding box
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    # Calculate percentage as area covered by bounding boxes
    percentage = (total_area / image_area) * 100 if image_area > 0 else 0.0

    return count, percentage, results

# Generator to stream video frames
def generate_frames():
    cap = cv2.VideoCapture(0)  # Webcam 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            # Use YOLO for person detection on video frames
            count, percentage, results = detect_persons(frame)

            # Draw bounding boxes on video frame
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

            cv2.putText(frame, f"Total: {count}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, f"Percentage: {percentage:.2f}%", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    finally:
        cap.release()

def video_feed(request):
    return StreamingHttpResponse(generate_frames(),
                                 content_type='multipart/x-mixed-replace; boundary=frame')
