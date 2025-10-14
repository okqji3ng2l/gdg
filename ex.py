from typing import Tuple, List, Dict, Any
import cv2
import numpy as np

# Try to import ultralytics YOLO, fallback to basic OpenCV if not available
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠ ultralytics not found. Install with: pip install ultralytics")


class ObjectDetector:
    """Object detector using Ultralytics YOLO (auto-downloads model)."""
    
    # COCO 80 class labels (YOLO supports all these classes)
    CLASSES = [
        "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", 
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", 
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", 
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", 
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", 
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", 
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", 
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", 
        "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", 
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", 
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", 
        "toothbrush"
    ]
    
    # Generate random colors for each class
    COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
    
    def __init__(self, confidence_threshold: float = 0.5, model_name: str = "yolov8n.pt") -> None:
        """
        Initialize the object detector.
        
        Args:
            confidence_threshold: Minimum confidence threshold for detection (0-1).
            model_name: YOLO model to use. Options:
                - 'yolov8n.pt' (nano, fastest, ~6MB)
                - 'yolov8s.pt' (small, ~22MB)
                - 'yolov8m.pt' (medium, ~50MB)
                - 'yolov8l.pt' (large, ~87MB)
                - 'yolov8x.pt' (xlarge, most accurate, ~136MB)
        
        Note:
            Model will be automatically downloaded on first use.
        """
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_name = model_name
        
        if YOLO_AVAILABLE:
            try:
                print(f"Loading {model_name} model...")
                self.model = YOLO(model_name)
                print(f"✓ {model_name} loaded successfully (auto-downloaded if needed)")
            except Exception as e:
                print(f"⚠ Error loading YOLO model: {e}")
                print("  Using fallback detection")
                self.model = None
        else:
            print("⚠ ultralytics not available, using fallback detection")
            print("  To use YOLO detection, install: pip install ultralytics")
    
    
    def detect_objects(
        self, 
        frame: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Detect objects in the given frame using Ultralytics YOLO.
        
        Args:
            frame: Input image frame in BGR format.
        
        Returns:
            Tuple containing:
                - Annotated frame with bounding boxes and labels
                - List of detection dictionaries with keys:
                  'class_name', 'confidence', 'bbox' (x1, y1, x2, y2)
        """
        if self.model is None:
            # Fallback: Use simple color-based detection
            return self._detect_with_fallback(frame)
        
        try:
            # Use Ultralytics YOLO for detection
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            # Process detections
            detected_objects = []
            annotated_frame = frame.copy()
            
            # Get the first result (single image)
            result = results[0]
            
            # Extract boxes, classes, and confidences
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for box, conf, class_id in zip(boxes, confidences, class_ids):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Get class name
                    if class_id < len(self.CLASSES):
                        class_name = self.CLASSES[class_id]
                        color = tuple(map(int, self.COLORS[class_id]))
                    else:
                        class_name = f"class_{class_id}"
                        color = (
                            int(np.random.randint(0, 255)),
                            int(np.random.randint(0, 255)),
                            int(np.random.randint(0, 255))
                        )
                    
                    # Draw bounding box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label
                    label_text = f"{class_name}: {conf:.2%}"
                    (label_w, label_h), baseline = cv2.getTextSize(
                        label_text, 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        2
                    )
                    
                    # Ensure label is within frame bounds
                    label_y = max(y1, label_h + baseline + 5)
                    
                    # Draw label background
                    cv2.rectangle(
                        annotated_frame, 
                        (x1, label_y - label_h - baseline - 5), 
                        (x1 + label_w, label_y), 
                        color, 
                        -1
                    )
                    
                    # Draw label text
                    cv2.putText(
                        annotated_frame, 
                        label_text, 
                        (x1, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, 
                        (255, 255, 255), 
                        2
                    )
                    
                    # Store detection info
                    detected_objects.append({
                        'class_name': class_name,
                        'confidence': float(conf),
                        'bbox': (x1, y1, x2, y2)
                    })
            
            return annotated_frame, detected_objects
            
        except Exception as e:
            print(f"⚠ Detection error: {e}")
            return self._detect_with_fallback(frame)
    
    def _detect_with_fallback(
        self, 
        frame: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Fallback detection method using simple image processing.
        
        Args:
            frame: Input image frame in BGR format.
        
        Returns:
            Tuple containing annotated frame and empty detection list.
        """
        # Simple contour-based detection as fallback
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(
            edges, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        annotated_frame = frame.copy()
        detected_objects = []
        
        # Draw contours as a simple visualization
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            # Only show significant contours
            if area > 1000:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(
                    annotated_frame, 
                    (x, y), 
                    (x + w, y + h), 
                    (0, 255, 0), 
                    2
                )
                cv2.putText(
                    annotated_frame, 
                    f"Object {i+1}", 
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (0, 255, 0), 
                    2
                )
        
        return annotated_frame, detected_objects


def main() -> None:
    """Main function to run camera capture with object detection."""
    # Initialize camera
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()
    
    # Initialize object detector with YOLOv8n (nano - fastest, smallest)
    # Other options: 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'
    detector = ObjectDetector(confidence_threshold=0.5, model_name="yolov8n.pt")
    
    frame_count = 0
    print("\n" + "=" * 60)
    print("Camera Capture with Object Detection (Ultralytics YOLOv8)")
    print("=" * 60)
    print("Press 'q' to quit")
    print("Press 's' to save current frame")
    print("=" * 60 + "\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Cannot receive frame")
            break
        
        # Perform object detection
        annotated_frame, detections = detector.detect_objects(frame)
        
        # Update frame count and display info
        frame_count += 1
        
        # Display frame info and detection results
        info_text = f"Frame: {frame_count} | Objects: {len(detections)}"
        cv2.putText(
            annotated_frame,
            info_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        
        # Print detection results to console (every 30 frames to avoid spam)
        if frame_count % 30 == 0:
            print(f"\nFrame {frame_count}:")
            print(f"  Shape: {frame.shape}")
            print(f"  Detected {len(detections)} objects:")
            for i, obj in enumerate(detections, 1):
                print(f"    {i}. {obj['class_name']}: {obj['confidence']:.2%}")
            print("-" * 60)
        
        # Display the annotated frame
        cv2.imshow('Object Detection', annotated_frame)
        
        # Handle key presses
        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            filename = f"detected_frame_{frame_count}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"✓ Saved frame to {filename}")
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("\n✓ Camera capture ended")
    print(f"Total frames processed: {frame_count}")


if __name__ == "__main__":
    main()
