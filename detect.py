import cv2
import numpy as np

# --- PATHS TO MODEL FILES ---
weights_path = r"C:\Users\M.R Madhumidha\Desktop\cvip\assignment\assignment2\yolov3.weights"
config_path = r"C:\Users\M.R Madhumidha\Desktop\cvip\assignment\assignment2\yolov3.cfg"
names_path = r"C:\Users\M.R Madhumidha\Desktop\cvip\assignment\assignment2\coco.names"
image_path = r"C:\Users\M.R Madhumidha\Desktop\cvip\assignment\assignment2\horse.jpg"

# --- LOAD CLASS LABELS ---
with open(names_path, "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Random colors for each class
colors = np.random.uniform(0, 255, size=(len(classes), 3))

# --- LOAD YOLO MODEL ---
net = cv2.dnn.readNetFromDarknet(config_path, weights_path)

# --- LOAD IMAGE ---
image = cv2.imread(image_path)
(h, w) = image.shape[:2]

# --- PREPROCESS IMAGE ---
blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
net.setInput(blob)

# --- GET OUTPUT LAYER NAMES (compatible with all OpenCV versions) ---
layer_names = net.getLayerNames()
try:
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
except:
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]

# --- FORWARD PASS ---
layer_outputs = net.forward(output_layers)

# --- DETECTION RESULTS ---
boxes = []
confidences = []
class_ids = []

for output in layer_outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        if confidence > 0.5:  # Minimum confidence
            box = detection[0:4] * np.array([w, h, w, h])
            (centerX, centerY, width, height) = box.astype("int")

            x = int(centerX - (width / 2))
            y = int(centerY - (height / 2))

            boxes.append([x, y, int(width), int(height)])
            confidences.append(float(confidence))
            class_ids.append(class_id)

# --- NON-MAX SUPPRESSION (to remove duplicates) ---
indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

# --- DRAW DETECTIONS ---
if len(indexes) > 0:
    for i in indexes.flatten():
        (x, y) = (boxes[i][0], boxes[i][1])
        (w_box, h_box) = (boxes[i][2], boxes[i][3])
        color = [int(c) for c in colors[class_ids[i]]]
        label = f"{classes[class_ids[i]]}: {confidences[i]:.2f}"

        cv2.rectangle(image, (x, y), (x + w_box, y + h_box), color, 2)
        cv2.putText(image, label, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# --- SHOW AND SAVE OUTPUT ---
cv2.imshow("YOLO Object Detection", image)
cv2.imwrite(r"C:\Users\M.R Madhumidha\Desktop\cvip\assignment\assignment2\output.jpg", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
