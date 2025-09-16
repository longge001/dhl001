from ultralytics import YOLO

# Load a COCO-pretrained YOLOv8n model
model = YOLO("./results/hat_det2/weights/best.pt")

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs

# Run inference with the YOLOv8n model on the 'bus.jpg' image
results = model(source="./data/hat.png",save=True)