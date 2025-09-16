from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("./_cfg/yolov8n.yaml")  # Load a YOLOv8 model configuration

    metrics = model.val(
        data="./_cfg/mydata.yaml",  # Path to the dataset configuration file
        imgsz=640,  # Input image size
        batch=16,  # Batch size
        conf=0.25,
        iou=0.6,
        workers=8,
        device="0",
        plots=True
    )

    print("map50-95:",metrics.box.map)
    print("mamp50:",metrics.box.map50)# IoU threshold for evaluation