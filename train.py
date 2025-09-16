import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("./_cfg/yolov8n.yaml")

    results = model.train(
        data="./_cfg/mydata.yaml",
        epochs=25,                           #训练的轮数
        imgsz=640,                           #输入图片的大小
        batch=12,                            #每个batch的图片数量
        project="./results",                 #保存训练结果的文件夹
        name="hat_det",                      #保存模型的文件夹名称
        device="cuda",                       #使用GPU训练，设置为"cpu"则使用CPU
        save_period=5,                       #每5个epoch保存一次模型
        lr0=0.01,                           #初始学习率
        pretrained=False,                   #是否使用预训练模型
        amp=True,                          #自动混合精度训练
        workers=0                          #多线程加载数据，0表示不使用多线程
    )