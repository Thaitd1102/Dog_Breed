import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import pandas as pd
import os

# Thiết lập để TensorFlow chỉ sử dụng CPU (nếu bạn gặp cảnh báo về GPU)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Đường dẫn đến các tệp mô hình YOLOv3
yolo_cfg = 'yolov3.cfg'
yolo_weights = 'yolov3.weights'
coco_names = 'coco.names'

# Đường dẫn tới tệp labels.csv
labels_csv = 'labels.csv'

# Tải lớp tên của COCO dataset
with open(coco_names, 'r') as f:
    classes = f.read().strip().split('\n')

# Tải mô hình YOLOv3
net = cv2.dnn.readNetFromDarknet(yolo_cfg, yolo_weights)
# Nếu bạn có GPU CUDA và muốn sử dụng nó với OpenCV DNN, bỏ comment hai dòng sau
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# Tải mô hình phân loại giống chó đã lưu
breed_model = tf.keras.models.load_model('dog_breed_classifier.h5', custom_objects={'KerasLayer': hub.KerasLayer})

# Đọc file labels.csv và tạo danh sách các giống chó
labels = pd.read_csv(labels_csv)
unique = labels['breed'].unique()
unique.sort()  # Sắp xếp danh sách nếu cần

# Danh sách các giống chó (unique labels)
breed_labels = unique

# Ngưỡng độ tin cậy cho YOLOv3
confidence_threshold_yolo = 0.6  # Tăng từ 0.5 lên 0.6

# Hàm tiền xử lý ảnh cho mô hình phân loại
def preprocess_image(image):
    try:
        image = cv2.resize(image, (224, 224))
        image = image / 255.0  # Chuẩn hóa
        image = np.expand_dims(image, axis=0)
        return image
    except Exception as e:
        print(f"Lỗi trong hàm preprocess_image: {e}")
        return None

# Mở camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Không thể mở camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Không thể đọc khung hình từ camera.")
        break

    height, width, _ = frame.shape

    # Tạo blob cho YOLO
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)

    # Lấy tên các layer output
    output_layers_names = net.getUnconnectedOutLayersNames()
    layerOutputs = net.forward(output_layers_names)

    boxes = []
    confidences = []
    class_ids = []

    # Duyệt qua mỗi detection
    for output in layerOutputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if class_id >= len(classes):
                continue  # Bỏ qua nếu class_id vượt quá danh sách lớp
            if classes[class_id] == 'dog' and confidence > confidence_threshold_yolo:
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # Tọa độ bounding box
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                # Kiểm tra kích thước bounding box
                min_box_size = 50  # Kích thước tối thiểu
                max_box_size = 500  # Kích thước tối đa
                if w < min_box_size or h < min_box_size or w > max_box_size or h > max_box_size:
                    continue  # Bỏ qua bounding box không hợp lệ

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Áp dụng Non-Max Suppression để loại bỏ các box trùng lặp
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=confidence_threshold_yolo, nms_threshold=0.4)

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]

            # Cắt phần ảnh chứa chó
            crop_img = frame[y:y+h, x:x+w]
            if crop_img.size == 0:
                continue

            # Tiền xử lý ảnh cho mô hình phân loại
            input_img = preprocess_image(crop_img)
            if input_img is None:
                continue

            # Dự đoán giống chó
            preds = breed_model.predict(input_img)
            probs = preds[0] * 100  # Chuyển sang phần trăm

            # Lấy các chỉ số dự đoán sắp xếp từ cao đến thấp
            sorted_indices = probs.argsort()[::-1]

            # Lấy top 3 giống chó có độ tin cậy trên 75%
            top_indices = [idx for idx in sorted_indices if probs[idx] >= 75][:3]

            if len(top_indices) > 0:
                top_breeds = [breed_labels[idx] for idx in top_indices]
                top_confidences = [probs[idx] for idx in top_indices]

                # Tạo chuỗi hiển thị
                text = ''
                for b, conf in zip(top_breeds, top_confidences):
                    text += f'{b}: {conf:.2f}%\n'

                # Hiển thị trên khung hình (chia thành nhiều dòng)
                y0 = y - 10
                for idx, line in enumerate(text.strip().split('\n')):
                    y_i = y0 - idx*20
                    cv2.putText(frame, line, (x, y_i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                # Không hiển thị nếu không có giống chó nào trên 75%
                pass

            # Vẽ bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    else:
        pass  # Không phát hiện được đối tượng nào

    # Hiển thị khung hình
    cv2.imshow('Dog Breed Detection', frame)

    # Nhấn 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên
cap.release()
cv2.destroyAllWindows()
