import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

# ---------------------- Cấu Hình Môi Trường ----------------------

# Thiết lập để TensorFlow chỉ sử dụng CPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Đặt trước khi import TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'    # Ẩn các log không cần thiết

# ---------------------- Định Nghĩa Các Hàm ----------------------

def preprocess_image(image, target_size=(224, 224)):
    """
    Tiền xử lý ảnh cho mô hình phân loại.
    
    :param image: Ảnh đầu vào (NumPy array).
    :param target_size: Kích thước mong muốn sau khi resize.
    :return: Ảnh đã được tiền xử lý.
    """
    try:
        image = cv2.resize(image, target_size)
        image = image / 255.0  # Chuẩn hóa
        image = np.expand_dims(image, axis=0)
        return image
    except Exception as e:
        print(f"Lỗi trong hàm preprocess_image: {e}")
        return None

def find_image_file(image_folder, image_id, extensions=['.jpg', '.jpeg', '.png', '.bmp', '.tiff']):
    """
    Tìm tệp ảnh trong thư mục bằng cách thử các phần mở rộng khác nhau.
    
    :param image_folder: Thư mục chứa ảnh.
    :param image_id: ID của ảnh (không có phần mở rộng).
    :param extensions: Danh sách các phần mở rộng để thử.
    :return: Đường dẫn đầy đủ tới tệp ảnh nếu tìm thấy, ngược lại None.
    """
    for ext in extensions:
        filename = image_id + ext
        img_full_path = os.path.join(image_folder, filename)
        if os.path.isfile(img_full_path):
            return img_full_path
    return None

# ---------------------- Tải Mô Hình và Dữ Liệu ----------------------

# Đường dẫn tới các tệp

labels_csv = os.path.join('labels.csv')  # Đường dẫn tới labels.csv
image_folder = os.path.join('train')    # Thư mục chứa ảnh
model_path = os.path.join('dog_breed_classifier.h5')  # Đường dẫn tới mô hình

# Kiểm tra sự tồn tại của mô hình
if not os.path.isfile(model_path):
    print(f"Tệp mô hình không tồn tại tại đường dẫn: {model_path}")
    exit()

# Tải mô hình phân loại giống chó đã lưu
try:
    breed_model = tf.keras.models.load_model(model_path, custom_objects={'KerasLayer': hub.KerasLayer}, compile=False)
    print("Đã tải mô hình thành công.")
except Exception as e:
    print(f"Lỗi khi tải mô hình: {e}")
    exit()

# Kiểm tra sự tồn tại của tệp CSV
if not os.path.isfile(labels_csv):
    print(f"Tệp CSV không tồn tại tại đường dẫn: {labels_csv}")
    exit()

# Đọc file labels.csv và tạo danh sách các giống chó
try:
    labels = pd.read_csv(labels_csv)
    print("Đã đọc tệp CSV thành công.")
except Exception as e:
    print(f"Lỗi khi đọc tệp CSV: {e}")
    exit()

# Kiểm tra cấu trúc của DataFrame
if 'id' not in labels.columns or 'breed' not in labels.columns:
    print("Tệp CSV cần có các cột 'id' và 'breed'.")
    exit()

unique = labels['breed'].unique()
unique.sort()  # Sắp xếp danh sách nếu cần

# Danh sách các giống chó (unique labels)
breed_labels = unique
num_classes = len(breed_labels)

# Mapping từ breed label sang index
breed_to_index = {breed: idx for idx, breed in enumerate(breed_labels)}
index_to_breed = {idx: breed for breed, idx in breed_to_index.items()}

# ---------------------- Đánh Giá Mô Hình ----------------------

def evaluate_model(test_csv, image_folder, model, breed_labels, breed_to_index, index_to_breed):
    """
    Đánh giá mô hình phân loại giống chó và hiển thị Ma trận Nhầm Lẫn và ROC Curve.
    
    :param test_csv: Đường dẫn tới tệp CSV chứa đường dẫn ảnh và nhãn thực.
    :param image_folder: Thư mục chứa ảnh.
    :param model: Mô hình phân loại đã được tải.
    :param breed_labels: Danh sách các giống chó.
    :param breed_to_index: Từ điển chuyển đổi từ tên giống sang chỉ số.
    :param index_to_breed: Từ điển chuyển đổi từ chỉ số sang tên giống.
    """
    print("Bắt đầu đánh giá mô hình...")
    
    # Đọc dữ liệu kiểm tra
    try:
        test_data = pd.read_csv(test_csv)
        print("Đã đọc dữ liệu kiểm tra.")
    except Exception as e:
        print(f"Lỗi khi đọc dữ liệu kiểm tra: {e}")
        return
    
    # Kiểm tra cấu trúc của DataFrame
    if 'id' not in test_data.columns or 'breed' not in test_data.columns:
        print("Tệp CSV cần có các cột 'id' và 'breed'.")
        return

    test_images = test_data['id'].tolist()      # Cột 'id' không có phần mở rộng
    test_labels = test_data['breed'].tolist()
    
    y_true = []
    y_pred = []
    y_pred_prob = []
    
    print("Đang thực hiện dự đoán trên tập dữ liệu kiểm tra...")
    for img_id, true_label in zip(test_images, test_labels):
        # Tìm đường dẫn đầy đủ tới ảnh bằng cách thử các phần mở rộng khác nhau
        img_full_path = find_image_file(image_folder, img_id)
        
        if img_full_path is None:
            print(f"Không tìm thấy tệp ảnh cho ID: {img_id}")
            continue
        
        # Đọc ảnh
        img = cv2.imread(img_full_path)
        if img is None:
            print(f"Không thể đọc ảnh: {img_full_path}")
            continue
        
        # Tiền xử lý ảnh
        input_img = preprocess_image(img)
        if input_img is None:
            continue
        
        # Dự đoán
        try:
            preds = model.predict(input_img)
            predicted_index = np.argmax(preds, axis=1)[0]
            predicted_label = index_to_breed[predicted_index]
            
            y_true.append(true_label)
            y_pred.append(predicted_label)
            y_pred_prob.append(preds[0])  # Lưu xác suất cho ROC
        except Exception as e:
            print(f"Lỗi khi dự đoán ảnh {img_full_path}: {e}")
            continue
    
    if not y_true:
        print("Không có dữ liệu để đánh giá.")
        return
    
    # Chuyển đổi nhãn sang số để tính toán
    try:
        y_true_indices = [breed_to_index[label] for label in y_true]
        y_pred_indices = [breed_to_index[label] for label in y_pred]
    except KeyError as e:
        print(f"Lỗi khi chuyển đổi nhãn: {e}")
        return
    
    # In báo cáo phân loại
    print("\n--- Báo cáo Phân loại ---")
    print(classification_report(y_true, y_pred, target_names=breed_labels))
    
    # Tính Ma trận Nhầm Lẫn
    cm = confusion_matrix(y_true_indices, y_pred_indices)
    
    # Vẽ Ma trận Nhầm Lẫn
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=breed_labels,
                yticklabels=breed_labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    # Binarize các nhãn cho ROC
    y_true_binarized = label_binarize(y_true_indices, classes=range(num_classes))
    
    y_pred_prob = np.array(y_pred_prob)
    
    # Kiểm tra kích thước của y_pred_prob
    if y_pred_prob.shape[1] != num_classes:
        print("Kích thước của y_pred_prob không phù hợp với số lớp.")
        return
    
    # Tính ROC Curve và AUC cho từng lớp
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_binarized[:, i], y_pred_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Vẽ ROC Curve cho từng lớp
    plt.figure(figsize=(12, 10))
    colors = plt.cm.get_cmap('tab20', num_classes)
    for i in range(num_classes):
        plt.plot(fpr[i], tpr[i], color=colors(i),
                 label=f'ROC của {index_to_breed[i]} (AUC = {roc_auc[i]:0.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')  # Đường chéo
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right', fontsize='small', ncol=2)
    plt.tight_layout()
    plt.show()
    
    print("Hoàn thành đánh giá mô hình.")

# ---------------------- Chạy Đánh Giá ----------------------

if __name__ == "__main__":
    evaluate_model(
        test_csv=labels_csv,
        image_folder=image_folder,
        model=breed_model,
        breed_labels=breed_labels,
        breed_to_index=breed_to_index,
        index_to_breed=index_to_breed
    )
