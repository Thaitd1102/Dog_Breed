# Dog Breed Identifier

Ứng dụng mobile nhận diện giống chó sử dụng Deep Learning (MobileNetV2) và React Native.

## 📋 Mô tả

- **Model**: MobileNetV2 với Transfer Learning (Feature Extraction)
- **Dataset**: Kaggle Dog Breed Identification (10,777 images, 120 breeds)
- **Validation Accuracy**: 83.18%
- **Mobile Framework**: React Native + Expo
- **On-device Inference**: TensorFlow.js

## 🏗️ Cấu trúc Project

```
Dog/
├── dog_breed_identifier.ipynb    # Training notebook
├── dog_breed_classifier.h5       # Model đã train (không push lên git)
├── labels.csv                    # Labels 120 giống chó
├── train/                        # Dataset training images (không push)
├── test/                         # Dataset test images (không push)
├── tfjs_model_final/             # Model đã convert TensorFlow.js (không push)
│
├── Python Scripts:
│   ├── convert_model.py          # Convert H5 → TensorFlow.js
│   ├── convert_to_graph_model.py # Convert sang graph model
│   ├── reconvert_model.py        # Reconvert với config khác
│   ├── fix_model_json.py         # Fix model.json issues
│   ├── create_breed_mapping.py   # Tạo dogBreedMapping.json
│   ├── extract_breed_images.py   # Extract ảnh đại diện 120 breeds
│   ├── generate_breed_images_map.py  # Generate breedImages.ts
│   ├── dog_breed_test.py         # Test model
│   └── testdata.py               # Test data loading
│
└── dog-breed-app/                # React Native App
    ├── app/                      # Screens (Expo Router)
    │   ├── (tabs)/
    │   │   ├── index.tsx         # Home screen
    │   │   ├── scan.tsx          # Camera + Prediction
    │   │   ├── breeds.tsx        # Database 120 giống
    │   │   ├── history.tsx       # Lịch sử quét
    │   │   └── profile.tsx       # Profile user
    │   ├── breed-detail.tsx      # Chi tiết giống chó
    │   └── result.tsx            # Kết quả nhận diện
    ├── assets/
    │   ├── images/breeds/        # 120 ảnh đại diện breeds
    │   ├── dogBreedDescriptions.json  # Mô tả chi tiết 120 breeds
    │   ├── dogBreedMapping.json  # Mapping index → breed info
    │   └── models/tfjs_model_final/   # Model TensorFlow.js
    ├── components/               # React components
    ├── services/
    │   └── dogBreedService.ts    # Service load model & predict
    └── types/
        └── index.ts              # TypeScript types
```

## 🚀 Cài đặt

### 1. Clone Repository

```bash
git clone <repository-url>
cd Dog
```

### 2. Setup Python Environment

```bash
# Tạo virtual environment
python -m venv myenv

# Activate (Windows)
myenv\Scripts\activate

# Activate (Linux/Mac)
source myenv/bin/activate

# Install dependencies
pip install tensorflow==2.12.0 tensorflowjs jupyter numpy pandas matplotlib scikit-learn opencv-python Pillow
```

### 3. Download Dataset

Download từ Kaggle: [Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification)

Giải nén vào thư mục project:
- `train/` - Training images
- `test/` - Test images
- `labels.csv` - Labels

### 4. Setup React Native App

```bash
cd dog-breed-app
npm install
```

## 🎓 Training Model

### 1. Mở Jupyter Notebook

```bash
# Activate Python environment trước
myenv\Scripts\activate

# Start Jupyter
jupyter notebook dog_breed_identifier.ipynb
```

### 2. Chạy các cells theo thứ tự

- Cell 1-10: Import libraries, load data
- Cell 11-20: Preprocess data, augmentation
- Cell 21-30: Build model, compile, train
- Cell 31-40: Evaluate, save model

**Kết quả training:**
- 21 epochs (EarlyStopping patience=10)
- Validation accuracy: 83.18%
- Training time: ~35 phút
- Output: `dog_breed_classifier.h5`

### 3. Convert Model sang TensorFlow.js

```bash
python convert_model.py
```

Output: `tfjs_model_final/` với `model.json` và weight files

### 4. Copy Model vào App

```bash
# Copy model vào assets
xcopy /E /I tfjs_model_final dog-breed-app\assets\models\tfjs_model_final
```

### 5. Extract Breed Images

```bash
# Extract 120 ảnh đại diện từ training set
python extract_breed_images.py

# Generate breedImages.ts mapping
python generate_breed_images_map.py

# Copy vào app
xcopy /E /I breed_images dog-breed-app\assets\images\breeds
```

## 📱 Chạy Mobile App

### Development Mode

```bash
cd dog-breed-app
npx expo start
```

Sau đó:
- Press `w` - Mở web browser
- Press `a` - Mở Android emulator
- Press `i` - Mở iOS simulator
- Scan QR code bằng Expo Go app trên điện thoại

### Build Production

```bash
# Android APK
npx expo build:android

# iOS IPA
npx expo build:ios
```

## 🧪 Test Model (Python)

```bash
# Activate environment
myenv\Scripts\activate

# Test với 1 ảnh
python dog_breed_test.py path/to/dog/image.jpg
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | 83.18% |
| Training Accuracy | 99.76% (overfitting) |
| Epochs | 21 |
| Model Size | ~14MB |
| Classes | 120 breeds |
| Dataset Size | 10,777 images |

## 🔑 Tính năng App

### 1. Home Screen
- Hiển thị thống kê: Tổng số giống, số lần quét
- 3 lịch sử quét gần nhất
- Quick actions: Scan, Browse Breeds

### 2. Scan Screen
- Camera realtime
- Chụp ảnh + dự đoán on-device
- Hiển thị kết quả inline: Breed name, confidence, origin, size, temperament
- Lưu vào lịch sử quét

### 3. Breeds Screen
- Database 120 giống chó
- Search by name
- Group by origin (optional)
- Navigate to detail

### 4. History Screen
- Lịch sử quét (lưu local với AsyncStorage)
- Hiển thị: Ảnh breed, tên, confidence, timestamp
- Tap để xem chi tiết

### 5. Profile Screen
- Thông tin user
- Settings
- About app

## 🛠️ Tech Stack

### Backend/ML
- Python 3.7+
- TensorFlow 2.12
- Keras
- TensorFlow.js Converter
- Jupyter Notebook

### Frontend
- React Native
- Expo SDK 54
- TypeScript
- Expo Router (file-based routing)
- AsyncStorage (local storage)

### ML Model
- MobileNetV2 (pre-trained ImageNet)
- Transfer Learning - Feature Extraction
- Input: 224x224x3 RGB images
- Output: 120 classes softmax

## 📝 Notes

### Model Limitations
- Overfitting: 16.58% gap giữa training (99.76%) và validation (83.18%)
- Chưa Fine-tuning base model layers
- Nhạy cảm với chất lượng ảnh, góc chụp, lighting
- 120 giống phổ biến, thiếu giống chó Việt Nam

### Improvement Ideas
- Fine-tuning base model layers → tăng accuracy lên 85-86%
- Augmentation nâng cao (rotation, zoom, cutout)
- Regularization (Dropout, L2) để giảm overfitting
- Expand dataset với giống chó địa phương
- Object detection cho nhiều chó trong 1 ảnh

## 📄 License

Educational project - Đồ án môn Học máy và Khai phá dữ liệu

## 👥 Contributors

- Trường Đức Thái (BIT220245)
- [Thêm tên thành viên khác nếu có]

## 📞 Contact

Email: [your-email]
GitHub: [your-github]
