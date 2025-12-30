"""
Script để chọn 1 ảnh đại diện cho mỗi giống chó từ thư mục train
và copy vào thư mục assets của React Native app
"""

import os
import shutil
import csv
from collections import defaultdict
import random

# Đường dẫn
train_dir = r"D:\Dog\train"
labels_csv = r"D:\Dog\dog-breed-app\assets\labels.csv"
output_dir = r"D:\Dog\dog-breed-app\assets\images\breeds"

# Tạo thư mục output nếu chưa tồn tại
os.makedirs(output_dir, exist_ok=True)

# Đọc labels.csv
print("Đang đọc labels.csv...")
breed_images = defaultdict(list)

with open(labels_csv, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        image_id = row['id']
        breed = row['breed']
        breed_images[breed].append(image_id)

print(f"Tìm thấy {len(breed_images)} giống chó")

# Chọn 1 ảnh cho mỗi giống
print("\nĐang chọn và copy ảnh...")
copied_count = 0
failed_breeds = []

for breed, image_ids in sorted(breed_images.items()):
    # Chọn ảnh đầu tiên (hoặc random nếu muốn)
    # selected_id = random.choice(image_ids)  # Chọn random
    selected_id = image_ids[0]  # Chọn ảnh đầu tiên
    
    source_file = os.path.join(train_dir, f"{selected_id}.jpg")
    dest_file = os.path.join(output_dir, f"{breed}.jpg")
    
    if os.path.exists(source_file):
        shutil.copy2(source_file, dest_file)
        copied_count += 1
        print(f"✓ {breed}: {selected_id}.jpg")
    else:
        failed_breeds.append(breed)
        print(f"✗ {breed}: Không tìm thấy {source_file}")

print(f"\n{'='*60}")
print(f"Hoàn thành!")
print(f"Đã copy: {copied_count} ảnh")
print(f"Thất bại: {len(failed_breeds)} giống")

if failed_breeds:
    print(f"\nCác giống thất bại:")
    for breed in failed_breeds:
        print(f"  - {breed}")

print(f"\nẢnh đã được lưu vào: {output_dir}")
