"""
Script tạo file TypeScript mapping cho breed images
"""

import os
import json

breeds_dir = r"D:\Dog\dog-breed-app\assets\images\breeds"
output_file = r"D:\Dog\dog-breed-app\assets\breedImages.ts"

# Lấy danh sách tất cả ảnh
image_files = [f for f in os.listdir(breeds_dir) if f.endswith('.jpg')]
breed_names = [f.replace('.jpg', '') for f in image_files]

# Tạo nội dung file TypeScript
content = """// Auto-generated file - DO NOT EDIT MANUALLY
// This file maps breed names to their image require statements

export const breedImages: { [key: string]: any } = {
"""

for breed in sorted(breed_names):
    content += f"  '{breed}': require('./images/breeds/{breed}.jpg'),\n"

content += "};\n"

# Ghi file
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"✓ Đã tạo file {output_file}")
print(f"✓ Tổng số: {len(breed_names)} giống chó")
