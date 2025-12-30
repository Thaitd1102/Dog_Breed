
import os

file_path = r"d:\Dog\cho\cho\dog-recognition\assets\models\tfjs_model\model.json"

if os.path.exists(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Step 1: Replace depthwise_weights with depthwise_kernel
    new_content = content.replace('depthwise_weights', 'depthwise_kernel')
    
    # Step 2: Remove MobilenetV2/ prefix
    new_content = new_content.replace('MobilenetV2/', '')
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"Successfully processed {file_path}")
else:
    print(f"File not found: {file_path}")
