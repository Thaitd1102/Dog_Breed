import pandas as pd
import json

# Load labels và tạo mapping
df = pd.read_csv('labels.csv')

# Tạo mapping từ index tới breed name
breed_mapping = {}
for index, breed_name in enumerate(df['breed'].unique()[:120]):
    breed_mapping[index] = breed_name

# Export ra JSON cho React Native
with open('cho/dog-recognition/assets/dogBreedMapping.json', 'w') as f:
    json.dump(breed_mapping, f, indent=2)

print(f"✅ Created mapping for {len(breed_mapping)} dog breeds")
print(f"Sample breeds: {list(breed_mapping.values())[:5]}")