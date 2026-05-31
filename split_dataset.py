import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

excel_path = r"C:\Users\Administrator\Desktop\Oasis\oasis_longitudinal_demographics-8d83e569fa2e2d30.xlsx"
source_dir = r"C:\Users\Administrator\Desktop\Oasis\Processed_Oasis_3D"
output_dir = r"C:\Users\Administrator\Desktop\Oasis\Final_Dataset_3D"

# 1. Okuma ve temizleme (Read and clean)
df = pd.read_excel(excel_path)
df = df.dropna(subset=['CDR']) # CDR skoru olmayanlari dahil etmiyoruz.

# 2. Etiket belirleme (Label Generation)
# CDR > 0 ise Demented, degilse NonDemented
df['Label_Name'] = df['CDR'].astype(float).apply(lambda x: 'Demented' if x > 0 else 'NonDemented')

# 3. Stratified Split %70 Train, %15 Val, %15 Test
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df['Label_Name'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['Label_Name'], random_state=42)

# Kopya DataFrame uyarilarini onlemek icin
train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df['Split'] = 'train'
val_df['Split'] = 'val'
test_df['Split'] = 'test'

final_df = pd.concat([train_df, val_df, test_df])

print(f"Toplam {len(df)} gecerli/etiketli hasta/ziyaret bulundu.")
print("Veri dagilimi:")
print(f"Train: {len(train_df)}")
print(f"Val: {len(val_df)}")
print(f"Test: {len(test_df)}")

# 4. Dosyalari kopyalama (Copy Files)
success_count = 0
not_found_count = 0

for _, row in final_df.iterrows():
    mri_id = row['MRI ID']
    label = row['Label_Name']
    split = row['Split']
    
    src_file = os.path.join(source_dir, f"{mri_id}.npy")
    dst_folder = os.path.join(output_dir, split, label)
    dst_file = os.path.join(dst_folder, f"{mri_id}.npy")
    
    if os.path.exists(src_file):
        os.makedirs(dst_folder, exist_ok=True)
        # Using copy2 instead of move so the user keeps original preprocessed files just in case
        shutil.copy2(src_file, dst_file)
        success_count += 1
    else:
        not_found_count += 1
        print(f"UYARI: {src_file} bulunamadi!")

print("\n------ ISLEMLER TAMAMLANDI ------")
print(f"Basariyla kopyalanan dosya: {success_count}")
print(f"Bulunamayan dosya: {not_found_count}")
