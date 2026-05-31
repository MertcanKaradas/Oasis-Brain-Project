import os
import glob
import logging
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
from scipy.ndimage import zoom, gaussian_filter
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from concurrent.futures import ProcessPoolExecutor, as_completed

# Loglama ayarları (Bozuk dosyaları atlamak ve kaydetmek için)
logging.basicConfig(filename='preprocessing_log.txt', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

def extract_brain_mask(volume):
    """
    Extracts the brain mask using intensity thresholding and morphological operations.
    """
    tissue_voxels = volume[volume > 0]
    if len(tissue_voxels) == 0:
        return np.ones_like(volume, dtype=bool)

    threshold = np.mean(tissue_voxels)
    binary_mask = volume > threshold
    
    eroded = ndimage.binary_erosion(binary_mask, iterations=3)
    
    labeled_array, num_features = ndimage.label(eroded)
    if num_features == 0:
         return binary_mask
         
    component_sizes = np.bincount(labeled_array.ravel())
    component_sizes[0] = 0 
    largest_component_id = component_sizes.argmax()
    
    brain_mask = labeled_array == largest_component_id
    
    brain_mask = ndimage.binary_dilation(brain_mask, iterations=3)
    brain_mask = ndimage.binary_fill_holes(brain_mask)
    
    return brain_mask

def crop_to_bounding_box(volume, mask):
    """
    Crops the 3D volume to the bounding box of the true values in the binary mask.
    """
    coords = np.array(np.nonzero(mask))
    if coords.size == 0:
        return volume
        
    min_coords = coords.min(axis=1)
    max_coords = coords.max(axis=1)
    
    return volume[
        min_coords[0]:max_coords[0]+1,
        min_coords[1]:max_coords[1]+1,
        min_coords[2]:max_coords[2]+1
    ]

def load_and_preprocess_mri(file_path, target_shape=(128, 128, 128)):
    """
    MR dosyasını yükler, kafatasını filtreler (skull stripping), 
    beyne göre kırpar (cropping), boyutlandırır, gürültüyü azaltır
    ve sadece beyin dokusunu normalize eder.
    """
    try:
        # 1. Yükleme
        mri = nib.load(file_path)
        volume = mri.get_fdata()
        
        if volume.ndim > 3:
            volume = volume[..., 0]
            
        # 2. Kafatası Sıyırma (Skull Stripping)
        brain_mask = extract_brain_mask(volume)
        volume_stripped = volume * brain_mask
        
        # 3. Kırpma (Bounding Box Cropping)
        volume_cropped = crop_to_bounding_box(volume_stripped, brain_mask)
        
        # 4. Yeniden Boyutlandırma (Volume Standardization)
        current_shape = volume_cropped.shape
        factors = (
            target_shape[0] / current_shape[0],
            target_shape[1] / current_shape[1],
            target_shape[2] / current_shape[2]
        )
        volume_resampled = zoom(volume_cropped, factors, order=1)
        
        # 5. Gürültü Azaltma (Noise Reduction)
        volume_smoothed = gaussian_filter(volume_resampled, sigma=0.5)
        
        # 6. Maske Tabanlı Normalizasyon (Sadece beyini 0-1 aralığına çek)
        tissue_pixels = volume_smoothed[volume_smoothed > 0]
        if len(tissue_pixels) > 0:
            min_val = np.min(tissue_pixels)
            max_val = np.max(tissue_pixels)
            if max_val - min_val > 0:
                volume_normalized = np.zeros_like(volume_smoothed)
                mask_resampled = volume_smoothed > 0
                volume_normalized[mask_resampled] = (
                    (volume_smoothed[mask_resampled] - min_val) / (max_val - min_val)
                )
            else:
                volume_normalized = volume_smoothed
        else:
            volume_normalized = volume_smoothed
            
        return volume_normalized.astype(np.float32)

    except Exception as e:
        import traceback
        logging.error(f"Hata! Dosya islenemedi: {file_path} - Detay: {e}\\n{traceback.format_exc()}")
        return None

def process_and_save_subject(data_row, source_dir, output_dir, target_shape):
    """
    Tek bir deneği (subject) isler ve .npy olarak klasöre kaydeder.
    """
    subj_id = data_row['ID']
    label = data_row['Label_Name']
    split = data_row['Split']
    
    # MR dosyasini klasorlerde arama
    search_pattern_nii = os.path.join(source_dir, f"*{subj_id}*", "**", "*.nii*") 
    files = glob.glob(search_pattern_nii, recursive=True)
    
    # Eger .nii yoksa .img ve .hdr formatlarina bak
    if not files:
        search_pattern_img = os.path.join(source_dir, f"*{subj_id}*", "**", "*.img")
        files = glob.glob(search_pattern_img, recursive=True)
        search_pattern_hdr = os.path.join(source_dir, f"*{subj_id}*", "**", "*.hdr")
        files.extend(glob.glob(search_pattern_hdr, recursive=True))

    if not files:
        msg = f"{subj_id} icin MR dosyasi bulunamadi!"
        logging.warning(msg)
        return False, msg
        
    mri_file = files[0] # Eslesen ilk dosyayi al
    
    volume_preprocessed = load_and_preprocess_mri(mri_file, target_shape)
    
    if volume_preprocessed is None:
        return False, f"{mri_file} islenirken basarisiz oldu."
        
    # Output dizini olustur (Orn: /content/oasis_3d/train/Demented)
    save_dir = os.path.join(output_dir, split, label)
    os.makedirs(save_dir, exist_ok=True)
    
    # (128, 128, 128) boyutundaki matrisi .npy olarak kaydet
    save_path = os.path.join(save_dir, f"{subj_id}.npy")
    np.save(save_path, volume_preprocessed)
    
    return True, f"{subj_id} basariyla islendi."

def build_pipeline(csv_path, source_dir, output_dir="/content/oasis_3d", target_shape=(128, 128, 128)):
    # 1. CSV'den veriyi Okuma
    if not os.path.exists(csv_path):
        print(f"HATA: {csv_path} adinda bir CSV dosyasi bulunamadi!")
        return
        
    df = pd.read_csv(csv_path)
    
    # ID ve CDR (Clinical Dementia Rating) sütunlarını kontrol etme
    id_col = 'ID' if 'ID' in df.columns else 'Subject ID' if 'Subject ID' in df.columns else None
    if not id_col or 'CDR' not in df.columns:
        print("HATA: CSV icinde 'ID' (veya Subject ID) ve 'CDR' sutunlari bulunamadi!")
        print(f"Mevcut sutunlar: {df.columns.tolist()}")
        return
    
    # ID adını standartla
    if id_col != 'ID':
        df.rename(columns={id_col: 'ID'}, inplace=True)
        
    # CDR eksik olan hastalari atma (etiketsiz veriler egitimde kullanilamaz)
    df = df.dropna(subset=['CDR'])
    
    # Etiket Olusturma: CDR = 0 -> NonDemented, CDR > 0 -> Demented
    df['Label'] = df['CDR'].astype(float).apply(lambda x: 1 if x > 0 else 0)
    df['Label_Name'] = df['Label'].apply(lambda x: 'Demented' if x == 1 else 'NonDemented')
    
    print(f"Isleme alinacak toplam veri: {len(df)}")
    print(f"Sinif Daqilimi:\n{df['Label_Name'].value_counts()}")
    
    # 2. Train-Val-Test Stratified Split (Önerilen: %70-15-15)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df['Label'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['Label'], random_state=42)
    
    train_df = train_df.copy(); train_df['Split'] = 'train'
    val_df = val_df.copy(); val_df['Split'] = 'val'
    test_df = test_df.copy(); test_df['Split'] = 'test'
    
    process_df = pd.concat([train_df, val_df, test_df])
    
    # 3. Class Imbalance (Sinif Dengesizligi) icin agirlik hesabi
    classes = np.unique(train_df['Label'])
    y_train = train_df['Label'].values
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = {classes[i]: weights[i] for i in range(len(classes))}
    
    print("\n[BILGI] CNN modeliniz icin hesaplanan Class Weights (Egitim Kaybi/Loss icin):")
    print(f"NonDemented (0): {class_weights.get(0, 1.0):.4f}")
    print(f"Demented (1): {class_weights.get(1, 1.0):.4f}\n")
    
    # 4. Multiprocessing Kullanarak Paralel Isleme
    # Bilgisayardaki CPU cekirdek sayisina gore max worker belirlenir
    max_workers = os.cpu_count() or 4
    print(f"{max_workers} islemci cekirdegi ile paralel on isleme basliyor...\n")
    
    success_count = 0
    fail_count = 0
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for _, row in process_df.iterrows():
            futures.append(
                executor.submit(process_and_save_subject, row, source_dir, output_dir, target_shape)
            )
            
        for future in as_completed(futures):
            success, msg = future.result()
            if success:
                success_count += 1
            else:
                fail_count += 1
                print(msg)
                
    print("\n------ ISLEMLER TAMAMLANDI ------")
    print(f"Basariyla islenen MR dosyasi: {success_count}")
    print(f"Atlanan/Bozuk dosya sayisi: {fail_count} (Detaylar icin preprocessing_log.txt dosyasina bakin)")

if __name__ == "__main__":
    # DIKKAT: Lutfen gercek dizinlerinizi asagiya kopyalayin
    CSV_DOSYASI = "oasis_cross-sectional.csv" 
    HAM_MR_KLASORU = "./raw_data" # MR klasorlerinin ana dizini
    CIKTI_KLASORU = "/content/oasis_3d" 
    
    build_pipeline(CSV_DOSYASI, HAM_MR_KLASORU, CIKTI_KLASORU)
