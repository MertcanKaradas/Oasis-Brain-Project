import os
import numpy as np
import random
from scipy import ndimage
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models.video as video_models

# ==========================================
# 1.VERİ ÇOĞALTIMI 
# ==========================================
def augment_3d(volume):
    
    if random.random() > 0.5:
        angle = random.uniform(-10, 10)
        volume = ndimage.rotate(volume, angle, axes=(1, 2), reshape=False, order=1, mode='nearest')
        
    if random.random() > 0.5:
        factor = random.uniform(0.8, 1.2)
        volume = np.clip(volume * factor, 0, 1)
        
    return volume

class HeavyBrainMRIDataset(Dataset):
    def __init__(self, data_dir, is_train=False):
        self.data_dir = data_dir
        self.is_train = is_train
        self.filepaths = []
        self.labels = []
        
        self.classes = sorted(os.listdir(data_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for cls_name in self.classes:
            cls_dir = os.path.join(data_dir, cls_name)
            if not os.path.isdir(cls_dir): continue
            for fname in os.listdir(cls_dir):
                if fname.endswith('.npy'):
                    self.filepaths.append(os.path.join(cls_dir, fname))
                    self.labels.append(self.class_to_idx[cls_name])
                    
    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        vol = np.load(self.filepaths[idx]) 
        
        if self.is_train:
            vol = augment_3d(vol)
            
        tensor_vol = torch.tensor(vol, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.float32)
        return tensor_vol, label_tensor, self.filepaths[idx]


# RESNET-3D
class HeavyTransfer3D(nn.Module):
    def __init__(self):
        super(HeavyTransfer3D, self).__init__()
        
        print("[!] Orijinal Cozunurluklu ResNet-3D Yukleniyor...")
        self.base = video_models.r3d_18(weights=video_models.R3D_18_Weights.DEFAULT)
        
        # Tüm modeli kilitlemiyoruz! Alzheimer özelliklerini kavraması için derin katmanların (layer3, layer4) kilitlerini açıyoruz.
        for name, param in self.base.named_parameters():
            if "layer4" in name or "layer3" in name or "fc" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
            
        num_ftrs = self.base.fc.in_features
        self.base.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(num_ftrs, 1)
        )

    def forward(self, x):

        x = x.repeat(1, 3, 1, 1, 1)
        return self.base(x)

def get_pos_weight(dataset):
    labels = dataset.labels
    unique, counts = np.unique(labels, return_counts=True)
    count_dict = dict(zip(unique, counts))
    return torch.tensor([count_dict.get(0, 1) / count_dict.get(1, 1)], dtype=torch.float32)


def main():
    BASE_DIR = r"C:\Users\Administrator\Desktop\Oasis\Final_Dataset_3D"
    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    VAL_DIR = os.path.join(BASE_DIR, "val")
    TEST_DIR = os.path.join(BASE_DIR, "test")
    
    # PARAMETRELER
    BATCH_SIZE = 2       
    EPOCHS = 35         
    LEARNING_RATE = 1e-4 
    PATIENCE = 7
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[YAVAS VE DETAYLI 3D EGITIM] Cihaz: {device.type.upper()}\n")
    
    train_ds = HeavyBrainMRIDataset(TRAIN_DIR, is_train=True)
    val_ds = HeavyBrainMRIDataset(VAL_DIR, is_train=False)
    test_ds = HeavyBrainMRIDataset(TEST_DIR, is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    model = HeavyTransfer3D().to(device)
    pos_weight = get_pos_weight(train_ds).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # Sadece FC'yi değil, layer3, layer4 ve FC'yi güncelleyen tüm parametreleri optimizer'a veriyoruz
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    
    scaler = torch.amp.GradScaler('cuda')
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    BEST_MODEL = "best_heavy_3d.pth"
    
    # Görselleştirme İçin Veri Toplama Listeleri
    history_train_loss, history_val_loss = [], []
    history_train_acc, history_val_acc = [], []
    
    print("------ ORJINAL 128x128x128 BOYUT |  'YAVAŞ VE DETAYLI' EĞİTİM BAŞLIYOR ------\n")
    for epoch in range(1, EPOCHS + 1):
        # 1. TRAIN
        model.train()
        t_loss, t_corr, t_tot = 0.0, 0, 0
        for inputs, targets, _ in train_loader:
            inputs, targets = inputs.to(device), targets.to(device).unsqueeze(1)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            t_loss += loss.item() * inputs.size(0)
            t_corr += ((torch.sigmoid(outputs) >= 0.5) == targets).sum().item()
            t_tot += targets.size(0)
            
        # 2. VAL
        model.eval()
        v_loss, v_corr, v_tot = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets, _ in val_loader:
                inputs, targets = inputs.to(device), targets.to(device).unsqueeze(1)
                with torch.amp.autocast('cuda'):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                v_loss += loss.item() * inputs.size(0)
                v_corr += ((torch.sigmoid(outputs) >= 0.5) == targets).sum().item()
                v_tot += targets.size(0)
                
        t_l, t_a = t_loss/t_tot, t_corr/t_tot
        v_l, v_a = v_loss/v_tot, v_corr/v_tot
        
        history_train_loss.append(t_l)
        history_train_acc.append(t_a)
        history_val_loss.append(v_l)
        history_val_acc.append(v_a)
        
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {t_l:.4f} Acc: {t_a:.4f} -- Val Loss: {v_l:.4f} Acc: {v_a:.4f}")
        
        scheduler.step(v_l)
        if v_l < best_val_loss:
            best_val_loss = v_l
            epochs_no_improve = 0
            torch.save(model.state_dict(), BEST_MODEL)
            print("  [✓]  beyin ağırlıkları Kaydedildi!")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("  [Bilgi] Model tikanma noktasina geldi. Erken Durdurma!")
                break

    # Eğitim sonuçlarını kaydet
    np.savez("training_history.npz", train_loss=history_train_loss, val_loss=history_val_loss, train_acc=history_train_acc, val_acc=history_val_acc)
    print("\n  [✓] Eğitim geçmişi (learning curves) 'training_history.npz' olarak görselleştirme için kaydedildi.")

    # ==========================================
    # TEST EKRANI
    # ==========================================
    print("\n------ TEST GİZLİ VERİSİ İLE NİHAİ DEĞERLENDİRME ------")
    if os.path.exists(BEST_MODEL):
        model.load_state_dict(torch.load(BEST_MODEL, weights_only=True))
    
    model.eval()
    test_corr, test_tot, tp, fp, tn, fn = 0, 0, 0, 0, 0, 0
    
    true_labels_list = []
    pred_probs_list = []
    
    with torch.no_grad():
        for inputs, targets, _ in test_loader:
            inputs, targets = inputs.to(device), targets.to(device).unsqueeze(1)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5)
            
            true_labels_list.extend(targets.cpu().numpy().flatten())
            pred_probs_list.extend(probs.cpu().numpy().flatten())
            
            for i in range(targets.size(0)):
                act, prd = targets[i].item(), preds[i].item()
                if act == 1 and prd == 1: tp += 1
                elif act == 0 and prd == 0: tn += 1
                elif act == 0 and prd == 1: fp += 1
                elif act == 1 and prd == 0: fn += 1
                
            test_corr += (preds == targets).sum().item()
            test_tot += targets.size(0)
            
    test_acc = test_corr / test_tot
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    print(f"\n>>>> [  TEST ACCURACY <<<< : % {test_acc*100:.2f}")
    print(f"Precision (Kesinlik) : {precision:.4f}")
    print(f"Recall (Duyarlilik)  : {recall:.4f}")
    print(f"F1 Score             : {f1_score:.4f}\n")
    
    np.savez("test_predictions.npz", true_labels=true_labels_list, pred_probs=pred_probs_list)
    print("  [✓] Test seti olasılıkları 'test_predictions.npz' olarak ROC/PR Matrisi için kaydedildi.")

if __name__ == "__main__":
    main()
