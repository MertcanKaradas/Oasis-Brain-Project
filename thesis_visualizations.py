import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from sklearn.manifold import TSNE
import cv2

# ==========================================
# 1. EĞİTİM EĞRİLERİ (LEARNING CURVES)
# ==========================================
def plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_dir="plots"):
    """
    Eğitim boyunca kaydedilmiş (Epoch bazlı) Loss ve Accuracy listelerini görselleştirir.
    train_heavy_3d.py çalışırken bu listeleri oluşturup parametre olarak vermeniz gerekir.
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r--', label='Validation Loss', linewidth=2)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Train Accuracy', linewidth=2)
    plt.plot(epochs, val_accs, 'r--', label='Validation Accuracy', linewidth=2)
    plt.title('Training and Validation Accuracy', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'learning_curves.png'), dpi=300)
    plt.close()
    print("[+] Öğrenme Eğrileri başarıyla kaydedildi.")

# ==========================================
# 2. ROC VE PR EĞRİLERİ ÇİZİMİ
# ==========================================
def plot_roc_and_pr_curves(true_labels, pred_probs, save_dir="plots"):
    """
    Test setinden toplanan Gerçek Etiketler (0 veya 1) ve 
    Sigmoid'den geçen olasılık (0.0 - 1.0 arası) değerleriyle çalışır.
    """
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(14, 6))

    # ROC Eğrisi
    fpr, tpr, _ = roc_curve(true_labels, pred_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.5)

    # Precision-Recall (PR) Eğrisi
    precision, recall, _ = precision_recall_curve(true_labels, pred_probs)
    pr_auc = auc(recall, precision)
    
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, color='purple', lw=2, label=f'PR Curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall (Sensitivity)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14)
    plt.legend(loc="lower left")
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'roc_pr_curves.png'), dpi=300)
    plt.close()
    print("[+] ROC ve PR Eğrileri başarıyla kaydedildi.")

# ==========================================
# 3. CONFUSION MATRIX (Karmaşıklık Matrisi)
# ==========================================
def plot_confusion_matrix(true_labels, pred_labels, classes=["NonDemented", "Demented"], save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(true_labels, pred_labels)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, annot_kws={"size": 14})
    plt.title('Confusion Matrix', fontsize=16)
    plt.ylabel('Gerçek Sınıf (True Label)', fontsize=12)
    plt.xlabel('Tahmin Edilen Sınıf (Predicted Label)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    print("[+] Confusion Matrix başarıyla kaydedildi.")

# ==========================================
# 4. T-SNE BAĞLANTILI ÖZELLİK UZAYI KÜMELENMESİ
# ==========================================
def plot_tsne_features(features, labels, save_dir="plots"):
    """
    Modelin Fully Connected (FC) layer'dan hemen önceki özellik vektörleri (Örn: 512 boyutlu) 
    T-SNE ile 2 boyuta indirilerek ayrışmayı gösterir.
    """
    os.makedirs(save_dir, exist_ok=True)
    print("T-SNE hesaplaması başlatılıyor (Lütfen bekleyin)...")
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_results = tsne.fit_transform(features)
    
    plt.figure(figsize=(8, 6))
    
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=labels, cmap='coolwarm', alpha=0.7, edgecolors='w', s=60)
    plt.title('T-SNE: Modelin Özellik Çıkarımı (Feature Space Representation)', fontsize=14)
    plt.colorbar(scatter, ticks=[0, 1], label='0: NonDemented, 1: Demented')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'tsne_clusters.png'), dpi=300)
    plt.close()
    print("[+] T-SNE Grafiği başarıyla kaydedildi.")

# ==========================================
# 5. MULTI-SLICE 3D GRAD-CAM (TEZ İÇİN ÇOK ÖNEMLİ)
# ==========================================
class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        """
        Gradient hesaplar ve numpy isı haritası (heatmap) döndürür
        """
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = (torch.sigmoid(output) >= 0.5).int().item()
            
        self.model.zero_grad()
        output[0, 0].backward(retain_graph=True)
        
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2, 3))
        
        # Weighted activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :, :]
            
        cam = np.maximum(cam, 0)
        
        # Küçülmüş 3D hacmi Orjinal Input Matrisi (128x128x128) boyutuna geri çeker
        import scipy.ndimage as ndimage
        factors = (input_tensor.shape[2]/cam.shape[0], 
                   input_tensor.shape[3]/cam.shape[1], 
                   input_tensor.shape[4]/cam.shape[2])
        cam = ndimage.zoom(cam, factors, order=1)
        
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        return cam

def plot_multislice_gradcam(original_volume, cam_volume, save_path="plots/grad_cam.png", slice_idx=64):
    """
    3 Farklı Açıdan (Axial, Coronal, Sagittal) ısı haritalarını MR üzerine yerleştirir.
    original_volume: (128,128,128) numpy dizi
    cam_volume: Hacimsel Saliency Matrix (128,128,128)
    slice_idx: Tam ortadan kesit (Orn: 64)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Axial (Z ekseni)", "Coronal (Y ekseni)", "Sagittal (X ekseni)"]
    
    slices_orig = [original_volume[slice_idx, :, :], original_volume[:, slice_idx, :], original_volume[:, :, slice_idx]]
    slices_cam = [cam_volume[slice_idx, :, :], cam_volume[:, slice_idx, :], cam_volume[:, :, slice_idx]]

    for i in range(3):
        ax = axes[i]
        
        # Arka planda orjinal MR Siyah Beyaz
        ax.imshow(slices_orig[i], cmap='gray', interpolation='bilinear')
        
        # Isı haritasını oluştur (JET) ve üzerine bindir
        heatmap = cv2.applyColorMap(np.uint8(255 * slices_cam[i]), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        ax.imshow(heatmap, alpha=0.4, interpolation='bilinear') # alpha 0.4 şeffaflık
        
        ax.set_title(titles[i], fontsize=14)
        ax.axis('off')
        
    plt.suptitle("3D ResNet Grad-CAM (Saliency Map)", fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Grad-CAM kayit edildi: {save_path}")

# ==========================================
# 6. GERÇEK VERİLER İLE GÖRSELLEŞTİRME UYGULAMASI
# ==========================================
if __name__ == "__main__":
    import sys
    # train_heavy_3d'deki mimarileri T-SNE ve Grad-CAM için çek
    try:
        from train_heavy_3d import HeavyTransfer3D, HeavyBrainMRIDataset
        from torch.utils.data import DataLoader
    except ImportError:
        print("DIKKAT: train_heavy_3d.py dosyasi okunamadi, lutfen ayni dizinde (C:\\Users\\Administrator\\Desktop\\Oasis) calistiginiza emin olun.")
        sys.exit(1)

    print("-------- TEZ GÖRSELLEŞTİRME MODÜLÜ --------")
    save_dir = r"C:\Users\Administrator\Desktop\Oasis\plots"
    
    # 1. Eğitim Eğrilerini (Learning Curves) Çiz ve history dosyasını oku
    if os.path.exists("training_history.npz"):
        print("1. Eğitim geçmişi bulundu. Grafikler çiziliyor...")
        data = np.load("training_history.npz")
        plot_learning_curves(data['train_loss'], data['val_loss'], data['train_acc'], data['val_acc'], save_dir=save_dir)
    else:
        print("UYARI: 'training_history.npz' bulunamadı. Lütfen train_heavy_3d.py egitimini en az 1 kez tamamlayin.")

    # 2. ROC, PR ve Confusion Matrisleri çiz
    if os.path.exists("test_predictions.npz"):
        print("2. Test tahmin sonuçları bulundu. Metrikler çiziliyor...")
        preds_data = np.load("test_predictions.npz")
        true_labels = preds_data['true_labels']
        pred_probs = preds_data['pred_probs']
        pred_labels = (pred_probs >= 0.5).astype(int)
        
        plot_roc_and_pr_curves(true_labels, pred_probs, save_dir=save_dir)
        plot_confusion_matrix(true_labels, pred_labels, save_dir=save_dir)
    else:
        print("UYARI: 'test_predictions.npz' bulunamadı.")

    # 3. Model Ağırlıklarıyla T-SNE ve Grad-CAM Çıkarımı
    model_path = "best_heavy_3d.pth"
    if os.path.exists(model_path):
        print("3. Model ağırlıkları bulundu. T-SNE ve Grad-CAM için ileri besleme (Forward Pass) yapılıyor...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = HeavyTransfer3D().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()

        # FC Katmanından Özellik Almak için Kanca (Hook) Uygula
        features_list = []
        labels_list = []
        
        # Test Dataloader Hazırlığı
        BASE_DIR = r"C:\Users\Administrator\Desktop\Oasis\Final_Dataset_3D"
        TEST_DIR = os.path.join(BASE_DIR, "test")
        
        if os.path.exists(TEST_DIR):
            test_ds = HeavyBrainMRIDataset(TEST_DIR, is_train=False)
            test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)
            
            # Hook the Flatten layer to extract features before Linear layer for T-SNE Component Extraction
            def get_features_hook(module, input, output):
                features_list.append(output.detach().cpu().numpy())
            
            # ResNet base fc'nin hemen öncesi özellikleri çıkarma
            hook = model.base.avgpool.register_forward_hook(get_features_hook)
            
            print("  T-SNE: Tüm test özellikleri çıkarılıyor...")
            sample_brain = None
            sample_target = None
            
            with torch.no_grad():
                for inputs, targets, _ in test_loader:
                    # Sadece ilk hastayı (Hasta olan biri) Grad-CAM icin saklayalım
                    if sample_brain is None and (targets == 1).any():
                        hasta_idx = (targets == 1).nonzero(as_tuple=True)[0][-1].item()
                        sample_brain = inputs[hasta_idx].unsqueeze(0)
                        sample_target = 1
                        
                    inputs = inputs.to(device)
                    model(inputs) # Hook devreye girecek
                    labels_list.extend(targets.numpy().flatten())
            
            hook.remove()
            
            all_features = np.concatenate(features_list).reshape(len(labels_list), -1)
            all_labels = np.array(labels_list)
            
            # Calculate TSNE if there's enough samples
            if len(all_labels) > 5:
                plot_tsne_features(all_features, all_labels, save_dir=save_dir)
                
            # GRAD-CAM Çizimi
            if sample_brain is not None:
                print("  Grad-CAM: Örnek beyin üzerinde görselleştirme yapılıyor...")
                # ResNet layer4 = features extractor son katman
                target_layer = model.base.layer4
                cam_extractor = GradCAM3D(model, target_layer)
                
                # Requires_grad
                sample_brain = sample_brain.to(device)
                sample_brain.requires_grad = True
                
                heatmap = cam_extractor.generate_heatmap(sample_brain, class_idx=1)
                
                original_vol = sample_brain.detach().cpu().numpy()[0, 0]
                plot_multislice_gradcam(original_vol, heatmap, 
                                        save_path=os.path.join(save_dir, "grad_cam.png"), 
                                        slice_idx=64)
            else:
                print("  Grad-CAM için uygun 'Demented' (Hasta) örneği bulunamadı.")
        else:
            print("UYARI: Test dizini bulunamadı (Final_Dataset_3D/test).")
    else:
        print("UYARI: Eğitilmiş model ağılıkları (best_heavy_3d.pth) bulunamadı. Grad-CAM atlanıyor.")

    print("\n[✓] İŞLEM TAMAM: Modül başarılı şekilde sonlandı.")
