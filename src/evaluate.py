import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def evaluate_ecg_model(model, test_loader, device):
    model.eval()
    scores = []
    labels_list = []

    print("\n🔍 Đang chạy đánh giá trên tập Test...")
    with torch.no_grad():
        for x, labels in test_loader:
            x = x.to(device)
            enc, dec, z, gamma = model(x)
            sample_energy, _ = model.compute_energy(z, size_average=False)

            scores.append(sample_energy.cpu().numpy())
            labels_list.append(labels.numpy())

    scores = np.concatenate(scores)
    labels = np.concatenate(labels_list)
    y_true = labels.astype(int)

    try:
        auc = roc_auc_score(y_true, scores)
        ap = average_precision_score(y_true, scores)
        print(f"📊 Kết quả Đánh giá chuẩn xác:")
        print(f"   - ROC-AUC Score : {auc:.4f}")
        print(f"   - Average Precision (AP): {ap:.4f}")
    except Exception as e:
        print(f"Không thể tính ROC-AUC: {e}")

    return scores, y_true