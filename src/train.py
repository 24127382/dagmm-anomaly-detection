import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.loader import ECGDataset
from src.model.dagmm import DaGMM
from src.evaluate import evaluate_ecg_model

def main():
    # Cấu hình đường dẫn dữ liệu (có thể override qua biến môi trường)
    train_dir = os.getenv("TRAIN_DATA_DIR", "./data/nsrdb")
    
    print("📦 Đang khởi tạo Train Dataset (NSRDB)...")
    train_dataset = ECGDataset(data_dir=train_dir, mode="train", pre_peak=100, post_peak=260)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)

    # Lấy input_dim tự động
    sample_x, _ = next(iter(train_loader))
    input_dim = sample_x.shape[1]
    print(f"📌 Kích thước đầu vào (Input Dimension): {input_dim}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DaGMM(input_dim=input_dim, n_gmm=2, latent_dim=3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    lambda_energy = 0.1
    lambda_cov_diag = 0.005
    
    # Hỗ trợ cấu hình smoke-test (mặc định 50 epochs, có thể set NUM_EPOCHS=1 để test nhanh)
    num_epochs = int(os.getenv("NUM_EPOCHS", 50))

    print(f"\n🚀 Bắt đầu huấn luyện DaGMM trong {num_epochs} epochs...")
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0
        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            enc, dec, z, gamma = model(x)

            loss, sample_energy, recon_error, cov_diag = model.loss_function(
                x, dec, z, gamma, lambda_energy, lambda_cov_diag
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {avg_loss:.4f}")

    print("✨ Huấn luyện hoàn tất!")

    # Chốt tham số GMM
    print("📌 Đang tính toán và chốt tham số GMM từ tập Train...")
    model.eval()
    with torch.no_grad():
        for x, _ in train_loader:
            x = x.to(device)
            _, _, z, gamma = model(x)
            model.compute_gmm_params(z, gamma)
    print("✅ Đã chốt xong tham số GMM!")

    # Lưu artifact vào thư mục artifacts/
    os.makedirs("artifacts", exist_ok=True)
    model_save_path = "artifacts/dagmm_ecg_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': input_dim,
        'latent_dim': model.z_dim - 2,
        'n_gmm': model.n_gmm
    }, model_save_path)
    print(f"💾 Đã lưu trọng số mô hình thành công tại: {model_save_path}")

if __name__ == "__main__":
    main()