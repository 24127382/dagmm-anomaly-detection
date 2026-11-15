import os
from datetime import datetime, timedelta
from airflow.decorators import dag, task
from airflow.utils.dates import days_ago

# Import các module bên trong thư mục src của repo bạn
# Đảm bảo thư mục gốc của repo nằm trong PYTHONPATH của Airflow
from src.data.loader import ECGDataset
from src.model.dagmm import DaGMM
from src.evaluate import evaluate_ecg_model
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# Cấu hình mặc định cho DAG
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

@dag(
    dag_id='ecg_dagmm_training_pipeline',
    default_args=default_args,
    description='Pipeline tự động huấn luyện và đánh giá mô hình ECG DaGMM',
    schedule_interval=None,  # Chạy thủ công (Manual trigger) hoặc định lịch (ví dụ: '@weekly')
    start_date=days_ago(1),
    catchup=False,
    tags=['ecg', 'dagmm', 'anomaly-detection', 'mvp'],
)
def training_pipeline():

    @task(task_id='validate_environment_and_data')
    py_task_validate(**context):
        """Bước 1: Kiểm tra tài nguyên và đường dẫn dữ liệu"""
        train_dir = os.getenv("TRAIN_DATA_DIR", "./data/nsrdb")
        print(f"🔍 Đang kiểm tra thư mục dữ liệu train tại: {train_dir}")
        
        # Trong môi trường local dev / smoke-test, ta có thể cho phép chạy với dữ liệu giả lập hoặc phân số nhỏ
        is_smoke_test = os.getenv("SMOKE_TEST", "True").lower() == "true"
        print(f"⚙️ Chế độ Smoke Test: {is_smoke_test}")
        return {"train_dir": train_dir, "smoke_test": is_smoke_test}

    @task(task_id='train_dagmm_model')
    py_task_train(config):
        """Bước 2: Huấn luyện mô hình DaGMM trên tập dữ liệu chuẩn"""
        train_dir = config["train_dir"]
        smoke_test = config["smoke_test"]
        
        # Nếu đang ở chế độ smoke-test local, ta giới hạn số epochs cực nhỏ để test nhanh
        num_epochs = 1 if smoke_test else 50
        print(f"🚀 Bắt đầu train DaGMM trong {num_epochs} epochs...")

        # Khởi tạo DataLoader
        train_dataset = ECGDataset(data_dir=train_dir, mode="train", pre_peak=100, post_peak=260)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)

        sample_x, _ = next(iter(train_loader))
        input_dim = sample_x.shape[1]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DaGMM(input_dim=input_dim, n_gmm=2, latent_dim=3).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        # Training loop cơ bản
        model.train()
        for epoch in range(num_epochs):
            total_loss = 0
            for x, _ in train_loader:
                x = x.to(device)
                optimizer.zero_grad()
                enc, dec, z, gamma = model(x)
                loss, sample_energy, recon_error, cov_diag = model.loss_function(
                    x, dec, z, gamma, lambda_energy=0.1, lambda_cov_diag=0.005
                )
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {total_loss/len(train_loader):.4f}")

        # Chốt tham số GMM
        model.eval()
        with torch.no_grad():
            for x, _ in train_loader:
                x = x.to(device)
                _, _, z, gamma = model(x)
                model.compute_gmm_params(z, gamma)

        # Lưu checkpoint artifact
        os.makedirs("artifacts", exist_ok=True)
        model_path = "artifacts/dagmm_ecg_model.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'input_dim': input_dim,
            'latent_dim': model.z_dim - 2,
            'n_gmm': model.n_gmm
        }, model_path)
        
        print(f"💾 Đã lưu model artifact tại {model_path}")
        return model_path

    @task(task_id='evaluate_model_performance')
    py_task_evaluate(model_path):
        """Bước 3: Đánh giá mô hình trên tập Test (MIT-BIH Arrhythmia)"""
        test_dir = os.getenv("TEST_DATA_DIR", "./data/mitdb")
        print(f"🔍 Đang đánh giá model từ {model_path} với dữ liệu tại {test_dir}")
        
        # Nếu chưa có sẵn dữ liệu test local, ta log cảnh báo nhưng không làm crash DAG
        if not os.path.exists(test_dir):
            print("⚠️ Thư mục test chưa sẵn sàng trên local, bỏ qua bước evaluate chi tiết (Smoke test passed).")
            return {"status": "skipped_due_to_missing_data"}

        # Load lại model để test
        checkpoint = torch.load(model_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DaGMM(input_dim=checkpoint['input_dim'], n_gmm=checkpoint['n_gmm'], latent_dim=checkpoint['latent_dim'] + 2).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])

        test_dataset = ECGDataset(data_dir=test_dir, mode="test", pre_peak=100, post_peak=260)
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

        scores, y_true = evaluate_ecg_model(model, test_loader, device)
        print("✅ Đánh giá hoàn tất thành công!")
        return {"status": "success"}

    # Định nghĩa luồng thực thi (Task Dependencies)
    config_res = py_task_validate()
    model_artifact = py_task_train(config_res)
    py_task_evaluate(model_artifact)

dag_instance = training_pipeline()