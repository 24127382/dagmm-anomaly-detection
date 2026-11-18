import os
import wfdb
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.signal import savgol_filter

class ECGDataset(Dataset):
    def __init__(self, data_dir, mode="train", pre_peak=100, post_peak=260, max_beats=None):
        """
        data_dir: Đường dẫn đến thư mục chứa dữ liệu MIT-BIH (.dat, .atr, .hea)
        mode: 'train' (chỉ lấy nhịp bình thường 'N') hoặc 'test' (lấy cả bình thường và bất thường)
        pre_peak: Số mẫu lấy trước đỉnh R
        post_peak: Số mẫu lấy sau đỉnh R
        """
        self.mode = mode
        self.pre_peak = pre_peak
        self.post_peak = post_peak
        self.max_beats = max_beats

        if not os.path.isdir(data_dir):
            raise NotADirectoryError(f"Thư mục không tồn tại: {data_dir}")

        # 1. Tìm tất cả các tên record (bằng cách quét các file có đuôi .dat)
        record_names = set()
        for f in os.listdir(data_dir):
            if f.endswith('.dat'):
                record_names.add(os.path.splitext(f)[0])
        record_names = sorted(list(record_names))
        print(f"📁 Tìm thấy {len(record_names)} records trong {data_dir}")

        all_beats = []
        all_labels = []

        # 2. Duyệt qua từng bệnh nhân (patient-wise)
        for rec_name in record_names:
            rec_path = os.path.join(data_dir, rec_name)
            try:
                # Đọc tín hiệu ECG và file annotation (.atr) bằng wfdb
                record = wfdb.rdrecord(rec_path)
                annotation = wfdb.rdann(rec_path, 'atr')

                # Lấy kênh tín hiệu đầu tiên
                signal = record.p_signal[:, 0]

                # 3. Preprocessing: Lọc nhiễu bằng savgol_filter
                cleaned_signal = savgol_filter(signal, window_length=15, polyorder=3)

                r_peaks = annotation.sample      # Vị trí các đỉnh R
                symbols = annotation.symbol      # Nhãn của từng nhịp

                # 4. Cắt khúc theo từng nhịp (Beat Segmentation)
                for peak, sym in zip(r_peaks, symbols):
                    if self.max_beats is not None and len(all_beats) >= self.max_beats:
                        break
                    start = peak - self.pre_peak
                    end = peak + self.post_peak

                    if start >= 0 and end < len(cleaned_signal):
                        beat = cleaned_signal[start:end]
                        # Chuẩn hóa Z-score cho từng nhịp riêng biệt
                        beat = (beat - np.mean(beat)) / (np.std(beat) + 1e-8)

                        if self.mode == "train":
                            if sym == 'N':
                                all_beats.append(beat)
                                all_labels.append(0.0)
                        else:
                            all_beats.append(beat)
                            all_labels.append(0.0 if sym == 'N' else 1.0)

                if self.max_beats is not None and len(all_beats) >= self.max_beats:
                    break
            except Exception as e:
                print(f"⚠️ Lỗi khi xử lý record {rec_name}: {e}")

        self.data = np.array(all_beats, dtype=np.float32)
        self.labels = np.array(all_labels, dtype=np.float32)
        print(f"✅ [{mode.upper()}] Đã xử lý xong tổng cộng {len(self.data)} nhịp tim.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.labels[index]