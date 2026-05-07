import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Import thuật toán từ file filters.py
from filters import AdaptiveMadgwick, EKF2D

def generate_mock_dataset(num_samples=1000, freq=100.0, noise_level=0.04):
    """Tạo dữ liệu IMU giả lập đã FIX chiều trọng lực"""
    t_arr = np.linspace(0, num_samples / freq, num_samples)
    data = []
    
    for t in t_arr:
        # Góc gật/ngửa cổ (Flexion/Extension)
        truth_pitch = 30 * math.sin(t * 0.4) + 10 * math.sin(t * 1.1)
        r = truth_pitch * math.pi / 180.0
        
        def n(): return (np.random.rand() - 0.5) * noise_level * 2
        
        # Gia tốc kế (đã thêm dấu trừ cho trục X để chuẩn vật lý)
        ax = -math.sin(r) + n()
        ay = n() * 0.5
        az = math.cos(r) + n()
        
        # Con quay hồi chuyển (có thêm bias tĩnh)
        true_dot = (30 * 0.4 * math.cos(t * 0.4) + 10 * 1.1 * math.cos(t * 1.1)) * math.pi / 180.0
        gx = 0.0
        gy = true_dot + n() * 0.8 + 0.015 
        gz = 0.0
        
        data.append([t, ax, ay, az, gx, gy, gz, truth_pitch])
        
    return pd.DataFrame(data, columns=['t', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'truth_pitch'])

def main():
    print("1. Đang sinh dữ liệu IMU giả lập...")
    freq = 100.0
    df = generate_mock_dataset(num_samples=1000, freq=freq)
    
    print("2. Khởi tạo bộ lọc Advanced Pipeline...")
    madgwick = AdaptiveMadgwick(freq=freq)
    ekf_pitch = EKF2D(dt=1.0/freq)
    
    estimated_angles = []
    
    print("3. Đang chạy mô phỏng qua thuật toán...")
    for index, row in df.iterrows():
        # Lớp 1: Adaptive Madgwick
        madgwick.update(row['gx'], row['gy'], row['gz'], 
                        row['ax'], row['ay'], row['az'])
        _, pitch, _ = madgwick.get_euler()
        
        # Lớp 2: EKF 2D khử Bias (Đã FIX đơn vị Rad -> Độ)
        gy_degrees_per_sec = row['gy'] * 180.0 / math.pi
        ekf_pitch.predict(gy_degrees_per_sec)
        final_pitch = ekf_pitch.update(pitch)
        
        estimated_angles.append(final_pitch)
        
    df['estimated_pitch'] = estimated_angles
    
    # TÍNH TOÁN SAI SỐ Ở TỪNG GIÂY
    df['error'] = df['estimated_pitch'] - df['truth_pitch']
    
    rmse = math.sqrt(mean_squared_error(df['truth_pitch'], df['estimated_pitch']))
    print(f"\n[KẾT QUẢ] RMSE Đạt Được: {rmse:.2f}°")
    
    # ---------------------------------------------------------
    # 4. VẼ BIỂU ĐỒ 2 PHẦN (TRACKING GÓC & SAI SỐ)
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [3, 1.2]})
    
    # Phần trên: Tracking Góc
    ax1.plot(df['t'], df['truth_pitch'], label='Ground Truth (Góc thật)', color='#3b9eff', linewidth=2)
    ax1.plot(df['t'], df['estimated_pitch'], label='Estimated (Góc từ hệ thống)', color='#00c896', linestyle='--', linewidth=2)
    ax1.set_title('Đánh giá độ chính xác Thuật toán Neck-Up Monitor', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Góc (Độ)')
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Phần dưới: Đồ thị Sai số (Error)
    ax2.plot(df['t'], df['error'], label='Sai số (Error = Estimated - Truth)', color='#e05a20', linewidth=1.5)
    
    # Kẻ 2 vạch đỏ thể hiện giới hạn an toàn lâm sàng ±2 độ
    ax2.axhline(y=2.0, color='red', linestyle='--', alpha=0.5, label='Giới hạn ±2°')
    ax2.axhline(y=-2.0, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(y=0, color='black', linewidth=0.8) # Trục 0
    
    ax2.set_xlabel('Thời gian (giây)')
    ax2.set_ylabel('Sai lệch (Độ)')
    ax2.set_ylim(-4, 4) # Khóa trục Y ở ±4 độ để zoom kỹ vào sai số
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()