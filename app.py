import streamlit as st
import cv2
import numpy as np
import pickle
import urllib.request
import unicodedata
import re
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw, ImageFont
import urllib.parse
import os
import io
import datetime
import streamlit as st
import cv2
import numpy as np
import pickle
import urllib.request
import unicodedata
import re
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw, ImageFont
import urllib.parse
import os
import io
import datetime
import warnings

# Ẩn cảnh báo use_column_width đã deprecated

warnings.filterwarnings(
"ignore",
message=".*use_column_width parameter has been deprecated.*"
)

# =====================================================================

# 1. CẤU HÌNH GIAO DIỆN & DỮ LIỆU

# =====================================================================

st.set_page_config(page_title="Smart Canteen AI", page_icon="🍱", layout="wide")


# =====================================================================
# 1. CẤU HÌNH GIAO DIỆN & DỮ LIỆU
# =====================================================================
st.set_page_config(page_title="Smart Canteen AI", page_icon="🍱", layout="wide")

st.title("🍱 Hệ Thống Nhận Diện & Thanh Toán Căng Tin Tự Động")
st.markdown("---")

# Bảng giá và Calo (Áp dụng cho 1 phần / 1 ô thức ăn)
MENU_DATA = {
    "Cơm trắng": {"gia": 10000, "calo": 130},
    "Đậu hũ sốt cà": {"gia": 25000, "calo": 200},
    "Cá hú kho": {"gia": 30000, "calo": 250},
    "Thịt kho trứng": {"gia": 30000, "calo": 350},
    "Thịt kho": {"gia": 25000, "calo": 300},
    "Canh chua có cá": {"gia": 25000, "calo": 150},
    "Canh chua không cá": {"gia": 10000, "calo": 50},
    "Sườn nướng": {"gia": 30000, "calo": 400},
    "Canh rau": {"gia": 7000, "calo": 30},
    "Rau xào": {"gia": 10000, "calo": 80},
    "Trứng chiên": {"gia": 25000, "calo": 180},
    "Trống": {"gia": 0, "calo": 0} 
}
DANH_SACH_MON = list(MENU_DATA.keys())
MON_RAU = ["Canh rau", "Rau xào", "Canh chua có cá", "Canh chua không cá"]

CHIEU_RONG_CHUAN, CHIEU_CAO_CHUAN = 1920, 1440
toa_do_cac_mon = [
    (189, 838, 229, 1053),
    (225, 868, 1233, 1744),
    (840, 1331, 203, 694),
    (862, 1359, 702, 1249),
    (885, 1383, 1224, 1726)
]

# =====================================================================
# 2. CÁC HÀM XỬ LÝ
# =====================================================================
def chuan_hoa_chu(text):
    if isinstance(text, (bytes, bytearray)): text = text.decode('utf-8')
    elif not isinstance(text, str): text = str(text)
    text = unicodedata.normalize('NFD', text)
    text = re.sub(r'[\u0300-\u036f]', '', text)
    text = text.lower().replace('đ', 'd')
    text = re.sub(r'[^a-z0-9]', '', text)
    return text

ban_do_gia_tien = {chuan_hoa_chu(k): {"ten": k, "gia": v["gia"], "calo": v["calo"]} for k, v in MENU_DATA.items()}

@st.cache_resource
def load_ai_model():
    model_path = 'food_model_224.h5'
    
    # BẠN HÃY XÓA LINK BÊN DƯỚI VÀ DÁN LINK GOOGLE DRIVE CỦA BẠN VÀO ĐÂY NHÉ:
    drive_link = "https://drive.google.com/file/d/1BkXns2vQDhYN7x-1t84gIGPvwoJfb8gD/view?usp=sharing"

    # Nếu máy chủ chưa có file model, nó sẽ tự động tải từ Drive về
    if not os.path.exists(model_path):
        with st.spinner("📦 Đang tải bộ não AI từ Google Drive (Lần đầu khởi động sẽ mất khoảng 1-2 phút, vui lòng không tắt trang)..."):
            import gdown
            # fuzzy=True giúp gdown tự động trích xuất ID từ link chia sẻ thông thường
            gdown.download(drive_link, model_path, quiet=False, fuzzy=True)

    try:
        model = load_model(model_path)
        with open('class_labels_224.pkl', 'rb') as f:
            class_labels = pickle.load(f)
        return model, class_labels
    except Exception as e:
        st.error(f"❌ Lỗi load mô hình: {e}")
        return None, None

model, class_labels = load_ai_model()

def tao_hoa_don_anh(danh_sach_chon, tong_tien, tong_calo):
    """Tạo một ảnh hóa đơn điện tử đẹp mắt để lưu về máy"""
    bill_img = Image.new('RGB', (400, 600), color=(255, 255, 255))
    draw = ImageDraw.Draw(bill_img)
    try:
        font_title = ImageFont.truetype("arial.ttf", 24)
        font_text = ImageFont.truetype("arial.ttf", 16)
    except:
        font_title = ImageFont.load_default()
        font_text = ImageFont.load_default()

    draw.text((100, 20), "HÓA ĐƠN CĂNG TIN", fill=(0, 0, 0), font=font_title)
    draw.text((20, 70), f"Ngày: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}", fill=(0, 0, 0), font=font_text)
    y_pos = 110
    draw.line((20, y_pos, 380, y_pos), fill=(0, 0, 0), width=2)
    y_pos += 20

    for item in danh_sach_chon:
        text_line = f"{item['ten']} (x{item['so_luong']}): {item['thanh_tien']:,}đ"
        draw.text((20, y_pos), text_line, fill=(0, 0, 0), font=font_text)
        y_pos += 30

    draw.line((20, y_pos, 380, y_pos), fill=(0, 0, 0), width=2)
    y_pos += 20
    draw.text((20, y_pos), f"Tổng Tiền: {tong_tien:,} VNĐ", fill=(255, 0, 0), font=font_title)
    y_pos += 40
    draw.text((20, y_pos), f"Tổng Calo: {tong_calo} kcal", fill=(0, 128, 0), font=font_text)
    
    img_byte_arr = io.BytesIO()
    bill_img.save(img_byte_arr, format='PNG')
    return img_byte_arr.getvalue()

# =====================================================================
# 3. GIAO DIỆN CHÍNH
# =====================================================================
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📸 Tải lên / Chụp ảnh khay cơm")
    source = st.radio("Chọn nguồn ảnh:", ["Tải file lên", "Dùng Camera"])
    uploaded_file = None
    if source == "Tải file lên":
        uploaded_file = st.file_uploader("Chọn ảnh khay cơm...", type=["jpg", "jpeg", "png"])
    else:
        uploaded_file = st.camera_input("Chụp khay cơm của bạn")

if uploaded_file is not None and model is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_khay = cv2.imdecode(file_bytes, 1)
    img_khay = cv2.resize(img_khay, (CHIEU_RONG_CHUAN, CHIEU_CAO_CHUAN))
    img_rgb = cv2.cvtColor(img_khay, cv2.COLOR_BGR2RGB)

    if 'last_upload' not in st.session_state or st.session_state.last_upload != uploaded_file.name:
        st.session_state.last_upload = uploaded_file.name
        predictions = []
        for i, (y0, y1, x0, x1) in enumerate(toa_do_cac_mon):
            mon_an_crop = img_rgb[y0:y1, x0:x1]
            mon_an_resized = cv2.resize(mon_an_crop, (224, 224))
            img_array = np.expand_dims(mon_an_resized, axis=0)
            
            pred_idx = np.argmax(model.predict(img_array))
            food_folder_name = class_labels[pred_idx]
            food_normalized = chuan_hoa_chu(food_folder_name)
            
            ten_mon = ban_do_gia_tien.get(food_normalized, {"ten": "Trống"})["ten"]
            predictions.append({
                "id": i,
                "crop": mon_an_crop,
                "ai_guess": ten_mon,
                "so_trung": 0 
            })
        st.session_state.predictions = predictions

    # =====================================================================
    # 4. GIAO DIỆN SỬA LỖI & CHỌN TRỨNG
    # =====================================================================
    st.markdown("### 🛠️ Xác nhận & Điều chỉnh Món Ăn")
    cols = st.columns(5)
    
    tong_tien = 0
    tong_calo = 0
    danh_sach_chon = []
    diem_xanh = 0

    for i, pred in enumerate(st.session_state.predictions):
        with cols[i]:
            st.image(pred["crop"], use_container_width=True)
            
            current_index = DANH_SACH_MON.index(pred["ai_guess"]) if pred["ai_guess"] in DANH_SACH_MON else 0
            selected_mon = st.selectbox(f"Ngăn {i+1}", DANH_SACH_MON, index=current_index, key=f"mon_{i}")
            
            pred["ai_guess"] = selected_mon
            
            tien_mon = MENU_DATA[selected_mon]["gia"]
            calo_mon = MENU_DATA[selected_mon]["calo"]
            
            if selected_mon == "Thịt kho trứng":
                so_trung = st.number_input("Thêm trứng (6k/quả)", min_value=0, max_value=5, value=pred["so_trung"], key=f"trung_{i}")
                pred["so_trung"] = so_trung
                tien_mon += (so_trung * 6000)
                calo_mon += (so_trung * 70) 
                if so_trung > 0:
                    st.caption(f"Đã cộng {so_trung*6000}đ")
            
            if selected_mon != "Trống":
                tong_tien += tien_mon
                tong_calo += calo_mon
                danh_sach_chon.append({"ten": selected_mon + (f" (+{pred['so_trung']} trứng)" if pred.get("so_trung", 0) > 0 else ""), "so_luong": 1, "thanh_tien": tien_mon})
                if selected_mon in MON_RAU:
                    diem_xanh += 2

    # =====================================================================
    # 5. HIỂN THỊ KẾT QUẢ & MÃ QR TĨNH TỪ FOLDER
    # =====================================================================
    st.markdown("---")
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        st.success(f"### 💰 TỔNG TIỀN: {tong_tien:,} VNĐ")
        st.info(f"### 🔥 TỔNG CALO: {tong_calo} kcal")
        
        # Điểm xanh
        if diem_xanh > 0:
            st.balloons()
            st.success(f"🌱 Bạn nhận được **{diem_xanh} Điểm Xanh** nhờ ăn nhiều rau xanh!")

        # Xuất Hóa Đơn Điện Tử
        bill_bytes = tao_hoa_don_anh(danh_sach_chon, tong_tien, tong_calo)
        st.download_button(
            label="📥 Tải Hóa Đơn Điện Tử (e-Bill)",
            data=bill_bytes,
            file_name=f"HoaDon_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            mime="image/png"
        )

    with res_col2:
        if tong_tien > 0:
            st.markdown("### 📱 Quét mã để thanh toán")
            
            # --- CHỈNH SỬA TÊN FILE QR Ở ĐÂY ---
            # Ví dụ bạn đã lưu là "image_863525.jpg" hoặc "qr.png" trong cùng thư mục chứa code
            ten_file_qr_cua_ban = "ten_file_qr_cua_ban.jpg" 
            
            try:
                st.image(ten_file_qr_cua_ban, width=300)
                st.caption(f"Vui lòng chuyển khoản đúng số tiền: {tong_tien:,}đ")
            except Exception as e:
                st.error(f"❌ Không tìm thấy file ảnh QR có tên là '{ten_file_qr_cua_ban}'. Bạn hãy đổi lại tên file trong code cho khớp nhé!")
        else:
            st.info("Vui lòng chọn món ăn để hiển thị mã thanh toán.")

else:
    st.info("👈 Hãy tải lên ảnh khay cơm hoặc dùng camera để bắt đầu!")