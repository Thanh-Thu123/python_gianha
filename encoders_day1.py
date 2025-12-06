# encoders_day1.py
import pandas as pd
from sqlalchemy import create_engine
from sklearn.preprocessing import OneHotEncoder
from joblib import dump
from pathlib import Path
import re # Thêm thư viện regex

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

def clean_categorical(series):
    """
    Hàm làm sạch chuyên dụng:
    1. Chuyển sang string.
    2. Xóa các ký tự rác (bullet, gạch dưới).
    3. Xóa gạch nối ở ĐẦU (ví dụ: "- Dĩ An").
    4. Chuẩn hóa gạch nối ở GIỮA (ví dụ: "Phan Rang - Tháp Chàm" -> "Phan Rang-Tháp Chàm").
    5. Chuẩn hóa khoảng trắng.
    6. Strip khoảng trắng đầu/cuối.
    7. Gán 'unknown' cho các giá trị rỗng/nan.
    """
    s = series.astype(str)
    s = s.str.replace(r'[·•*_]', '', regex=True)             # 1. Xóa bullet, gạch dưới
    s = s.str.replace(r'^\s*-\s*', '', regex=True)          # 2. Xóa gạch nối ở đầu (ví dụ: "- Dĩ An")
    s = s.str.replace(r'\s*-\s*', '-', regex=True)           # 3. Chuẩn hóa gạch nối ở giữa
    s = s.str.replace(r'\s+', ' ', regex=True)             # 4. Chuẩn hóa khoảng trắng
    s = s.str.strip()                                       # 5. Xóa khoảng trắng đầu/cuối
    s = s.replace('', 'unknown').replace('nan', 'unknown')  # 6. Gán unknown
    return s

def create_encoder(db_path="houses.db"):
    engine = create_engine(f"sqlite:///{db_path}")
    df = pd.read_sql("SELECT * FROM House", engine)
    print(f"✅ Loaded {len(df)} rows from {db_path}")

    categorical_cols = ["type", "location", "district", "ward", "street", 
                        "direction", "position", "quality", "city", "features"]
    numeric_cols = ["area", "bedrooms_num", "bathrooms_num"] 

    # ---  LÀM SẠCH DỮ LIỆU BẰNG REGEX ---
    print("⏳ Bắt đầu làm sạch dữ liệu (Regex Clean)...")
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = clean_categorical(df[col]) # Áp dụng hàm clean mới
        else:
            df[col] = 'unknown'
    
    print("✅ Dữ liệu categorical đã được làm sạch.")
    

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    existing_cat_cols = [col for col in categorical_cols if col in df.columns]
    
    ohe.fit(df[existing_cat_cols])
    print("✅ Đã fit OneHotEncoder trên dữ liệu SẠCH.")

    encoders = {
        "onehot": ohe, 
        "categorical_cols": existing_cat_cols,
        "num_cols": numeric_cols 
    }

    dump(encoders, MODELS / "encoders_day1.joblib")
    print(f"✅ Saved {MODELS / 'encoders_day1.joblib'} (ĐÃ GHI ĐÈ BẰNG FILE SẠCH)")

if __name__ == "__main__":
    create_encoder()
    