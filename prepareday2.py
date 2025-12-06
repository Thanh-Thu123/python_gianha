# prepareday2.py 
import pandas as pd
from sqlalchemy import create_engine
from joblib import dump, load
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import re

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
ENCODERS_PATH = MODELS / "encoders_day1.joblib" 
def clean_categorical(series):
    """
    Hàm làm sạch chuyên dụng (giống hệt encoders_day1.py):
    """
    s = series.astype(str)
    s = s.str.replace(r'[·•*_]', '', regex=True, flags=re.UNICODE)
    s = s.str.replace(r'^\s*-\s*', '', regex=True, flags=re.UNICODE)
    s = s.str.replace(r'\s*-\s*', '-', regex=True, flags=re.UNICODE)
    s = s.str.replace(r'\s+', ' ', regex=True, flags=re.UNICODE)
    s = s.str.strip()
    s = s.replace('', 'unknown').replace('nan', 'unknown')
    return s
# ---

def load_data(db_path="houses.db"):
    engine = create_engine(f"sqlite:///{db_path}")
    df = pd.read_sql("SELECT * FROM House", engine)
    print(f" Loaded {len(df)} rows from {db_path}")
    return df

# SỬA: Hàm này giờ sẽ FIT và trả về Scaler
def prepare_and_fit(df, encoder, model_type):
    """
    Hàm này sẽ:
    1. Làm sạch dữ liệu (cho Bán hoặc Thuê).
    2. FIT một Scaler MỚI chỉ trên dữ liệu này.
    3. Trả về X, y, và scaler đã fit.
    """
    cat_cols = encoder["categorical_cols"]
    input_num_cols = encoder.get("num_cols", ["area", "bedrooms_num", "bathrooms_num"])  

    print(f"⏳ Bắt đầu làm sạch {len(df)} hàng cho {model_type}...")
    for col in cat_cols:
        if col in df.columns:
            df[col] = clean_categorical(df[col]) # Áp dụng hàm clean
        else:
            df[col] = 'unknown'

    for col in input_num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)
    y = df["price"].values
    
    X_num_db = df[input_num_cols].values

    num_scaler = StandardScaler()
    X_num_scaled = num_scaler.fit_transform(X_num_db)
    print(f" Đã FIT và transform scaler cho {model_type}.")

    # Transform Categorical (Dùng OHE TỔNG đã load)
    X_cat = encoder["onehot"].transform(df[cat_cols])
    if hasattr(X_cat, "toarray"):
        X_cat = X_cat.toarray()

    X = np.hstack([X_num_scaled, X_cat])  
    
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y) & (y >= 0)
    X_filtered = X[mask]
    y_filtered = y[mask]
    print(f" Cleaned features: {len(X_filtered)} rows remaining.")
    
    # Trả về scaler đã fit
    return X_filtered, y_filtered, num_scaler

# (Hàm train_model giữ nguyên)
def train_model(X, y, model_type):
    if len(X) == 0 or len(y) == 0:
        print(f" Không có dữ liệu để huấn luyện model {model_type}. Bỏ qua.")
        return None
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    gb = GradientBoostingRegressor(random_state=42)
    lr = LinearRegression()

    model = VotingRegressor([("rf", rf), ("gb", gb), ("lr", lr)])
    
    print(f"⏳ Bắt đầu huấn luyện VotingRegressor cho: {model_type}...")
    model.fit(X_train, y_train)
    print(" Huấn luyện hoàn tất.")

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f" [{model_type}] MAE: {mae:,.0f} triệu VNĐ | R²: {r2:.3f}")
    return model




if __name__ == "__main__":
    print("--- Bắt đầu pipeline huấn luyện (prepareday2.py) ---")
    df_full = load_data()

    try:
        encoder = load(ENCODERS_PATH)
        print(" Đã tải encoder SẠCH từ encoders_day1.joblib.")
    except FileNotFoundError:
        print(f" LỖI: Không tìm thấy {ENCODERS_PATH}.")
        print("Vui lòng chạy 'python encoders_day1.py' SẠCH trước tiên.")
        exit() 


    #  TẠO MODEL "BÁN" (SALE)
    print("\n--- 1. CHUẨN BỊ DỮ LIỆU 'BÁN' ---")
    df_sale = df_full[
        clean_categorical(df_full['type']).str.lower().isin(['bán', 'sale'])
    ].copy()
    X_sale, y_sale, scaler_sale = prepare_and_fit(df_sale, encoder, "BÁN")
    
    print("\n--- 2. HUẤN LUYỆN MODEL 'BÁN' ---")
    model_sale = train_model(X_sale, y_sale, "BÁN")
    if model_sale:
        #  Lưu cả model VÀ scaler_sale
        dump(model_sale, MODELS / "voting_model_sale.joblib")
        dump(scaler_sale, MODELS / "num_scaler_sale.joblib")
        print("✅ Saved models/voting_model_sale.joblib")
        print("✅ Saved models/num_scaler_sale.joblib")

        # Lưu feature names 1 lần
        cat_cols = encoder["categorical_cols"]
        input_num_cols = encoder.get("num_cols")
        feature_names = input_num_cols + list(encoder["onehot"].get_feature_names_out(cat_cols))
        pd.Series(feature_names).to_csv(MODELS / "feature_names.csv", index=False)
        print("✅ Saved features_names.csv")

    # TẠO MODEL "CHO THUÊ" (RENTAL) 
    print("\n--- 3. CHUẨN BỊ DỮ LIỆU 'CHO THUÊ' ---")
    df_rental = df_full[
        clean_categorical(df_full['type']).str.lower().isin(['cho thuê', 'rent'])
    ].copy()
    #  Hàm prepare_and_fit trả về 3 giá trị
    X_rental, y_rental, scaler_rental = prepare_and_fit(df_rental, encoder, "CHO THUÊ")
    
    print("\n--- 4. HUẤN LUYỆN MODEL 'CHO THUÊ' ---")
    model_rental = train_model(X_rental, y_rental, "CHO THUÊ")
    if model_rental:
        #  Lưu cả model VÀ scaler_rental
        dump(model_rental, MODELS / "voting_model_rental.joblib")
        dump(scaler_rental, MODELS / "num_scaler_rental.joblib")
        print(" Saved models/voting_model_rental.joblib")
        print(" Saved models/num_scaler_rental.joblib")

    print("\n--- Pipeline huấn luyện 2 model hoàn tất! ---")
    