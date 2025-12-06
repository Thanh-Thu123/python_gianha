import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from joblib import dump
from sqlalchemy import create_engine


BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
CLEAN = BASE / "data" / "clean"
MODELS = BASE / "models"
CLEAN.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

RENTAL = RAW / "rental_real_estate.csv"
SALE = RAW / "sale_real_estate.csv"


# --- Helpers: parse price/area
def parse_price_vn(x):
    """Chuẩn hóa giá về triệu VNĐ"""
    if pd.isna(x): return None
    s = str(x).lower().strip()
    for t in ["vnđ", "vnd", "đ", "usd", " "]:
        s = s.replace(t, "")
    unit = None
    if "tỷ" in s or "ty" in s:
        unit = "ty";
        s = re.sub(r"(tỷ|ty)", "", s)
    elif "triệu" in s or "tr" in s:
        unit = "tr";
        s = re.sub(r"(triệu|tr)", "", s)
    elif "nghìn" in s or "ngàn" in s or re.search(r"\bk\b", s):
        unit = "k";
        s = re.sub(r"(nghìn|ngàn|k)", "", s)
    s = re.sub(r"[^\d\.,]", "", s)
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    else:
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
            s = s.replace(".", "")
        elif s.count(",") == 1 and s.replace(",", "").isdigit():
            s = s.replace(",", ".")
    try:
        val = float(s)
    except:
        return None
    # Chuyển về triệu VNĐ
    if unit == "ty":
        return val * 1000  # 1 tỷ = 1000 triệu
    elif unit == "tr":
        return val
    elif unit == "k":
        return val / 1000
    else:
        return val / 1_000_000  # nếu nhập đồng


def parse_area_m2(x):
    if pd.isna(x): return None
    s = str(x).lower().replace("m²", "m2")
    m = re.findall(r"[\d\.,]+", s)
    if not m: return None
    v = m[0]
    if "." in v and "," in v:
        v = v.replace(".", "").replace(",", ".")
    else:
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", v):
            v = v.replace(".", "")
        elif v.count(",") == 1 and v.replace(",", "").isdigit():
            v = v.replace(",", ".")
    try:
        return float(v)
    except:
        return None


#  Hàm tách địa chỉ 
def split_address(addr):
    """Tách địa chỉ: lấy city và district, chuẩn hóa tên"""
    if pd.isna(addr) or not isinstance(addr, str):
        return None, None
    addr_str = str(addr).strip().replace('...', '')
    parts = [p.strip() for p in addr_str.split(',') if p.strip()]

    if len(parts) >= 2:
        city = parts[-1]
        district = parts[-2]
    else:
        return None, None

    #  BƯỚC CHUẨN HÓA CƠ SỞ: Loại bỏ tiền tố và làm sạch 
    city = re.sub(r"^(tp\.?|thanh ?pho|tinh)\s*", "", city, flags=re.IGNORECASE).strip()
    district = re.sub(r"^(quan|q\.|huyen|h\.|thi xa|thi ?xã)\s*", "", district, flags=re.IGNORECASE).strip()

    # 2. Chuyển về Title Case
    try:
        city = city.title()
        district = district.title()
    except:
        pass

    # 3. Loại bỏ các từ khóa còn sót sau Title Case (ví dụ: 'Quận 2' -> '2')
    city = city.replace('Tỉnh', '').replace('Thành phố', '').strip()
    district = district.replace('Quận', '').replace('Huyện', '').replace('Thị Xã', '').strip()

    # 4. Loại bỏ khoảng trắng thừa
    district = re.sub(r"\s+", " ", district).strip()

    if not city or city.lower() in ['vn', 'vietnam', 'viet nam']:
        return None, None

    return city, district


# --- Columns 
AREA_CANDIDATES = ["area", "square", "size", "acreage"]
PRICE_CANDIDATES = ["price", "gia", "listing_price"]
# Thêm columns cho phòng ngủ và phòng tắm
BEDROOMS_CANDIDATES = ["bedrooms_num", "bedrooms", "số phòng ngủ"]
BATHROOMS_CANDIDATES = ["bathrooms_num", "bathrooms", "số phòng tắm"]
# Các cột phân loại
CATS = ["type", "city", "location", "district", "ward", "street", "direction", "position", "quality"]
TEXT_COL = "features"


# -------------------------
# --- Load dữ liệu raw 
# -------------------------
def load_raw():
    if not RENTAL.exists() or not SALE.exists():
        raise FileNotFoundError("Đặt rental_real_estate.csv & sale_real_estate.csv vào data/raw/")
    r = pd.read_csv(RENTAL, encoding="utf-8-sig")
    s = pd.read_csv(SALE, encoding="utf-8-sig")

   
    if "type" not in r.columns: r["type"] = "Cho Thuê"
    if "type" not in s.columns: s["type"] = "Bán"

    cols = sorted(set(r.columns).union(s.columns))
    return pd.concat([r.reindex(columns=cols), s.reindex(columns=cols)], ignore_index=True)


#  Clean dữ liệu 
def clean(df):
    df = df.copy()
    # 1. Chuẩn hóa tên cột
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # 2. Tách địa chỉ
    address_col = next((c for c in ["address", "location"] if c in df.columns), None)
    if address_col:
        df[['city_temp', 'district_temp']] = df[address_col].apply(lambda x: pd.Series(split_address(x)))
        df['district'] = df['district_temp']
        df['city'] = df['city_temp']
        df = df.drop(columns=['district_temp', 'city_temp'], errors='ignore')
    else:
        df['city'] = 'unknown'
        df['district'] = 'unknown'
    if 'address' in df.columns:
        df = df.rename(columns={'address': 'location'})

    # 3. Chuẩn hóa Diện tích & Giá
    area_col = next((c for c in AREA_CANDIDATES if c in df.colusmns), None)
    price_col = next((c for c in PRICE_CANDIDATES if c in df.columns), None)
    df["_area_m2"] = df[area_col].apply(parse_area_m2) if area_col else np.nan
    df["_price_million"] = df[price_col].apply(parse_price_vn) if price_col else np.nan

    # 4. Xử lý cột Số phòng ngủ/tắm 
    bedroom_col = next((c for c in BEDROOMS_CANDIDATES if c in df.columns), None)
    bathroom_col = next((c for c in BATHROOMS_CANDIDATES if c in df.columns), None)

    # Lấy cột bedrooms_num và bathrooms_num, chuyển sang kiểu số, fillna bằng 0
    df["bedrooms_num"] = df[bedroom_col].astype(float).fillna(0).astype(int) if bedroom_col else 0
    df["bathrooms_num"] = df[bathroom_col].astype(float).fillna(0).astype(int) if bathroom_col else 0

    # 5. Thêm cột raw_price & price_unit
    df["raw_price"] = df["_price_million"]
    df["price_unit"] = "triệu"
    for c in ["_area_m2", "_price_million"]:
        # Giữ nguyên giá trị NaN để không làm sai lệch tính toán median sau
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)

    # 6. Impute median cho Area và Price 
    median_area = df["_area_m2"].median(skipna=True)
    median_price = df["_price_million"].median(skipna=True)

    df["_area_m2"] = df["_area_m2"].fillna(median_area)
    df["_price_million"] = df["_price_million"].fillna(median_price)

    # 7. Xử lý cột phân loại và cột text 
    for c in CATS:
        if c in df.columns:
            df[c] = df[c].astype(str).replace('nan', 'unknown').replace('', 'unknown')
        else:
            df[c] = "unknown"
    if TEXT_COL in df.columns:
        df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str).str.lower()
    else:
        df[TEXT_COL] = ""

    df = df[df['city'] != 'unknown'].copy()
    df.to_csv(CLEAN / "houses_clean.csv", index=False, encoding="utf-8-sig")
    df.to_parquet(CLEAN / "houses_clean.parquet", index=False)
    return df



def start_encode_and_save(df):
    # Cột phân loại dùng cho OneHotEncoder
    categorical_cols = [c for c in CATS if c in df.columns and c != 'city' and c != 'quality' and c != 'type']

    # Cột số cần imputation
    num_cols = ["_area_m2", "bedrooms_num", "bathrooms_num"]  # <-- CẬP NHẬT CỘT SỐ

   

    #  Huấn luyện OneHotEncoder
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(df[categorical_cols])

    #  Huấn luyện SimpleImputer 
    num_imp = SimpleImputer(strategy="median").fit(df[num_cols])

    #  Lưu encoders
    dump({"onehot": ohe,
          "categorical_cols": categorical_cols,
          "num_imputer": num_imp,
          "num_cols": num_cols,  
          "text_col": TEXT_COL},
         MODELS / "encoders_day1.joblib")
    print("Saved:", MODELS / "encoders_day1.joblib")



def save_to_sqlite(df, db_path="houses.db"):
    DB_COLUMNS = [c for c in df.columns if
                  c in CATS + ["_area_m2", "_price_million", "raw_price", "price_unit", TEXT_COL,
                               "bedrooms_num", "bathrooms_num"]]  
    df_db = df[DB_COLUMNS].copy()
    df_db = df_db.reset_index(drop=True)
    df_db.insert(0, "id", df_db.index + 1)  # Thêm cột id tự động
    df_db = df_db.rename(columns={
        "_area_m2": "area",
        "_price_million": "price" 
    })
    engine = create_engine(f"sqlite:///{db_path}", echo=False)
    table_name = "House"
    df_db.to_sql(table_name, engine, if_exists="replace", index=False)
    print(f" Đã lưu {len(df_db)} dòng vào bảng '{table_name}' trong {db_path}")


#  Hàm Tìm Kiếm Mới 
def search_houses(city, district, min_price_ty, max_price_ty, min_area_m2, db_path="houses.db"):
    
    try:
        min_price_million = float(min_price_ty) * 1000
        max_price_million = float(max_price_ty) * 1000
        min_area_m2 = float(min_area_m2)
    except ValueError:
        print(" Lỗi: Giá trị nhập vào không hợp lệ.")
        return pd.DataFrame()

    engine = create_engine(f"sqlite:///{db_path}")

    
    city_db = str(city).strip().title()
    district_db = str(district).strip().title().replace('Quận', '').replace('Huyện', '').replace('Thị Xã',
                                                                                                 '').strip() 

    query = f"""
    SELECT * FROM House
    WHERE city = '{city_db}'
      AND district = '{district_db}'
      AND area >= {min_area_m2}
      AND price BETWEEN {min_price_million} AND {max_price_million}
    """

    try:
        df_results = pd.read_sql(query, engine)
        print(f" Tìm thấy {len(df_results)} kết quả.")
        return df_results
    except Exception as e:
        print(f" Lỗi khi truy vấn DB: {e}")
        return pd.DataFrame()



if __name__ == "__main__":
    raw = load_raw()
    clean_df = clean(raw)
    start_encode_and_save(clean_df)
    save_to_sqlite(clean_df, "houses.db")
    print("\n" + "=" * 50)
    print(" Day1 hoàn tất: clean + encode + load SQLite")
    print("=" * 50 + "\n")