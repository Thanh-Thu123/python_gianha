

from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import foreign 
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import ast
import pytz 
from werkzeug.security import generate_password_hash, check_password_hash
import re 
import joblib 
from pathlib import Path



VN_TZ = pytz.timezone('Asia/Ho_Chi_Minh') 
BASE = Path(__file__).resolve().parent


DB_PATH = BASE / "houses.db"      # Database chính cho dữ liệu nhà 
USERS_DB_PATH = BASE / "users.db" # Database riêng cho người dùng 
MODELS_DIR = BASE / "models"
ENCODER_PATH = MODELS_DIR / "encoders_day1.joblib"
MODEL_SALE_PATH = MODELS_DIR / "voting_model_sale.joblib"
SCALER_SALE_PATH = MODELS_DIR / "num_scaler_sale.joblib"
MODEL_RENT_PATH = MODELS_DIR / "voting_model_rental.joblib"
SCALER_RENT_PATH = MODELS_DIR / "num_scaler_rental.joblib"

app = Flask(__name__)

print(" Đang tải AI Models...")
try:
    # 1. Load Encoder chung
    loaded_encoder_data = joblib.load(ENCODER_PATH)
    ONEHOT_ENCODER = loaded_encoder_data["onehot"]
    CAT_COLS = loaded_encoder_data["categorical_cols"]
    NUM_COLS = loaded_encoder_data.get("num_cols", ["area", "bedrooms_num", "bathrooms_num"])

    # 2. Load Model & Scaler BÁN
    MODEL_SALE = joblib.load(MODEL_SALE_PATH)
    SCALER_SALE = joblib.load(SCALER_SALE_PATH)

    # 3. Load Model & Scaler CHO THUÊ
    MODEL_RENT = joblib.load(MODEL_RENT_PATH)
    SCALER_RENT = joblib.load(SCALER_RENT_PATH)
    
    print(" Đã tải xong AI Models!")
except Exception as e:
    print(f" LỖI TẢI MODEL: {e}")
    print(" Hãy chắc chắn bạn đã chạy 'prepareday2.py' thành công trước.")
    MODEL_SALE = None # Đặt None để xử lý lỗi nếu chưa có model

# 2. Cấu hình Database Mặc định (houses.db)
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}" 
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.secret_key = "super_secret_key_2025" 

# 3. Cấu hình Database phụ (users.db) qua SQLALCHEMY_BINDS
app.config["SQLALCHEMY_BINDS"] = {
    'users_db': f"sqlite:///{USERS_DB_PATH}"
}

db = SQLAlchemy(app)

#  MODEL (SQLAlchemy) 
class House(db.Model):
    # House dùng DB mặc định: houses.db
    __tablename__ = "House"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    type = db.Column(db.String)
    city = db.Column(db.String)
    location = db.Column(db.String)
    district = db.Column(db.String)
    ward = db.Column(db.String)
    street = db.Column(db.String)
    direction = db.Column(db.String)
    position = db.Column(db.String)
    quality = db.Column(db.String)
    features = db.Column(db.String)
    area = db.Column(db.Float)
    price = db.Column(db.Float)
    bedrooms_num = db.Column(db.Integer)
    bathrooms_num = db.Column(db.Integer)

    def to_dict(self):
        is_sale = self.type and self.type.lower() in ['bán', 'sale']
        if is_sale and self.price is not None:
            price_for_ui = round(self.price / 1000, 3)
            unit = "Tỷ VNĐ"
        elif self.price is not None:
            price_for_ui = round(self.price, 2)
            unit = "Triệu/Tháng"
        else:
            price_for_ui = None
            unit = "Liên hệ"
        return {
            "id": self.id, "type": self.type, "price": price_for_ui,
            "area": self.area, "city": self.city, "location": self.location,
            "district": self.district, "ward": self.ward, "street": self.street,
            "direction": self.direction, "position": self.position, "quality": self.quality,
            "features": self.features, "bedrooms_num": self.bedrooms_num,  
            "bathrooms_num": self.bathrooms_num, "price_unit": unit
        }

class User(db.Model):
    # GÁN MODEL  VÀO DATABASE  'users_db'
    __bind_key__ = 'users_db' 
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(100), unique=True, nullable=False) # Tên hiển thị
    email = db.Column(db.String(100), unique=True, nullable=False)    # Email (bắt buộc @gmail.com)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow) 

class SearchHistory(db.Model):
    # GÁN MODEL NÀY VÀO DATABASE PHỤ 'users_db'
    __bind_key__ = 'users_db'
    __tablename__ = "search_history"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    # Cột ID: không dùng db.ForeignKey
    user_id = db.Column(db.Integer, nullable=False) 
    search_data = db.Column(db.Text, nullable=False)
    result_count = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # FIX MỐI QUAN HỆ: Dùng primaryjoin và foreign() 
    user = db.relationship(
        "User", 
        backref="histories", 
        primaryjoin=User.id == foreign(user_id) 
    )


#  HÀM LÀM SẠCH (HELPER)

def clean_categorical_input(value_str):
    s = str(value_str)
    s = re.sub(r'[·•*_]', '', s, flags=re.UNICODE)
    s = re.sub(r'^\s*-\s*', '', s, flags=re.UNICODE)
    s = re.sub(r'\s*-\s*', '-', s, flags=re.UNICODE)
    s = re.sub(r'\s+', ' ', s, flags=re.UNICODE)
    s = s.strip()
    if not s or s == 'nan':
        return 'unknown'
    return s

#  ROUTES 
@app.route("/", methods=["GET"])
def index():
    if not session.get("user_id"):
        flash("Vui lòng đăng nhập để sử dụng chức năng tìm kiếm.")
        return redirect(url_for("login"))
    return render_template("search.html")

@app.route("/search", methods=["POST"])
def search():
    if request.is_json:
        data = request.get_json()
    else:
        data = request.form.to_dict()
    if not data or not any(str(v).strip() for v in data.values()):
        return jsonify([]), 200

    filters = []
    chars_to_strip = ' -•_*' 

    if data.get("type"):
        type_val = data["type"].strip().lower()
        db_type_cleaned = func.trim(func.lower(House.type), chars_to_strip)
        if type_val == 'bán':
            filters.append(db_type_cleaned.in_(['bán', 'sale']))
        elif type_val == 'cho thuê':
            filters.append(db_type_cleaned.in_(['cho thuê', 'rent']))

    if data.get("city"):
        city_val = clean_categorical_input(data["city"]).lower()
        db_city_cleaned = func.trim(func.lower(House.city), chars_to_strip)
        filters.append(db_city_cleaned == city_val)

    if data.get("district"):
        district_val = clean_categorical_input(data["district"]).lower()
        db_col_cleaned = func.trim(func.lower(House.district), chars_to_strip)
        search_terms = []
        search_terms.append(db_col_cleaned == district_val)
        if district_val.isdigit():
            search_terms.append(func.lower(House.district).like(f"%quận {district_val}%"))
            search_terms.append(func.lower(House.district).like(f"%huyện {district_val}%"))
        if search_terms:
            filters.append(or_(*search_terms))

    if data.get("direction"):
        dir_val = clean_categorical_input(data["direction"])
        db_dir_cleaned = func.trim(House.direction, chars_to_strip)
        filters.append(db_dir_cleaned == dir_val)

    try:
        area = float(str(data.get("area", "")).replace(",", ".")) if data.get("area") else 0
    except:
        area = 0
    try:
        price_min = float(str(data.get("price_min", "")).replace(",", ".")) if data.get("price_min") else 0
        price_max = float(str(data.get("price_max", "")).replace(",", ".")) if data.get("price_max") else 0
    except:
        price_min = 0
        price_max = 0

    type_val = data.get("type", "Bán").strip().lower()
    if type_val == 'cho thuê':
        PRICE_MIN_MILLION = price_min 
        PRICE_MAX_MILLION = price_max
    else:
        PRICE_MIN_MILLION = price_min * 1000
        PRICE_MAX_MILLION = price_max * 1000

    if area > 0:
        filters.append(House.area >= area)
    if PRICE_MIN_MILLION > 0:
        filters.append(House.price >= PRICE_MIN_MILLION)
    if PRICE_MAX_MILLION > 0:
        filters.append(House.price <= PRICE_MAX_MILLION)

    if not filters:
        return jsonify([]), 200

    try:
        query = House.query.filter(and_(*filters)).order_by(House.price.desc()).limit(50).all()
        result = [h.to_dict() for h in query]

        try:
            if session.get("user_id"):
                raw_data = request.get_json(silent=True) or request.form.to_dict()
                vn_time = datetime.now(VN_TZ).replace(tzinfo=None) 
                
                # Lưu lịch sử tìm kiếm vào users.db
                history = SearchHistory(
                    user_id=session["user_id"],
                    search_data=str(raw_data),
                    result_count=len(result),
                    created_at=vn_time 
                )
                db.session.add(history)
                db.session.commit()
        except Exception as e:
            db.session.rollback()

        return jsonify(result)
    
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": "Lỗi truy vấn DB"}), 500

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    if MODEL_SALE is None:
        return jsonify({"status": "error", "error": "AI Model chưa được tải."}), 500

    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        
        # XỬ LÝ LOẠI GIAO DỊCH
        raw_type = data.get('type', 'Bán')
        type_clean = clean_categorical_input(raw_type).lower()
        
        if type_clean in ['cho thuê', 'rent']:
            current_model = MODEL_RENT
            current_scaler = SCALER_RENT
            unit = "Triệu/Tháng"
            input_type_for_ai = "Cho Thuê" 
        else:
            current_model = MODEL_SALE
            current_scaler = SCALER_SALE
            unit = "Tỷ VNĐ"
            input_type_for_ai = "Bán"

        #  XỬ LÝ TÊN QUẬN (Thêm chữ "Quận" nếu chỉ có số) 
        district_raw = clean_categorical_input(data.get('district'))
        if district_raw.isdigit():
            district_for_ai = f"Quận {district_raw}"
        else:
            district_for_ai = district_raw

        #  CHUẨN BỊ DỮ LIỆU 
        input_data = {
            "type": input_type_for_ai, 
            "city": clean_categorical_input(data.get('city')),
            "district": district_for_ai,
            "area": float(str(data.get('area', 0)).replace(",", ".")),
            "bedrooms_num": float(data.get('bedrooms_num', 0)),
            "bathrooms_num": float(data.get('bathrooms_num', 0))
        }

        # --- DEBUG: In ra terminal để kiểm tra xem dữ liệu đúng chưa ---
        print(f" Dữ liệu gửi vào AI: {input_data['type']} | {input_data['district']} | {input_data['area']}m2")

        #  TIỀN XỬ LÝ & DỰ ĐOÁN 
        df_input = pd.DataFrame([input_data])
        X_num = df_input[NUM_COLS].values
        X_num_scaled = current_scaler.transform(X_num)

        for col in CAT_COLS:
             if col not in df_input.columns:
                 df_input[col] = 'unknown'
        
        X_cat = ONEHOT_ENCODER.transform(df_input[CAT_COLS])
        if hasattr(X_cat, "toarray"):
            X_cat = X_cat.toarray()

        X_final = np.hstack([X_num_scaled, X_cat])
        
        #  LẤY KẾT QUẢ
        predicted_price = current_model.predict(X_final)[0]
        
        #  In giá trị thô ra terminal 
        print(f" GIÁ RAW TỪ AI: {predicted_price:,.0f} VNĐ")

        # ĐỊNH DẠNG HIỂN THỊ 
        # Model học đơn vị "Triệu VNĐ", nên đầu ra predicted_price là "Triệu"
        
        # In ra Terminal để kiểm tra giá trị thực sự AI trả về là bao nhiêu
        print(f" GIÁ GỐC AI DỰ ĐOÁN: {predicted_price:,.0f} (Đơn vị: Triệu VNĐ)")

        if unit == "Tỷ VNĐ":
            # Muốn ra Tỷ: Lấy Triệu chia 1000 (Ví dụ: 5000 Triệu / 1000 = 5 Tỷ)
            price_display = predicted_price / 1000  
            formatted_price = f"{price_display:.2f}".replace('.', ',')
        else:
            # Muốn ra Triệu/Tháng
            price_display = predicted_price 
            formatted_price = f"{price_display:,.2f}".replace('.', ',')

        return jsonify({
            "status": "success",
            "predicted_price": formatted_price,
            "unit": unit,
            "ai_used": True
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "error": str(e)}), 500
        
@app.route("/districts", methods=["GET"])
def get_districts():
    selected_city = request.args.get('city')
    query = db.session.query(House.district).distinct()
    chars_to_strip = ' -•_*' 
    if selected_city:
        city_clean = clean_categorical_input(selected_city).lower()
        db_city_cleaned = func.trim(func.lower(House.city), chars_to_strip)
        query = query.filter(db_city_cleaned == city_clean)
    query = query.filter(House.district.isnot(None)).filter(House.district != '')
    raw_districts = [d[0] for d in query.all()] 
    cleaned_districts = set() 
    for district in raw_districts:
        clean_name = clean_categorical_input(district)
        if clean_name != 'unknown' and clean_name: 
            cleaned_districts.add(clean_name)
    final_list = sorted(list(cleaned_districts))
    return jsonify(final_list)

@app.route("/cities", methods=["GET"])
def get_cities():
    query = db.session.query(House.city).distinct()
    query = query.filter(House.city.isnot(None)).filter(House.city != '')
    raw_cities = [c[0] for c in query.all()]
    cleaned_cities = set()
    for city in raw_cities:
        clean_name = clean_categorical_input(city)
        if clean_name != 'unknown' and clean_name:
            cleaned_cities.add(clean_name)
    final_list = sorted(list(cleaned_cities))
    return jsonify(final_list)

#  AUTH & HISTORY ROUTES 
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        display_name = request.form.get("username").strip() 
        email = request.form.get("email").strip()
        password = request.form.get("password")
        
        # 1. KIỂM TRA THIẾU THÔNG TIN
        if not display_name or not email or not password:
            flash("Vui lòng nhập đủ thông tin (Tên đăng nhập, Email và Mật khẩu).")
            return render_template("register.html")
        
        # 2. KIỂM TRA ĐỊNH DẠNG GMAIL CHO CỘT EMAIL
        if not re.match(r"^[a-zA-Z0-9._%+-]+@gmail\.com$", email): 
            flash("Email phải có định dạng @gmail.com hợp lệ.")
            return render_template("register.html")
        
        # 3. KIỂM TRA RÀNG BUỘC MẬT KHẨU
        if len(password) < 8: 
            flash("Mật khẩu phải có tối thiểu 8 ký tự.")
            return render_template("register.html")
            
        if not re.search(r'[A-Z]', password):
            flash("Mật khẩu phải chứa ít nhất 1 chữ cái viết hoa.")
            return render_template("register.html")
            
        if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password): 
            flash("Mật khẩu phải chứa ít nhất 1 ký tự đặc biệt.")
            return render_template("register.html")

        # 4. KIỂM TRA TỒN TẠI (KIỂM TRA CẢ 2 CỘT)
        existing_user_by_name = User.query.filter(User.username == display_name).first()
        if existing_user_by_name:
            flash("Tên đăng nhập này đã được sử dụng.")
            return render_template("register.html")
        
        existing_user_by_email = User.query.filter(User.email == email).first()
        if existing_user_by_email:
            flash("Email này (@gmail.com) đã được sử dụng.")
            return render_template("register.html")
            
        # 5. LƯU NGƯỜI DÙNG MỚI vào users.db
        vn_time = datetime.now(VN_TZ).replace(tzinfo=None)
        hashed = generate_password_hash(password)
        user = User(username=display_name, email=email, password=hashed, created_at=vn_time) 
        db.session.add(user)
        db.session.commit()
        flash("Đăng ký thành công! Mời bạn đăng nhập.")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        # Cho phép người dùng đăng nhập bằng tên đăng nhập hoặc email
        username_or_email = request.form.get("username").strip() 
        password = request.form.get("password").strip()
        
        # Truy vấn User (users.db): tìm kiếm theo cả username và email
        user = User.query.filter(
            or_(User.username == username_or_email, User.email == username_or_email)
        ).first() 
        
        if user and check_password_hash(user.password, password):
            session["user_id"] = user.id
            session["username"] = user.username # Lưu tên hiển thị
            flash("Đăng nhập thành công!")
            return redirect(url_for("index"))
        else:
            flash("Sai tên đăng nhập/Email hoặc mật khẩu.")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("Bạn đã đăng xuất.")
    return redirect(url_for("login"))

@app.after_request
def after_request_func(response):
    return response

@app.route("/history")
def history():
    if not session.get("user_id"):
        return redirect(url_for("login"))
    user_id = session["user_id"]
    # Truy vấn SearchHistory (users.db)
    histories = (
        SearchHistory.query.filter_by(user_id=user_id)
        .order_by(SearchHistory.created_at.desc())
        .all()
    )
    for history in histories:
        try:
            history.parsed_data = ast.literal_eval(history.search_data)
        except:
            history.parsed_data = {"raw_data": history.search_data}
        try:
            naive_dt = history.created_at
            aware_dt = VN_TZ.localize(naive_dt) 
            history.local_created_at = aware_dt
        except Exception as e:
            history.local_created_at = history.created_at
            
    return render_template("history.html", histories=histories, username=session.get("username"))

@app.route("/detail/<int:house_id>")
def detail(house_id):
    house = House.query.get(house_id)
    if not house:
        flash("Không tìm thấy thông tin nhà.")
        return redirect(url_for("index"))
    
    return render_template("detail.html", house=house)


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)