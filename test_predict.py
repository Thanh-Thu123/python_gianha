import requests

def run_test():
    print(" Running test_predict.py...")

    url = "http://127.0.0.1:5000/predict"
    payload = {
        "type": "sale",
        "location": "Hồ Chí Minh",
        "district": "Quận 1",
        "ward": "Bến Nghé",
        "street": "Nguyễn Huệ",
        "direction": "Đông",
        "position": "Mặt tiền",
        "quality": "Cao",
        "_area_m2": 85,
        "_price_vnd": 0
    }

    print("📡 Sending request ...")
    try:
        response = requests.post(url, json=payload, timeout=10)
        print(" Done! Status:", response.status_code)
        print(" Response JSON:", response.json())
    except Exception as e:
        print(" Error:", e)

if __name__ == "__main__":
    print(" Inside main")
    run_test()
