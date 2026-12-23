
import requests

API_URL = "https://interactions-offer-lawsuit-mistress.trycloudflare.com"
try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=15
    )

    print("Status:", response.status_code)
    print("Response:", response.text)

except requests.RequestException as e:
    print("Connection failed:", e)
