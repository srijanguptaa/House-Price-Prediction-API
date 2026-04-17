import requests

url = "http://127.0.0.1:5000/predict"

data = {
  "area": 2000,
  "bedrooms": 3,
  "bathrooms": 2,
  "stories": 2,
  "guestroom": "no",
  "basement": "no",
  "hotwaterheating": "no",
  "airconditioning": "yes",
  "parking": 1,
  "prefarea": "yes",
  "furnishingstatus": "furnished"
}

response = requests.post(url, json=data)
print(response.json())