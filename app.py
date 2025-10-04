from flask import Flask, render_template, request, jsonify
import joblib
import folium
from geopy.geocoders import Nominatim

# Load ML model and vectorizer
clf = joblib.load("models/flu_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Flask app
app = Flask(__name__)
geolocator = Nominatim(user_agent="flu_mapper")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text")
    location = request.form.get("location")

    # Transform text and predict
    X = vectorizer.transform([text])
    proba = clf.predict_proba(X)[0, 1]
    pred = int(clf.predict(X)[0])

    # Try geocoding location
    mapped = False
    lat, lon = None, None
    if location:
        try:
            loc = geolocator.geocode(location)
            if loc:
                lat, lon = loc.latitude, loc.longitude
                mapped = True
        except:
            pass

    # Create map if location found
    map_html = None
    if mapped:
        flu_map = folium.Map(location=[lat, lon], zoom_start=4)
        folium.Marker([lat, lon], popup=f"{text} ({pred})").add_to(flu_map)
        map_html = flu_map._repr_html_()

    return render_template("index.html", 
                           text=text, 
                           location=location,
                           flu_proba=proba,
                           pred=pred,
                           mapped=mapped,
                           map_html=map_html)

if __name__ == "__main__":
    app.run(debug=True)
