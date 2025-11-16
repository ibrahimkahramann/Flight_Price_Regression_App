from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

try:
    model = pickle.load(open('model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    print("Model ve Scaler başarıyla yüklendi.")
except Exception as e:
    print(f"HATA: model.pkl veya scaler.pkl yüklenemedi. Dosyaların olduğundan emin olun. Hata: {e}")

MODEL_COLUMNS = [
    'departure_time', 'stops', 'arrival_time', 'class', 'duration', 'days_left',
    'airline_Air_India', 'airline_GO_FIRST', 'airline_Indigo', 'airline_SpiceJet',
    'airline_Vistara', 'source_city_Chennai', 'source_city_Delhi',
    'source_city_Hyderabad', 'source_city_Kolkata', 'source_city_Mumbai',
    'destination_city_Chennai', 'destination_city_Delhi',
    'destination_city_Hyderabad', 'destination_city_Kolkata'
]

TIME_MAP = {
    'Early_Morning': 0, 'Morning': 1, 'Afternoon': 2, 
    'Evening': 3, 'Night': 4, 'Late_Night': 5
}
STOPS_MAP = {'zero': 0, 'one': 1, 'two_or_more': 2}
CLASS_MAP = {'Economy': 0, 'Business': 1}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form_data = request.form.to_dict()
        
        user_input_df = pd.DataFrame(columns=MODEL_COLUMNS)
        user_input_df.loc[0] = 0
        
        user_input_df['departure_time'] = TIME_MAP[form_data['departure_time']]
        user_input_df['stops'] = STOPS_MAP[form_data['stops']]
        user_input_df['arrival_time'] = TIME_MAP[form_data['arrival_time']]
        user_input_df['class'] = CLASS_MAP[form_data['class']]
        user_input_df['duration'] = float(form_data['duration'])
        user_input_df['days_left'] = int(form_data['days_left'])
        
        if form_data['airline'] != 'AirAsia':
            user_input_df['airline_' + form_data['airline']] = 1
            
        if form_data['source_city'] != 'Bangalore':
            user_input_df['source_city_' + form_data['source_city']] = 1
            
        if form_data['destination_city'] != 'Bangalore': 
            if form_data['destination_city'] != 'Mumbai':
                user_input_df['destination_city_' + form_data['destination_city']] = 1

        scaled_input = scaler.transform(user_input_df)
        
        prediction = model.predict(scaled_input)
        final_price = prediction[0]
        
        if final_price < 0:
            prediction_text = "Tahmini Uçuş Fiyatı: (Minimumun altında - ~2000 INR)"
        else:
            prediction_text = f"Tahmini Uçuş Fiyatı: {final_price:.2f} INR"

    except Exception as e:
        prediction_text = f"Bir hata oluştu. Girdilerinizi kontrol edin. Hata: {e}"

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)