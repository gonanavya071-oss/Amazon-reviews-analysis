import joblib
import numpy as np
from preprocess import process_review
from flask import Flask, request, jsonify

app=Flask(__name__)

model=joblib.load('model.joblib')  # Loading the saved model
vectorizer=joblib.load('vectorizer.joblib')  # Loading the saved TF-IDF Vectorizer

@app.route("/predict", methods=["POST"])  # whenever user POSTs data to "/predict",call this function
def predict():
    
    data = request.get_json() # Reading the incoming JSON data
    
    review = data['reviews']  # Extract the review from the dictionary
    
    cleaned = process_review(review) # preprocess the review posted 
    
    features = vectorizer.transform([cleaned]) # extract features from the review 
    
    prediction = model.predict(features) # predict the sentiment 

    return jsonify({
        "prediction": "positive" if str(prediction[0]) == "1" else "negative"}) # output the sentiment jsonify is used to covert python dict to JSON object


@app.route("/health",methods=['GET']) # used to check if the server is running.it'll output {"status":"ok"} if server is running.
def health():
    return jsonify({"status":"ok"}) 

if __name__ == "__main__":
     # app.run(debug=True,host="0.0.0.0",part=5000) # Host:0.0.0.0 means any computer can connect to this host
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT",5000)))

