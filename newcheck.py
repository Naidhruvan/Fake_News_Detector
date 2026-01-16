from sklearn.metrics import classification_report
import tensorflow as tf 
model=tf.keras.models.load_model('news.keras')
import tensorflow as tf
import joblib
vectorizer = joblib.load("vectorizer.pkl")

def predict_news(text):
    # Preprocess
    X = vectorizer.transform([text]).toarray()

    # Get prediction probabilities
    pred = model.predict(X)[0]

    # pred[0] = probability FAKE
    # pred[1] = probability REAL
    fake_prob = float(pred[0]) * 100
    real_prob = float(pred[1]) * 100

    # Choose label
    label = "FAKE" if fake_prob > real_prob else "REAL"

    return {
        "prediction": label,
        "fake_probability": round(fake_prob, 2),
        "real_probability": round(real_prob, 2)
    }

# 🔹 Example usage
if __name__ == "__main__":
    text = input("Enter a news headline/article: ")
    result = predict_news(text)
    print(result)
