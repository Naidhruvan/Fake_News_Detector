import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import tensorflow as tf
data=pd.read_csv("fake_news_dataset.csv")
print(data.columns)
vectorizer=TfidfVectorizer(max_features=10000,stop_words="english")
x=vectorizer.fit_transform(data["text"]+data["title"])
y=data["label"].isin(["REAL"]).astype(bool)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=tf.keras.models.Sequential()

model.add(tf.keras.layers.Dense(512, activation="relu"))
model.add(tf.keras.layers.Dense(128, activation="relu"))
model.add(tf.keras.layers.Dense(16, activation="relu"))
model.add(tf.keras.layers.Dense(2, activation="softmax"))
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train,y_train,epochs=4)
val_loss,val_acc=model.evaluate(x_test,y_test)
print(val_loss,val_acc)
model.save('news.keras')
import joblib

# Save vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")
print("Vectorizer saved as vectorizer.pkl")