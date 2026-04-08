# ============================================
# Movie Review Sentiment Analysis
# ============================================

# STEP 1: Import all the tools we need
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)
import nltk
import re
nltk.download('stopwords')
from nltk.corpus import stopwords

print("✅ All libraries loaded successfully!")

# ============================================
# STEP 2: Load the dataset
# ============================================
df = pd.read_csv('IMDB Dataset.csv')
print(f"✅ Dataset loaded! Total reviews: {len(df)}")
print(df.head())  # shows first 5 rows

# ============================================
# STEP 3: Clean the text
# ============================================
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'<.*?>', '', text)       # remove HTML tags
    text = re.sub(r'[^a-zA-Z\s]', '', text) # remove punctuation/numbers
    text = text.lower()                      # make lowercase
    words = text.split()
    words = [w for w in words if w not in stop_words]  # remove stopwords
    return ' '.join(words)

print("⏳ Cleaning text... (this may take a minute)")
df['clean_review'] = df['review'].apply(clean_text)
print("✅ Text cleaned!")

# ============================================
# STEP 4: Convert labels to numbers
# ============================================
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# ============================================
# STEP 5: Split into training and testing sets
# ============================================
X = df['clean_review']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"✅ Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

# ============================================
# STEP 6: Convert text to numbers using TF-IDF
# ============================================
vectorizer = TfidfVectorizer(max_features=10000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print("✅ Text converted to numbers (TF-IDF)!")

# ============================================
# STEP 7: Train the model
# ============================================
print("⏳ Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)
print("✅ Model trained!")

# ============================================
# STEP 8: Evaluate the model
# ============================================
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Negative', 'Positive']))

# ============================================
# STEP 9: Confusion Matrix
# ============================================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("✅ Confusion matrix saved!")

# ============================================
# STEP 10: Word Clouds
# ============================================
positive_reviews = ' '.join(df[df['label'] == 1]['clean_review'])
negative_reviews = ' '.join(df[df['label'] == 0]['clean_review'])

# Positive word cloud
wc_pos = WordCloud(width=800, height=400,
                   background_color='white',
                   colormap='Greens').generate(positive_reviews)
plt.figure(figsize=(10, 5))
plt.imshow(wc_pos, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words in POSITIVE Reviews', fontsize=16)
plt.savefig('wordcloud_positive.png')
plt.show()

# Negative word cloud
wc_neg = WordCloud(width=800, height=400,
                   background_color='white',
                   colormap='Reds').generate(negative_reviews)
plt.figure(figsize=(10, 5))
plt.imshow(wc_neg, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words in NEGATIVE Reviews', fontsize=16)
plt.savefig('wordcloud_negative.png')
plt.show()
print("✅ Word clouds saved!")

# ============================================
# STEP 11: Live Demo — Try your own review!
# ============================================
def predict_sentiment(review):
    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = model.predict_proba(vectorized)[0]
    label = "POSITIVE 😊" if prediction == 1 else "NEGATIVE 😞"
    conf_pct = max(confidence) * 100
    print(f"\n📝 Review: {review}")
    print(f"🎬 Prediction: {label} (Confidence: {conf_pct:.1f}%)")

# Test it out!
predict_sentiment("This movie was absolutely amazing, I loved every second of it!")
predict_sentiment("Terrible film, complete waste of time. I hated it.")
predict_sentiment("It was okay, nothing special but not bad either.")
