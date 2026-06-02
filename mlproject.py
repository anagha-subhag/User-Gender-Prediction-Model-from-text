import kagglehub
import os
import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


nltk.download('stopwords')
nltk.download('punkt')

dataset_path = kagglehub.dataset_download("rtatman/blog-authorship-corpus")
csv_path = os.path.join(dataset_path, "blogtext.csv")


# LOAD CSV

df = pd.read_csv(csv_path)
df = df[["gender", "text"]]


# SAMPLE 60,000 rows

df = df.sample(60000, random_state=42).reset_index(drop=True)

# CLEAN TEXT

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_text"] = df["text"].apply(clean_text)



from sklearn.model_selection import train_test_split

X = df["clean_text"]
y = df["gender"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
) 


# define function for function words
stop_words = set(stopwords.words('english'))

# Helper functions to separate text
def get_function_words_only(text):
    words = nltk.word_tokenize(text.lower())
    # Keep ONLY words that ARE in the stopword list
    return " ".join([w for w in words if w in stop_words])

# function for topic words(content words)
def get_content_words_only(text):
    words = nltk.word_tokenize(text.lower())
    # Keep ONLY words that are NOT in the stopword list
    return " ".join([w for w in words if w not in stop_words and w.isalpha()])

print("Processing text... this might take a moment for large datasets.")
df['text_style_only'] = df['text'].apply(get_function_words_only)
df['text_topic_only'] = df['text'].apply(get_content_words_only)

# Define Target
y = df['gender']


#EXPERIMENT A: STYLE (Function Words Only)

print("\n--- EXPERIMENT A: Testing Stylistic Features (Function Words) ---")
X_style = df['text_style_only']
X_train_s, X_test_s, y_train, y_test = train_test_split(X_style, y, test_size=0.2, random_state=42)

# Vectorize (Use limited max_features to prevent overfitting)
tfidf_style = TfidfVectorizer(max_features=1000) 
X_train_s_vec = tfidf_style.fit_transform(X_train_s)
X_test_s_vec = tfidf_style.transform(X_test_s)

# Train Model
model_style = LogisticRegression(max_iter=1000)
model_style.fit(X_train_s_vec, y_train)

# Evaluate
pred_style = model_style.predict(X_test_s_vec)
acc_style = accuracy_score(y_test, pred_style)
print(f"Accuracy using ONLY Function Words (Style): {acc_style:.4f}")



# 3. EXPERIMENT B: TOPIC (Content Words Only)

print("\n--- EXPERIMENT B: Testing Topic Preferences (Content Words) ---")
X_topic = df['text_topic_only']

X_train_t, X_test_t, y_train, y_test = train_test_split(X_topic, y, test_size=0.2, random_state=42)

# Vectorize
tfidf_topic = TfidfVectorizer(max_features=9000) 
X_train_t_vec = tfidf_topic.fit_transform(X_train_t)
X_test_t_vec = tfidf_topic.transform(X_test_t)

# Train Model
model_topic = LogisticRegression(max_iter=1000)
model_topic.fit(X_train_t_vec, y_train)

# Evaluate
pred_topic = model_topic.predict(X_test_t_vec)
acc_topic = accuracy_score(y_test, pred_topic)
print(f"Accuracy using ONLY Content Words (Topic): {acc_topic:.4f}")




#DETAILED EVALUATION & VISUALIZATION


print("\n================ RESULTS ================")
print(f"Style Accuracy (Function Words): {acc_style:.2%}")
print(f"Topic Accuracy (Content Words):  {acc_topic:.2%}")

# Precision, Recall, F1
print("\n--- DETAILED METRICS: Experiment A (Style) ---")
print(classification_report(y_test, pred_style))

print("\n--- DETAILED METRICS: Experiment B (Topic) ---")
print(classification_report(y_test, pred_topic))

# Confusion Matrices (Visual Comparison) 
print("Generating Confusion Matrix Plot...")

fig, ax = plt.subplots(1, 2, figsize=(14, 6))


cm_style = confusion_matrix(y_test, pred_style, labels=model_style.classes_)
disp_style = ConfusionMatrixDisplay(confusion_matrix=cm_style, display_labels=model_style.classes_)
disp_style.plot(ax=ax[0], cmap='Blues', values_format='d') # 'd' means integer format
ax[0].set_title(f'Exp A: Style (Acc: {acc_style:.2%})')

# Plot Topic Matrix (Right)
cm_topic = confusion_matrix(y_test, pred_topic, labels=model_topic.classes_)
disp_topic = ConfusionMatrixDisplay(confusion_matrix=cm_topic, display_labels=model_topic.classes_)
disp_topic.plot(ax=ax[1], cmap='Greens', values_format='d')
ax[1].set_title(f'Exp B: Topic (Acc: {acc_topic:.2%})')

plt.tight_layout()
plt.show()

# Text Conclusion 
print("\n--- CONCLUSION ---")
if acc_topic > acc_style:
    print("Hypothesis SUPPORTED: 'Topic' is a stronger predictor than 'Style'.")
else:
    print("Hypothesis NOT SUPPORTED: 'Style' is equal to or stronger than 'Topic'.")



















    # ==========================================
# 5. FEATURE IMPORTANCE (The "Why")
# ==========================================

def show_top_features(model, vectorizer, model_name, n=20):
    # Get the list of words (features)
    feature_names = vectorizer.get_feature_names_out()
    
    # Get the weights (coefficients) from the model
    # Binary classification has one array of weights.
    # Negative values usually -> Class 0 (Female)
    # Positive values usually -> Class 1 (Male)
    coefs = model.coef_[0]
    
    # Sort them to find the highest and lowest weights
    sorted_indices = np.argsort(coefs)
    
    # Extract top words
    top_female_words = [feature_names[i] for i in sorted_indices[:n]]       # Most Negative
    top_male_words =   [feature_names[i] for i in sorted_indices[-n:][::-1]] # Most Positive
    
    print(f"\n--- Top {n} Predictors for {model_name} ---")
    print(f"FEMALE INDICATORS: {', '.join(top_female_words)}")
    print(f"MALE INDICATORS:   {', '.join(top_male_words)}")

# Check class order to be sure (usually ['female', 'male'])
print(f"\nModel Classes: {model_style.classes_} (Index 0 = Female, Index 1 = Male)")

# Run for Style (Function Words)
show_top_features(model_style, tfidf_style, "STYLE (Function Words)")

# Run for Topic (Content Words)
show_top_features(model_topic, tfidf_topic, "TOPIC (Content Words)")