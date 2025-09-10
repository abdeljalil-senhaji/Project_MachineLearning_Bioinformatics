# amyloid_predictor.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Chargement des données
df = pd.read_csv("igl_data.csv")
print("Données chargées :", df.shape)
print(df['label'].value_counts())

# 2. Encodage des séquences
# Méthode simple : "k-mers" (sous-séquences de longueur k)
# Ici, on prend des k-mers de longueur 3 (tri-peptides)
def get_kmers(sequence, k=3):
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]

df['kmers'] = df['sequence'].apply(lambda x: ' '.join(get_kmers(x, k=3)))

# 3. Vectorisation (Bag-of-words sur les k-mers)
vectorizer = CountVectorizer(analyzer='word', ngram_range=(1,1), lowercase=False)
X = vectorizer.fit_transform(df['kmers'])
y = df['label'].values

print("Matrice des features :", X.shape)

# 4. Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 5. Entraînement du modèle
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Évaluation
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n=== Résultats ===")
print("AUC :", roc_auc_score(y_test, y_proba))
print(classification_report(y_test, y_pred))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Non-amylo', 'Amylo'], yticklabels=['Non-amylo', 'Amylo'])
plt.title("Matrice de confusion")
plt.ylabel("Vrai label")
plt.xlabel("Prédit")
plt.show()

# 7. Interprétabilité : quelles features (k-mers) sont importantes ?
feature_names = vectorizer.get_feature_names_out()
importances = model.feature_importances_
indices = np.argsort(importances)[::-1][:20]  # Top 20

print("\n=== Top 20 k-mers importants ===")
for i in indices:
    print(f"{feature_names[i]} : {importances[i]:.4f}")

# 8. Fonction de prédiction pour une nouvelle séquence
def predict_amyloidogenicity(seq, k=3):
    kmers = ' '.join([seq[i:i+k] for i in range(len(seq) - k + 1)])
    X_seq = vectorizer.transform([kmers])
    proba = model.predict_proba(X_seq)[0, 1]
    pred = model.predict(X_seq)[0]
    return pred, proba

# Test
test_seq = "DIQMTQSPSSLSASVGDRVTITCRASQDISKYLNWYQQKPGKAPKLLIYDTSRLHTGVPSSRFSGSGSGTDFTLTISSLQPEDFATYYCQQYDNLPWTFGQGTKVEIK"
pred, proba = predict_amyloidogenicity(test_seq)
print(f"\nSéquence test : {test_seq}")
print(f"Prédiction : {'Amyloïdogène' if pred == 1 else 'Non-amyloïdogène'} (proba = {proba:.3f})")