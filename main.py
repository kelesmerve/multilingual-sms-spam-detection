import re
import numpy as np
import pandas as pd
import joblib
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# --- NLTK verilerini yalnızca eksikse indir ---
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Multilingual stopwords
english_stop_words = set(stopwords.words('english'))
turkish_stop_words = {
    'bir', 'bu', 've', 'ile', 'için', 'de', 'da', 'den', 'dan', 'olan', 'olarak',
    'var', 'yok', 'çok', 'az', 've', 'veya', 'ama', 'fakat', 'ancak', 'lakin',
    'ki', 'şu', 'o', 'ben', 'sen', 'biz', 'siz', 'onlar', 'kendi', 'her',
    'hiç', 'bazı', 'tüm', 'bütün', 'hangi', 'nasıl', 'nerede', 'ne', 'kim'
}

# Multilingual spam keywords
spam_keywords_multilingual = {
    # English
    "won", "free", "win", "congratulations", "urgent", "limited", "offer", 
    "click", "now", "call", "txt", "sms", "prize", "winner", "bonus", 
    "cash", "money", "guaranteed", "risk-free", "100%", "amazing", "deal",
    "subscribe", "unsubscribe", "stop", "reply", "send", "cost", "charge",
    
    # Turkish
    "kazandınız", "ücretsiz", "hediye", "tebrikler", "acil", "sınırlı", 
    "teklif", "tıkla", "ara", "mesaj", "ödül", "para", "nakit", "garantili",
    "risksiz", "müthiş", "anlaşma", "abone", "dur", "cevap", "gönder",
    "ücret", "bedava", "promosyon", "kampanya", "fırsat", "son", "dakika",
    "şans", "çekiliş", "kupon", "indirim", "bonus", "kazan", "hemen"
}

spam_keywords_set = {word.lower() for word in spam_keywords_multilingual}

lemmatizer = WordNetLemmatizer()

def clean_text_multilingual(text):
    """Enhanced text cleaning for multilingual support"""
    if not isinstance(text, str):
        text = str(text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Replace URLs, emails, phone numbers
    text = re.sub(r'http\S+|www\.\S+', ' <URL> ', text)
    text = re.sub(r'\S+@\S+', ' <EMAIL> ', text)
    text = re.sub(r'[\+]?[\d\s\-\(\)]{7,}', ' <PHONE> ', text)
    
    # Turkish character normalization (optional - keep Turkish chars for better embedding)
    # text = text.replace('ğ', 'g').replace('ü', 'u').replace('ş', 's')
    # text = text.replace('ı', 'i').replace('ö', 'o').replace('ç', 'c')
    
    # Remove excessive punctuation but keep some structure
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)
    text = re.sub(r'[.]{3,}', '...', text)
    
    # Remove numbers but keep placeholder patterns
    text = re.sub(r'\d+', ' <NUM> ', text)
    
    # Clean up special characters but preserve Turkish ones
    text = re.sub(r'[^\w\sğüşıöçĞÜŞIÖÇ<>!?.]', ' ', text)
    
    # Clean up whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

class MultilingualEmbeddingVectorizer:
    def __init__(self, model_name='sentence-transformers/paraphrase-multilingual-mpnet-base-v2'):
        self.model = SentenceTransformer(model_name)
        self.scaler = StandardScaler()
        
    def fit(self, X, y=None):
        # Fit scaler on training embeddings
        embeddings = np.array([self.model.encode(text) for text in X])
        self.scaler.fit(embeddings)
        return self
        
    def transform(self, X):
        embeddings = np.array([self.model.encode(text) for text in X])
        return self.scaler.transform(embeddings)
        
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

class ShortTextClassifier:
    def __init__(self):
        self.spam_patterns = [
            r'\b(kazand[ıi]n[ıi]z?|won|win)\b',
            r'\b(ücretsiz|free|bedava)\b', 
            r'\b(tıkla|click|ara|call)\b',
            r'\b(acil|urgent|hemen|now)\b',
            r'\b(ödül|prize|hediye|bonus)\b',
            r'\b(son|last|limited|sınırlı)\b.*\b(dakika|minute|gün|day|saat|hour)\b'
        ]
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.spam_patterns]
    
    def predict_short_text(self, text, cleaned_text):
        """Rule-based classification for very short texts"""
        words = cleaned_text.split()
        
        # Very short messages with spam keywords
        if len(words) <= 3:
            spam_word_count = sum(1 for word in words if word in spam_keywords_set)
            if spam_word_count >= 1:
                return "spam", 0.85
            return "ham", 0.70
        
        # Pattern matching
        pattern_matches = sum(1 for pattern in self.compiled_patterns if pattern.search(text))
        if pattern_matches >= 2:
            return "spam", 0.80
        elif pattern_matches == 1:
            return "spam", 0.65
            
        # URL/Phone/Email heavy messages
        special_tokens = ['<URL>', '<PHONE>', '<EMAIL>']
        special_count = sum(cleaned_text.count(token) for token in special_tokens)
        if special_count >= 2:
            return "spam", 0.75
            
        return None, None

def load_and_prepare_data():
    """Load and prepare the dataset"""
    try:
        # Try to load the dataset
        df = pd.read_csv(r"C:\Users\mervekls\Downloads\datasets\spam.csv", encoding='latin-1')
        if 'Category' in df.columns and 'Message' in df.columns:
            df = df[['Category', 'Message']]
        else:
            # Try different column names
            df.columns = ['label', 'text', 'col3', 'col4', 'col5']
            df = df[['label', 'text']]
        
        df.columns = ['label', 'text']
        
        # Add some Turkish examples for better training (if not present)
        turkish_samples = [
            ('spam', 'Tebrikler! 1000 TL kazandınız. Hemen tıklayın: www.example.com'),
            ('spam', 'ÜCRETSİZ hediye! Son 5 dakika! 0555-123-4567 ara'),
            ('spam', 'ACIL: Hesabınız bloke edilecek. Bilgilerinizi güncelleyin'),
            ('ham', 'Toplantı yarın saat 14:00. Unutma lütfen.'),
            ('ham', 'Akşam yemeği hazır olunca haber ver'),
            ('spam', 'WIN £1000 cash! Text YES to 12345 now!'),
            ('spam', 'URGENT: Your account will be suspended. Click here immediately'),
            ('ham', 'Can you pick up milk on your way home?'),
            ('ham', 'Meeting moved to 3pm tomorrow'),
        ]
        
        # Add Turkish samples to dataset
        turkish_df = pd.DataFrame(turkish_samples, columns=['label', 'text'])
        df = pd.concat([df, turkish_df], ignore_index=True)
        
    except FileNotFoundError:
        print("Dataset file not found. Creating sample dataset...")
        # Create a sample dataset if file is not found
        sample_data = [
            ('spam', 'Congratulations! You have won £1000 cash! Call now 0800-123-456'),
            ('spam', 'URGENT: Your account will be suspended. Click here: www.fake-bank.com'),
            ('spam', 'Free iPhone! Text YES to 12345 to claim your prize now!'),
            ('spam', 'Tebrikler! 1000 TL kazandınız. www.sahte-site.com tıklayın'),
            ('spam', 'ACIL: Hesabınız kapatılacak. Bilgilerinizi 0555-999-8888 ara'),
            ('spam', 'ÜCRETSİZ hediye! Son dakika fırsat! Hemen tıkla'),
            ('ham', 'Can you pick up some milk on your way home?'),
            ('ham', 'Meeting rescheduled to 2pm tomorrow'),
            ('ham', 'Happy birthday! Hope you have a great day'),
            ('ham', 'Toplantı yarın 14:00 da. Unutma lütfen'),
            ('ham', 'Akşam yemeği hazır olunca haber ver bana'),
            ('ham', 'Bugün hava çok güzel, pikniğe gidelim mi?'),
        ] * 50  # Repeat to have enough samples
        
        df = pd.DataFrame(sample_data, columns=['label', 'text'])
    
    return df

def train_multilingual_spam_detector():
    """Train the multilingual spam detection model"""
    print("Loading and preparing data...")
    df = load_and_prepare_data()
    
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution:\n{df['label'].value_counts()}")
    
    # Clean text
    df['clean_text'] = df['text'].apply(clean_text_multilingual)
    
    # Prepare data
    X = df['clean_text']
    y = df['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\nTraining multilingual embedding model...")
    
    # Create embedding pipeline with different classifiers
    embedding_vectorizer = MultilingualEmbeddingVectorizer()
    
    models = {
        "Logistic Regression": Pipeline([
            ("embed", embedding_vectorizer),
            ("clf", LogisticRegression(class_weight='balanced', random_state=42))
        ]),
        "SVM": Pipeline([
            ("embed", embedding_vectorizer),
            ("clf", SVC(probability=True, class_weight='balanced', random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("embed", embedding_vectorizer),
            ("clf", RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
        ])
    }
    
    results = {}
    best_model = None
    best_f1 = 0
    
    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        f1 = f1_score(y_test, y_pred, pos_label='spam')
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n==== {name} Results ====")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score (Spam): {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        results[name] = {
            "model": pipeline,
            "f1_spam": f1,
            "accuracy": accuracy
        }
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_model_name = name
    
    print(f"\nBest model: {best_model_name} (F1-Score: {best_f1:.4f})")
    
    # Save the best model
    joblib.dump(best_model, "multilingual_sms_spam_model.joblib")
    print("Model saved as 'multilingual_sms_spam_model.joblib'")
    
    return best_model

class MultilingualSpamDetector:
    def __init__(self, model_path=None):
        self.model = None
        self.short_text_classifier = ShortTextClassifier()
        
        if model_path:
            try:
                self.model = joblib.load(model_path)
                print(f"Model loaded from {model_path}")
            except:
                print(f"Could not load model from {model_path}, will train new model")
    
    def predict(self, text, confidence_threshold=0.5):
        """Predict if text is spam or ham"""
        if not isinstance(text, str):
            text = str(text)
        
        original_text = text
        cleaned_text = clean_text_multilingual(text)
        
        # Try short text classification first
        short_pred, short_conf = self.short_text_classifier.predict_short_text(original_text, cleaned_text)
        if short_pred is not None:
            return short_pred, short_conf
        
        # Use ML model for longer texts
        if self.model is None:
            return "ham", 0.5  # Default if no model
        
        try:
            prediction = self.model.predict([cleaned_text])[0]
            
            # Get probability if available
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba([cleaned_text])[0]
                classes = self.model.classes_
                spam_idx = list(classes).index('spam')
                confidence = float(probabilities[spam_idx])
            else:
                confidence = 0.6 if prediction == "spam" else 0.4
                
            return prediction, confidence
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return "ham", 0.5

def interactive_test():
    """Interactive testing interface"""
    print("Multilingual SMS Spam Detection System")
    print("=====================================")
    print("Supports: English & Turkish")
    print("Type 'exit' to quit, 'train' to retrain model\n")
    
    # Try to load existing model
    try:
        detector = MultilingualSpamDetector("multilingual_sms_spam_model.joblib")
    except:
        print("No saved model found. Training new model...")
        model = train_multilingual_spam_detector()
        detector = MultilingualSpamDetector()
        detector.model = model
    
    while True:
        text = input("\nEnter SMS text (or 'exit'/'train'): ").strip()
        
        if text.lower() == 'exit':
            print("Goodbye!")
            break
        elif text.lower() == 'train':
            print("Retraining model...")
            model = train_multilingual_spam_detector()
            detector.model = model
            continue
        elif not text:
            continue
        
        prediction, confidence = detector.predict(text)
        
        # Display result with confidence
        status = "🚨 SPAM" if prediction == "spam" else "✅ HAM"
        confidence_bar = "▓" * int(confidence * 20) + "░" * (20 - int(confidence * 20))
        
        print(f"\n{status}")
        print(f"Confidence: {confidence:.2f} [{confidence_bar}]")
        
        if confidence > 0.8:
            print("High confidence prediction")
        elif confidence < 0.6:
            print("Low confidence - manual review recommended")

if __name__ == "__main__":
    # Test samples
    test_messages = [
        "Congratulations! You've won $1000! Click here now!",
        "Can you pick up milk?",
        "Tebrikler! 1000 TL kazandınız! Hemen tıklayın!",
        "Yarın toplantı var, unutma",
        "FREE iPhone! Text YES to win!",
        "Ücretsiz hediye! Son dakika!",
        "How are you doing today?",
        "Nasılsın? Bu akşam müsait misin?",
    ]
    
    print("Testing with sample messages...")
    try:
        detector = MultilingualSpamDetector("multilingual_sms_spam_model.joblib")
    except:
        print("Training new model...")
        model = train_multilingual_spam_detector()
        detector = MultilingualSpamDetector()
        detector.model = model
    
    print("\n" + "="*60)
    print("SAMPLE PREDICTIONS")
    print("="*60)
    
    for msg in test_messages:
        pred, conf = detector.predict(msg)
        status = "🚨 SPAM" if pred == "spam" else "✅ HAM"
        print(f"{status} ({conf:.2f}): {msg}")
    
    print("\n" + "="*60)
    
    # Start interactive mode
    interactive_test()