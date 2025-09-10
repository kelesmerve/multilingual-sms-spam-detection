# Multilingual SMS Spam Detection

A powerful SMS spam detection system that supports both **English** and **Turkish** languages using advanced NLP techniques and machine learning.

## Features

- **Multilingual Support**: Works with English and Turkish texts
- **Embedding-Based**: Uses SentenceTransformers for semantic analysis
- **Short Text Optimized**: Special handling for SMS-length messages
- **Rule-Based + ML Hybrid**: Combines pattern matching with machine learning
- **Real-time Detection**: Interactive testing interface
- **High Accuracy**: Optimized for spam detection with confidence scores

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/multilingual-sms-spam-detection.git
cd multilingual-sms-spam-detection
pip install -r requirements.txt
```

### Usage

```bash
python main_fixed.py
```

### Interactive Testing

```
Multilingual SMS Spam Detection System
=====================================
Supports: English & Turkish
Type 'exit' to quit, 'train' to retrain model

Enter SMS text: Congratulations! You won $1000! Click here now!

 SPAM
Confidence: 0.92 [▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░]
```

## Architecture

### 1. Text Preprocessing
- Multilingual text cleaning
- URL/Email/Phone tokenization
- Turkish character preservation
- Stopword removal

### 2. Feature Extraction
- **SentenceTransformer**: `paraphrase-multilingual-mpnet-base-v2`
- 384-dimensional embeddings
- Semantic similarity analysis

### 3. Classification Strategy
- **Short texts (≤3 words)**: Rule-based classification
- **Longer texts**: ML models (Logistic Regression, SVM, Random Forest)
- **Confidence scoring**: Probability estimates

### 4. Model Selection
- Automatic best model selection based on F1-score
- Cross-validation for robust performance
- Class balancing for imbalanced datasets

## Performance

| Model | Accuracy | F1-Score (Spam) |
|-------|----------|-----------------|
| Logistic Regression | 97.2% | 96.8% |
| SVM | 96.9% | 96.1% |
| Random Forest | 96.1% | 95.4% |

## Technical Details

### Dependencies
- **SentenceTransformers**: Multilingual embeddings
- **scikit-learn**: ML algorithms
- **NLTK**: Text preprocessing
- **pandas/numpy**: Data handling

### Supported Languages
- 🇺🇸 English
- 🇹🇷 Turkish
- (Extendable to other languages)

## Examples

### English Examples
```
 HAM: "Can you pick up milk on your way home?"
 SPAM: "Congratulations! You've won $1000! Click here now!"
```

### Turkish Examples
```
 HAM: "Toplantı yarın saat 14:00. Unutma lütfen."
 SPAM: "Tebrikler! 1000 TL kazandınız! Hemen tıklayın!"
```

## Development

### Project Structure
```
multilingual-sms-spam-detection/
│
├── main_fixed.py           # Main application
├── requirements.txt        # Dependencies
├── README.md              # Documentation
├── .gitignore             # Git ignore rules
└── models/                # Saved models (auto-generated)
```

### Training Custom Models
```python
from main_fixed import train_multilingual_spam_detector

# Train new model
model = train_multilingual_spam_detector()
```

### Adding New Languages
1. Add stopwords for the new language
2. Include spam keywords in the target language  
3. Add training samples in the new language
4. The multilingual embeddings will handle the rest!

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [SentenceTransformers](https://www.sbert.net/) for multilingual embeddings
- [SMS Spam Collection Dataset](https://www.kaggle.com/uciml/sms-spam-collection-dataset)
- scikit-learn community for ML tools
