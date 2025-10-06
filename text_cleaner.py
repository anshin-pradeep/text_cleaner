import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download resources
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

class TextCleaner:
    def __init__(self, remove_fillers=True, do_lemmatize=True):
        self.stop_words = set(stopwords.words("english"))
        self.filler_words = {"uh", "um", "like"}
        self.lemmatizer = WordNetLemmatizer()
        self.remove_fillers = remove_fillers
        self.do_lemmatize = do_lemmatize

    def clean_text(self, text: str) -> str:
        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Tokenize
        words = nltk.word_tokenize(text)
        # Remove stopwords
        words = [w for w in words if w not in self.stop_words]
        # Remove filler words
        if self.remove_fillers:
            words = [w for w in words if w not in self.filler_words]
        # Lemmatize
        if self.do_lemmatize:
            words = [self.lemmatizer.lemmatize(w) for w in words]
        return " ".join(words)
