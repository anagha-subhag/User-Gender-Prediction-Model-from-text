import requests
from bs4 import BeautifulSoup
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.util import ngrams
import string
import re
from collections import Counter
import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog


cleaned_tokens = []


url = 'https://books.sayahna.org/html/rnp-hist-lit-1-1.6.html'
try:
    response = requests.get(url)
    response.encoding = 'utf-8' 

    soup = BeautifulSoup(response.text, 'html.parser')
    paragraphs = soup.find_all('p')
    sentences = []

    for para in paragraphs:
        para_text = para.get_text()
        split_sentences = sent_tokenize(para_text)
        sentences.extend(split_sentences)

    stripped_sentences = []
    for sentence in sentences:
        no_english = re.sub(r'[a-zA-Z]', '', sentence)
        clean_sentence = " ".join(no_english.split())
        if re.search(r'[\u0D00-\u0D7F]', clean_sentence):
            stripped_sentences.append(clean_sentence)

    full_text = " ".join(stripped_sentences)
    raw_tokens = word_tokenize(full_text)
    cleaned_tokens = [token for token in raw_tokens if token not in string.punctuation]

    # Calculate Default Metrics
    corpus_size = len(cleaned_tokens)
    unique_types = set(cleaned_tokens)
    vocabulary_size = len(unique_types)
    ttr = vocabulary_size / corpus_size if corpus_size > 0 else 0

    word_counts = Counter(cleaned_tokens)
    top_tokens = word_counts.most_common(20)

    # Write default scraped data to malcorpus.txt
    with open('malcorpus.txt', 'w', encoding='utf-8') as file:
        for sentence in stripped_sentences:
            file.write(sentence + '\n')
            
        file.write('\n\n\n')
        file.write('========================================\n')
        file.write('             Corpus Analysis            \n')
        file.write('========================================\n\n')
        file.write(f'Corpus Size (Total Tokens): {corpus_size}\n')
        file.write(f'Types (Vocabulary Size):    {vocabulary_size}\n')
        file.write(f'Type-Token Ratio (TTR):     {ttr:.4f}\n\n')
        file.write('Top 20 Most Frequent Tokens:\n')
        file.write('----------------------------\n')
        for word, freq in top_tokens:
            file.write(f'{word} : {freq}\n')
except Exception as e:
    print(f"Initial setup warning (offline?): {e}")

#GUI 
def upload_file():
    """Opens a file dialog to upload a custom Malayalam text file."""
    global cleaned_tokens
    file_path = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt")])
    
    if file_path:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                uploaded_text = file.read()
            
            # Tokenize and strip punctuation from the new uploaded text
            raw_tokens = word_tokenize(uploaded_text)
            cleaned_tokens = [token for token in raw_tokens if token not in string.punctuation]
            
            # Reset display with success confirmation
            text_display.delete('1.0', tk.END)
            text_display.insert(tk.END, f"Successfully loaded: {file_path.split('/')[-1]}\n")
            text_display.insert(tk.END, f"Total Clean Tokens Found: {len(cleaned_tokens)}\n")
            text_display.insert(tk.END, "----------------------------------------\n")
            text_display.insert(tk.END, "Click the Unigram, Bigram, or Trigram buttons below to analyze this file.")
            
        except Exception as e:
            messagebox.showerror("File Error", f"Could not read the uploaded file:\n{e}")

def display_ngrams(n, label_text):
    """Generates N-grams from current active tokens and displays them."""
    if not cleaned_tokens:
        messagebox.showerror("Error", "No text tokens available to process. Please upload a file first.")
        return
    
    text_display.delete('1.0', tk.END)
    
    if n == 1:
        generated_ngrams = cleaned_tokens
    else:
        generated_ngrams = list(ngrams(cleaned_tokens, n))
        
    counts = Counter(generated_ngrams)
    top_results = counts.most_common(30)
    
    text_display.insert(tk.END, f"=== Top 30 Most Frequent {label_text}s ===\n\n")
    
    for item, freq in top_results:
        if n == 1:
            text_display.insert(tk.END, f"{item}  -->  {freq} times\n")
        else:
            ngram_string = " ".join(item)
            text_display.insert(tk.END, f"[{ngram_string}]  -->  {freq} times\n")


# STEP 3: INTERACTIVE GUI LAYOUT

root = tk.Tk()
root.title("Malayalam N-gram Generator")
root.geometry("650x620")
root.configure(bg="#f5f5f5")

# Header Label
header = tk.Label(root, text="Malayalam Language N-gram Processor", font=("Arial", 14, "bold"), bg="#f5f5f5", fg="#333")
header.pack(pady=10)

# 1. FILE UPLOAD PANEL
upload_frame = tk.Frame(root, bg="#f5f5f5")
upload_frame.pack(pady=5)

btn_upload = tk.Button(upload_frame, text="Upload your file", font=("Arial", 11, "bold"), 
                       bg="#E91E63", fg="white", width=22, height=2, relief="flat",
                       command=upload_file)
btn_upload.pack()

# Separator line
lbl_or = tk.Label(root, text="— Then select an analysis tier below —", font=("Arial", 9, "italic"), bg="#f5f5f5", fg="#666")
lbl_or.pack(pady=10)

# 2. N-GRAM BUTTON PANEL
button_frame = tk.Frame(root, bg="#f5f5f5")
button_frame.pack(pady=5)

btn_unigram = tk.Button(button_frame, text="Generate Unigrams", font=("Arial", 10, "bold"), 
                        bg="#4CAF50", fg="white", width=18, height=2, relief="flat",
                        command=lambda: display_ngrams(1, "Unigram"))
btn_unigram.grid(row=0, column=0, padx=8)

btn_bigram = tk.Button(button_frame, text="Generate Bigrams", font=("Arial", 10, "bold"), 
                       bg="#2196F3", fg="white", width=18, height=2, relief="flat",
                       command=lambda: display_ngrams(2, "Bigram"))
btn_bigram.grid(row=0, column=1, padx=8)

btn_trigram = tk.Button(button_frame, text="Generate Trigrams", font=("Arial", 10, "bold"), 
                        bg="#9C27B0", fg="white", width=18, height=2, relief="flat",
                        command=lambda: display_ngrams(3, "Trigram"))
btn_trigram.grid(row=0, column=2, padx=8)

# Output Display Box
text_display = scrolledtext.ScrolledText(root, width=72, height=18, font=("Arial", 11), wrap=tk.WORD)
text_display.pack(pady=15, padx=20)

# Pre-populate display with basic info on start
text_display.insert(tk.END, "System Ready!\n\nDefault data has been scraped from a URL and saved to 'malcorpus.txt'.\nYou can analyze it directly using the buttons above, or overwrite it by clicking 'Upload your file'.")

root.mainloop()
