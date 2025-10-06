import os
import pandas as pd
import spacy
from spacy.lang.en import English
from scispacy.abbreviation import AbbreviationDetector
from tqdm import tqdm
import re

# --- Configuration ---
# This assumes you run the script from the root of the project directory
RAW_DATA_PATH = os.path.join("data", "raw", "rct_abstracts_2015_2025.csv")
PROCESSED_DATA_DIR = os.path.join("data", "processed")
OUTPUT_FILENAME = "preprocessed_abstracts.csv"
OUTPUT_PATH = os.path.join(PROCESSED_DATA_DIR, OUTPUT_FILENAME)

# Constants from the plan
MINIMUM_WORD_COUNT = 50

def preprocess_text(text: str, nlp_pipeline):
    """
    Applies the full preprocessing pipeline to a single string of text (an abstract).
    
    Args:
        text (str): The raw abstract text.
        nlp_pipeline: The initialized spaCy/scispaCy pipeline.

    Returns:
        A tuple containing:
        - full_processed_text (str): The complete abstract, cleaned.
        - processed_sentences (list): A list of cleaned sentences.
    """
    if not isinstance(text, str) or not text.strip():
        return "", []

    # Process the document with the scispaCy pipeline
    doc = nlp_pipeline(text)

    # Expand abbreviations
    # Note: scispaCy adds abbreviations to `doc._.abbreviations`
    # and the expanded form to `span._.long_form`
    expanded_text = ""
    last_token_end = 0
    for abrv in doc._.abbreviations:
        start_char = abrv.start_char
        end_char = abrv.end_char
        long_form = abrv._.long_form
        
        # Append text before the abbreviation
        expanded_text += doc.text[last_token_end:start_char]
        # Append the long form of the abbreviation
        expanded_text += str(long_form)
        last_token_end = end_char
    
    # Append any remaining text after the last abbreviation
    expanded_text += doc.text[last_token_end:]
    
    # Re-process the text with expanded abbreviations to get correct sentences
    doc_expanded = nlp_pipeline(expanded_text)

    processed_sentences = []
    for sent in doc_expanded.sents:
        # Normalize: lowercase and remove punctuation
        # Keeps alphanumeric characters and spaces
        clean_sent = re.sub(r'[^\w\s]', '', sent.text.lower())
        # Remove extra whitespace
        clean_sent = re.sub(r'\s+', ' ', clean_sent).strip()
        if clean_sent:
            processed_sentences.append(clean_sent)
            
    full_processed_text = " ".join(processed_sentences)
    
    return full_processed_text, processed_sentences


def main():
    """
    Main function to run the data preprocessing pipeline.
    """
    print("--- Starting Phase B: Text Preprocessing ---")

    # 1. Load the spaCy/scispaCy model
    print("Loading scispaCy model 'en_core_sci_lg'...")
    try:
        nlp = spacy.load("en_core_sci_lg")
    except OSError:
        print("\nError: scispaCy model not found.")
        print("Please run: pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz")
        return
        
    # Add the abbreviation detector to the pipeline
    nlp.add_pipe("abbreviation_detector")
    print("Model loaded successfully.")

    # 2. Load the raw data
    print(f"Loading raw data from {RAW_DATA_PATH}...")
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Error: Raw data file not found at {RAW_DATA_PATH}")
        print("Please run the acquisition script first.")
        return
    df = pd.read_csv(RAW_DATA_PATH)
    # Fill any potential NaN values in the abstract column
    df['abstract'] = df['abstract'].fillna('')
    print(f"Loaded {len(df)} records.")

    # 3. Apply preprocessing
    # tqdm is used to show a progress bar in the console
    tqdm.pandas(desc="Preprocessing Abstracts")
    
    # Apply the function and split the results into two new columns
    df[['processed_abstract', 'sentences']] = df['abstract'].progress_apply(
        lambda x: pd.Series(preprocess_text(x, nlp))
    )

    # 4. Filter data based on word count
    initial_count = len(df)
    df['word_count'] = df['processed_abstract'].apply(lambda x: len(x.split()))
    df_filtered = df[df['word_count'] >= MINIMUM_WORD_COUNT].copy()
    filtered_count = initial_count - len(df_filtered)
    print(f"Filtered out {filtered_count} abstracts with fewer than {MINIMUM_WORD_COUNT} words.")
    
    # Drop the temporary word_count column
    df_filtered.drop(columns=['word_count'], inplace=True)

    # 5. Save the processed data
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    df_filtered.to_csv(OUTPUT_PATH, index=False)
    
    print("\n--- Preprocessing Complete ---")
    print(f"Successfully processed {len(df_filtered)} abstracts.")
    print(f"Processed data saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
