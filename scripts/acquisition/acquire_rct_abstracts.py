import os
import time
import pandas as pd
import html
from Bio import Entrez
from tqdm import tqdm

# --- Configuration ---
# IMPORTANT: The NCBI requires you to specify your email address for API access.
# Please replace the placeholder below with your actual email address.
EMAIL = ""
Entrez.email = EMAIL

# Query parameters based on customNER.md
QUERY = "randomized controlled trial[pt]"
START_YEAR = 2015
END_YEAR = 2025
MAX_COUNT = 15000  # As specified in the plan
BATCH_SIZE = 200     # Fetch 200 records at a time to be efficient

# Output path - saves to the data/raw directory
# This assumes you run the script from the root of the project directory
OUTPUT_DIR = os.path.join("data", "raw")
OUTPUT_FILENAME = f"rct_abstracts_{START_YEAR}_{END_YEAR}.csv"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)


def fetch_rct_abstracts():
    """
    Fetches RCT abstracts from PubMed based on the configured query and date range.
    """
    if EMAIL == "your.email@example.com":
        print("ERROR: Please update the EMAIL variable in this script with your email address.")
        return

    # Ensure the output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Searching PubMed for PMIDs from {START_YEAR} to {END_YEAR}...")

    # 1. Search PubMed to get a list of PMIDs
    handle = Entrez.esearch(
        db="pubmed",
        term=QUERY,
        mindate=str(START_YEAR),
        maxdate=str(END_YEAR),
        datetype="pdat",
        retmax=MAX_COUNT,
        usehistory="y"
    )
    search_results = Entrez.read(handle)
    handle.close()

    id_list = search_results["IdList"]
    count = len(id_list)
    print(f"Found {count} PMIDs.")

    if count == 0:
        print("No articles found for the given query and date range.")
        return

    # 2. Fetch the actual records in batches
    all_records = []
    num_batches = (count // BATCH_SIZE) + 1

    print(f"Fetching {count} records in {num_batches} batches of {BATCH_SIZE}...")

    for i in tqdm(range(0, count, BATCH_SIZE), desc="Fetching Batches"):
        batch_ids = id_list[i:i + BATCH_SIZE]
        
        # Use efetch to retrieve the paper details
        handle = Entrez.efetch(db="pubmed", id=batch_ids, rettype="medline", retmode="xml")
        records = Entrez.read(handle)['PubmedArticle']
        handle.close()

        for record in records:
            pmid = record['MedlineCitation']['PMID']
            article = record['MedlineCitation']['Article']
            title = article.get('ArticleTitle', 'N/A')
            
            abstract_text = ""
            if 'Abstract' in article:
                # AbstractText can be a list of strings or a single string
                abstract_parts = article['Abstract']['AbstractText']
                if isinstance(abstract_parts, list):
                    # The parts can be structured with labels, so we just join them.
                    # The `_attributes` dictionary contains the label (e.g., 'BACKGROUND').
                    # We will just join the text content for now.
                    abstract_text = " ".join(str(part) for part in abstract_parts)
                else:
                    abstract_text = abstract_parts
            
            all_records.append({
                "pmid": pmid,
                "title": title,
                # Unescape HTML entities like &lt; and decode unicode correctly
                "abstract": html.unescape(str(abstract_text))
            })
        
        # Be polite to the NCBI servers
        time.sleep(0.5)

    # 3. Save to a CSV file
    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_PATH, index=False)
    
    print("\n--- Data Acquisition Complete ---")
    print(f"Successfully downloaded {len(df)} abstracts.")
    print(f"Data saved to: {OUTPUT_PATH}")
    print(f"Number of articles with missing abstracts: {df['abstract'].eq('').sum()}")


if __name__ == "__main__":
    fetch_rct_abstracts()
