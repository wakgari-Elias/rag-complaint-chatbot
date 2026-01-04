# Task 1: Exploratory Data Analysis and Data Preprocessing
# Objective: Understand the structure, content, and quality of the complaint data and prepare it for the RAG pipeline.
# This script performs the EDA and preprocessing on the CFPB complaints dataset located at data/raw/complaints.csv.
# We'll load the data, analyze distributions, filter to specific products, clean the narratives, and save the processed file.

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
import os

# --- Fix working directory to always be the project root ---
# This ensures paths like 'data/raw/complaints.csv' work even if script is run from src/
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # Go up from src/
os.chdir(project_root)
print(f"Working directory set to project root: {os.getcwd()}")

# Create directories if needed (now relative to project root)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('notebooks/plots', exist_ok=True)  # Even though it's a script, saving plots here for consistency

# Load the full CFPB complaint dataset
data_path = 'data/raw/complaints.csv'

# Verify file exists before loading
if not os.path.exists(data_path):
    raise FileNotFoundError(f"File not found: {data_path}\n"
                            f"Current working directory: {os.getcwd()}\n"
                            f"Contents of data/raw/: {os.listdir('data/raw') if os.path.exists('data/raw') else 'Folder missing'}")

df = pd.read_csv(data_path, low_memory=False)

print("Data loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# EDA: Distribution of Complaints Across Different Products

# Analyze the distribution of complaints across different Products
product_distribution = df['Product'].value_counts(normalize=True) * 100  # As percentage
print("\nProduct Distribution (%):\n", product_distribution)

# Visualize
plt.figure(figsize=(12, 6))
product_distribution.plot(kind='bar')
plt.title('Distribution of Complaints by Product')
plt.xlabel('Product')
plt.ylabel('Percentage (%)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('notebooks/plots/product_distribution.png')
plt.show()
print("Plot saved to notebooks/plots/product_distribution.png")

# EDA: Length (Word Count) of Consumer Complaint Narratives

# Calculate word count
df['narrative_word_count'] = df['Consumer complaint narrative'].apply(lambda x: len(str(x).split()) if pd.notnull(x) else 0)
print("\nNarrative Word Count Stats:\n", df['narrative_word_count'].describe())

# Visualize distribution
plt.figure(figsize=(10, 5))
plt.hist(df['narrative_word_count'], bins=50, edgecolor='black')
plt.title('Distribution of Narrative Word Counts')
plt.xlabel('Word Count')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('notebooks/plots/narrative_word_count.png')
plt.show()
print("Plot saved to notebooks/plots/narrative_word_count.png")

# Check for very short or long narratives
short_narratives = df[df['narrative_word_count'] < 10].shape[0]
long_narratives = df[df['narrative_word_count'] > 500].shape[0]
print(f"Very short narratives (<10 words): {short_narratives}")
print(f"Very long narratives (>500 words): {long_narratives}")

# EDA: Number of Complaints With and Without Narratives

# Identify complaints with and without narratives
with_narrative = df['Consumer complaint narrative'].notnull().sum()
without_narrative = df['Consumer complaint narrative'].isnull().sum()
total_complaints = df.shape[0]
print(f"\nTotal Complaints: {total_complaints}")
print(f"Complaints with narratives: {with_narrative} ({(with_narrative / total_complaints) * 100:.2f}%)")
print(f"Complaints without narratives: {without_narrative} ({(without_narrative / total_complaints) * 100:.2f}%)")

# Filter the Dataset

# Filter to specified products
# Note: Using standard CFPB product names; adjust if exact matches differ in data
target_products = [
    'Credit card or prepaid card',  # For Credit card
    'Consumer Loan',               # For Personal loan
    'Checking or savings account', # For Savings account
    'Money transfer, virtual currency, or money service'  # For Money transfers
    # Note: Challenge says "five" but lists four; perhaps "Credit card" splits, but sticking to listed.
]

filtered_df = df[df['Product'].isin(target_products)]
filtered_df = filtered_df[filtered_df['Consumer complaint narrative'].notnull()]
print("\nFiltered Data Shape:", filtered_df.shape)

# Clean the Text Narratives

# Define cleaning function
def clean_narrative(text):
    if pd.isnull(text):
        return ''
    text = text.lower()  # Lowercasing
    text = re.sub(r'[^a-z0-9\s]', '', text)  # Remove special characters
    text = re.sub(r'\s+', ' ', text).strip()  # Normalize spaces
    # Remove boilerplate text
    boilerplate_patterns = [
        r'i am writing to file a complaint',
        r'please investigate this matter',
        r'xx/xx/xxxx',  # Remove redacted dates if present
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    # Optional: Other normalization (e.g., remove numbers if not relevant)
    # text = re.sub(r'\d+', '', text)  # Uncomment if needed
    return text

# Apply cleaning
filtered_df['cleaned_narrative'] = filtered_df['Consumer complaint narrative'].apply(clean_narrative)
print("Text cleaning completed.")

# Drop temporary word count column
filtered_df.drop('narrative_word_count', axis=1, inplace=True, errors='ignore')

# Save the Cleaned and Filtered Dataset

# Save to CSV
output_path = 'data/processed/filtered_complaints.csv'
filtered_df.to_csv(output_path, index=False)
print(f"Filtered and cleaned dataset saved to {output_path}")