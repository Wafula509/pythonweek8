import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re

# --- Part 1: Data Loading and Basic Exploration ---
# The script assumes 'metadata.csv' is in the same directory.
# We'll use Streamlit's caching to load the data once for efficiency.
@st.cache_data
def load_data(file_path):
    """
    Loads the CORD-19 metadata.csv file into a pandas DataFrame.
    Returns the DataFrame.
    """
    try:
        # Load the data, specifying the 'publish_time' as a string for now
        # to handle potential mixed data types.
        df = pd.read_csv(file_path, low_memory=False)
        return df
    except FileNotFoundError:
        st.error(f"Error: The file '{file_path}' was not found.")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred while loading the data: {e}")
        st.stop()

# --- Part 2: Data Cleaning and Preparation ---
@st.cache_data
def clean_and_prepare_data(df):
    """
    Cleans and prepares the DataFrame for analysis.
    - Handles missing values.
    - Converts date columns.
    - Creates new features.
    Returns the cleaned DataFrame.
    """
    # 1. Handle missing data
    # We will remove rows where the 'abstract' is missing, as it's crucial for our analysis.
    initial_rows = len(df)
    df.dropna(subset=['abstract'], inplace=True)
    st.sidebar.info(f"Dropped {initial_rows - len(df)} rows with missing abstracts.")

    # 2. Prepare data for analysis
    # Convert the 'publish_time' column to a proper datetime format.
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    
    # Extract the year from the publication date for time-based analysis.
    df['year'] = df['publish_time'].dt.year

    # Create a new column for abstract word count.
    # We'll use a lambda function to count words based on splitting the abstract text.
    df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()))

    # Clean the 'journal' column by making it lowercase for consistent counting.
    df['journal'] = df['journal'].str.lower()
    
    return df

# --- Part 3: Data Analysis and Visualization ---
def perform_analysis(df):
    """
    Performs core data analysis and returns key findings.
    """
    # Count papers by publication year.
    year_counts = df['year'].value_counts().sort_index()

    # Identify top journals publishing COVID-19 research.
    # We'll select the top 10 most frequent journals.
    top_journals = df['journal'].value_counts().nlargest(10)

    # Find the most frequent words in paper titles.
    # We'll clean the titles, remove common words, and count the frequencies.
    all_words = ' '.join(df['title'].dropna()).lower()
    all_words = re.sub(r'[^a-z\s]', '', all_words) # Keep only letters and spaces
    
    # Simple list of common "stop words" to ignore.
    stop_words = set(['the', 'and', 'in', 'of', 'for', 'to', 'with', 'a', 'is', 'on', 'as', 'by', 'an'])
    
    words_list = [word for word in all_words.split() if word not in stop_words and len(word) > 2]
    word_counts = Counter(words_list).most_common(20)
    
    return year_counts, top_journals, word_counts

def create_visualizations(year_counts, top_journals, word_counts):
    """
    Generates Matplotlib plots for display in the Streamlit app.
    Returns the Matplotlib figures.
    """
    # Plot 1: Publications over time
    fig_time, ax_time = plt.subplots(figsize=(10, 6))
    ax_time.bar(year_counts.index, year_counts.values, color='skyblue')
    ax_time.set_title('Number of Publications Over Time', fontsize=16)
    ax_time.set_xlabel('Year')
    ax_time.set_ylabel('Number of Papers')
    ax_time.grid(axis='y', linestyle='--')
    plt.xticks(year_counts.index)
    
    # Plot 2: Top publishing journals
    fig_journals, ax_journals = plt.subplots(figsize=(12, 8))
    top_journals.plot(kind='barh', ax=ax_journals, color='coral')
    ax_journals.set_title('Top 10 Publishing Journals', fontsize=16)
    ax_journals.set_xlabel('Number of Papers')
    ax_journals.set_ylabel('Journal')
    ax_journals.invert_yaxis() # Puts the highest count at the top
    plt.tight_layout()
    
    # Plot 3: Most frequent words in titles
    words, counts = zip(*word_counts)
    fig_words, ax_words = plt.subplots(figsize=(12, 8))
    ax_words.barh(words, counts, color='lightgreen')
    ax_words.set_title('Top 20 Most Frequent Words in Titles', fontsize=16)
    ax_words.set_xlabel('Frequency')
    ax_words.set_ylabel('Word')
    ax_words.invert_yaxis()
    plt.tight_layout()
    
    return fig_time, fig_journals, fig_words

# --- Part 4: Streamlit Application ---
def main():
    """
    Main function to run the Streamlit app.
    """
    st.set_page_config(layout="wide")
    st.title("COVID-19 Research Data Explorer")
    st.markdown("A simple exploration of the CORD-19 research papers dataset, focusing on metadata.")

    # Sidebar for interactive controls and status messages
    st.sidebar.header("Controls & Status")
    
    # Load and clean the data.
    # Note: Streamlit will re-run this only when the file changes.
    df = load_data('metadata.csv')
    df_cleaned = clean_and_prepare_data(df.copy()) # Use a copy to not modify the cached data

    # Check if the cleaned DataFrame is empty
    if df_cleaned.empty:
        st.warning("No data available for analysis after cleaning.")
        return

    # Create interactive filters
    min_year = int(df_cleaned['year'].min())
    max_year = int(df_cleaned['year'].max())
    year_range = st.sidebar.slider(
        "Select Publication Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )

    # Filter data based on user selection
    filtered_df = df_cleaned[
        (df_cleaned['year'] >= year_range[0]) & 
        (df_cleaned['year'] <= year_range[1])
    ]
    
    if filtered_df.empty:
        st.info("No data available for the selected year range.")
        return

    # Perform analysis on the filtered data
    year_counts, top_journals, word_counts = perform_analysis(filtered_df)
    
    # Create and display visualizations
    st.subheader("Data Visualizations")
    fig_time, fig_journals, fig_words = create_visualizations(year_counts, top_journals, word_counts)
    
    st.markdown("### Publications Over Time")
    st.pyplot(fig_time)
    
    st.markdown("### Top Journals")
    st.pyplot(fig_journals)

    st.markdown("### Most Frequent Words in Paper Titles")
    st.pyplot(fig_words)

    # Display key metrics and findings
    st.subheader("Key Findings")
    st.metric("Total Papers in Selection", len(filtered_df))
    st.metric("Average Abstract Word Count", f"{filtered_df['abstract_word_count'].mean():.2f}")
    
    # Show a sample of the data
    st.subheader("Sample of the Data")
    st.dataframe(filtered_df[['title', 'authors', 'journal', 'year', 'abstract_word_count']].head(10))

if __name__ == '__main__':
    main()
