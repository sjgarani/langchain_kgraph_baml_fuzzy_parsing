# Import the pandas library for data manipulation and analysis
import pandas as pd
import tiktoken
from langchain_ollama import ChatOllama
# Import the main graph transformer from Langchain's experimental library
from langchain_experimental.graph_transformers import LLMGraphTransformer

# Import the data structures for graphs and documents
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.documents import Document

# Import the List type for type hinting
from typing import List

# Import libraries for concurrent processing and a progress bar
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Set the number of parallel workers and the number of articles to process
MAX_WORKERS = 10
NUM_ARTICLES = 20

# This list will store the resulting graph documents
graph_documents = []

# Load the news articles dataset from a CSV file hosted on GitHub into a pandas DataFrame
news = pd.read_csv(
    "https://raw.githubusercontent.com/tomasonjo/blog-datasets/main/news_articles.csv"
)

# Define a function to calculate the number of tokens in a given string for a specific model
def num_tokens_from_string(string: str, model: str = "gpt-4o") -> int:
    """Returns the number of tokens in a text string."""
    # Get the encoding for the specified model
    encoding = tiktoken.encoding_for_model(model)
    # Encode the string into tokens and count them
    num_tokens = len(encoding.encode(string))
    # Return the total number of tokens
    return num_tokens

# Create a new column 'tokens' in the DataFrame
# It calculates the number of tokens for the combined 'title' and 'text' of each article
news["tokens"] = [
    num_tokens_from_string(f"{row['title']} {row['text']}")
    for i, row in news.iterrows()
]

# Display the first 5 rows of the DataFrame
print(news.head())

# Define the model name to be used
model = "llama3"

# Initialize the ChatOllama language model
# The 'temperature' parameter controls the randomness of the output.
# A low value (e.g., 0.001) makes the model's responses more deterministic.
llm = ChatOllama(model=model, temperature=0.001)

# Initialize the LLMGraphTransformer with our llama3 model
# We specify that we want a 'description' property for both nodes and relationships
llm_transformer = LLMGraphTransformer(
    llm=llm,
    node_properties=["description"],
    relationship_properties=["description"]
)

# Define a function to process a single text string and convert it into a graph document
def process_text(text: str) -> List[GraphDocument]:
    # Create a Langchain Document object from the raw text
    doc = Document(page_content=text)
    # Use the transformer to convert the document into a list of GraphDocument objects
    return llm_transformer.convert_to_graph_documents([doc])

# Use a ThreadPoolExecutor to process articles in parallel
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    # Submit the processing task for each article in our sample
    futures = [
        executor.submit(process_text, f"{row['title']} {row['text']}")
        for i, row in news.head(NUM_ARTICLES).iterrows()
    ]

    # As each task completes, get the result and add it to our list
    for future in tqdm(
        as_completed(futures), total=len(futures), desc="Processing documents"
    ):
        graph_document = future.result()
        graph_documents.extend(graph_document)

# Display the list of graph documents
print(graph_documents)
