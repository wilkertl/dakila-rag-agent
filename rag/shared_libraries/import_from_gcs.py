# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from google.auth import default
from google.api_core.exceptions import ResourceExhausted
from google.cloud import storage
import vertexai
from vertexai.preview import rag
import os
import time
import argparse
from dotenv import load_dotenv, set_key

load_dotenv()

# --- Please fill in your configurations ---
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
if not PROJECT_ID:
    raise ValueError(
        "GOOGLE_CLOUD_PROJECT environment variable not set. Please set it in your .env file."
    )
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION")
if not LOCATION:
    raise ValueError(
        "GOOGLE_CLOUD_LOCATION environment variable not set. Please set it in your .env file."
    )

# Try to use existing corpus from .env, otherwise create new one
EXISTING_CORPUS = os.getenv("RAG_CORPUS")
CORPUS_DISPLAY_NAME = "Dakila_AI_Corpus"
CORPUS_DESCRIPTION = "Corpus containing documents from Google Cloud Storage"

# GCS bucket and files configuration (can be overridden by command line args)
GCS_BUCKET_NAME = "advanced-rag-system-corpus"  # Default bucket name
GCS_PREFIX = "vertex-ai-uploads/"  # e.g., "documents/" or "" for root
FILE_EXTENSIONS = [".pdf", ".txt", ".html", ".md", ".json", ".jsonl"]  # Supported extensions

ENV_FILE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
# --- Start of the script ---


def initialize_vertex_ai():
  credentials, _ = default()
  vertexai.init(
      project=PROJECT_ID, location=LOCATION, credentials=credentials
  )


def create_or_get_corpus():
  """Creates a new corpus or retrieves an existing one."""
  # If EXISTING_CORPUS is set in .env, use it directly
  if EXISTING_CORPUS:
    try:
      corpus = rag.get_corpus(name=EXISTING_CORPUS)
      print(f"Using existing corpus from .env: {corpus.display_name}")
      print(f"Corpus name: {corpus.name}")
      return corpus
    except Exception as e:
      print(f"Warning: Could not get corpus from .env ({EXISTING_CORPUS}): {e}")
      print("Falling back to create or search by display name...")

  # Otherwise, search for corpus by display name or create new one
  embedding_model_config = rag.EmbeddingModelConfig(
      publisher_model="publishers/google/models/text-embedding-004"
  )
  existing_corpora = rag.list_corpora()
  corpus = None
  for existing_corpus in existing_corpora:
    if existing_corpus.display_name == CORPUS_DISPLAY_NAME:
      corpus = existing_corpus
      print(f"Found existing corpus with display name '{CORPUS_DISPLAY_NAME}'")
      break
  if corpus is None:
    corpus = rag.create_corpus(
        display_name=CORPUS_DISPLAY_NAME,
        description=CORPUS_DESCRIPTION,
        embedding_model_config=embedding_model_config,
    )
    print(f"Created new corpus with display name '{CORPUS_DISPLAY_NAME}'")
  return corpus


def list_gcs_files(bucket_name, prefix="", extensions=None):
  """Lists files from GCS bucket."""
  print(f"Listing files from gs://{bucket_name}/{prefix}...")
  storage_client = storage.Client()
  bucket = storage_client.bucket(bucket_name)
  blobs = bucket.list_blobs(prefix=prefix)

  file_uris = []
  for blob in blobs:
    if blob.name.endswith('/'):
      continue

    if extensions and not any(blob.name.lower().endswith(ext) for ext in extensions):
      continue

    file_uris.append(f"gs://{bucket_name}/{blob.name}")

  print(f"Found {len(file_uris)} files")
  return file_uris


def import_files_to_corpus(corpus_name, file_uris):
  """Imports files from GCS to the corpus using import_files method in batches."""
  if not file_uris:
    print("No files to import")
    return

  # Vertex AI RAG has a limit of 25 files per import operation
  BATCH_SIZE = 25
  total_files = len(file_uris)
  
  print(f"Importing {total_files} files to corpus...")
  print(f"Processing in batches of {BATCH_SIZE} files...")
  print("Note: This may take several minutes. The operation runs in the background.")
  print("="*60)
  
  successful_batches = 0
  failed_batches = 0
  
  # Process files in batches
  for i in range(0, total_files, BATCH_SIZE):
    batch = file_uris[i:i + BATCH_SIZE]
    batch_num = (i // BATCH_SIZE) + 1
    total_batches = (total_files + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"\n Batch {batch_num}/{total_batches}: Importing {len(batch)} files...")
    
    try:
      # Import files using the correct API method
      import_response = rag.import_files(
          corpus_name=corpus_name,
          paths=batch,
          chunk_size=512,
          chunk_overlap=100,
      )
      
      print(f"✓ Batch {batch_num} initiated successfully!")
      successful_batches += 1
      
      # Add a small delay between batches to avoid rate limits
      if i + BATCH_SIZE < total_files:
        print("  Waiting 2 seconds before next batch...")
        time.sleep(2)
      
    except Exception as e:
      print(f"✗ Batch {batch_num} failed: {e}")
      failed_batches += 1
      continue
  
  print("\n" + "="*60)
  print(f"✓ Import operation completed!")
  print(f"  Successful batches: {successful_batches}/{total_batches}")
  print(f"  Failed batches: {failed_batches}/{total_batches}")
  print("  The files are being processed in the background.")
  print("  Check the corpus files list to see all imported files.")
  print("="*60)
  
  if failed_batches > 0:
    print("\n  Some batches failed. Common reasons:")
    print("  - Quota exceeded (wait and retry)")
    print("  - File format issues")
    print("  - Network errors")
    print("  Check the error messages above for details.")


def update_env_file(corpus_name, env_file_path):
    """Updates the .env file with the corpus name."""
    try:
        set_key(env_file_path, "RAG_CORPUS", corpus_name)
        print(f"Updated RAG_CORPUS in {env_file_path} to {corpus_name}")
    except Exception as e:
        print(f"Error updating .env file: {e}")


def list_corpus_files(corpus_name):
  """Lists files in the specified corpus."""
  files = list(rag.list_files(corpus_name=corpus_name))
  print(f"Total files in corpus: {len(files)}")
  for file in files:
    print(f"File: {file.display_name} - {file.name}")


def main():
  # Parse command line arguments
  parser = argparse.ArgumentParser(
      description='Import files from Google Cloud Storage to Vertex AI RAG Corpus'
  )
  parser.add_argument(
      '--bucket',
      type=str,
      default=GCS_BUCKET_NAME,
      help=f'GCS bucket name (default: {GCS_BUCKET_NAME})'
  )
  parser.add_argument(
      '--prefix',
      type=str,
      default=GCS_PREFIX,
      help=f'GCS prefix/folder path (default: {GCS_PREFIX})'
  )
  parser.add_argument(
      '--extensions',
      type=str,
      nargs='+',
      default=FILE_EXTENSIONS,
      help=f'File extensions to import (default: {FILE_EXTENSIONS})'
  )

  args = parser.parse_args()

  initialize_vertex_ai()
  corpus = create_or_get_corpus()

  update_env_file(corpus.name, ENV_FILE_PATH)

  # List and import files from GCS
  file_uris = list_gcs_files(
      bucket_name=args.bucket,
      prefix=args.prefix,
      extensions=args.extensions
  )

  import_files_to_corpus(corpus_name=corpus.name, file_uris=file_uris)

  print("\nListing files in corpus after import:")
  list_corpus_files(corpus_name=corpus.name)

if __name__ == "__main__":
  main()
