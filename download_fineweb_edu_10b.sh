#!/bin/bash

# Download the 10B subset of HuggingFaceFW/fineweb-edu
# The dataset contains ~10B GPT-2 tokens of high-quality educational content

# Set the download directory (edit as needed)
DOWNLOAD_DIR="<your_download_dir>/fineweb-edu-10b"

# Create the download directory
mkdir -p "$DOWNLOAD_DIR"

echo "Starting download of the HuggingFaceFW/fineweb-edu 10B subset..."
echo "Download directory: $DOWNLOAD_DIR"

# Use huggingface-cli to download the sample-10BT subset
huggingface-cli download HuggingFaceFW/fineweb-edu \
    --repo-type dataset \
    --include "sample/10BT/*" \
    --local-dir "$DOWNLOAD_DIR"

echo "Download complete!"
echo "Data saved to: $DOWNLOAD_DIR"
