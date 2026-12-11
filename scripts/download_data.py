"""Download the credit card fraud dataset from OpenML and save it as a CSV.

The dataset is the well-known "Credit Card Fraud Detection" set published by the
Machine Learning Group of Universite Libre de Bruxelles (ULB) on Kaggle. OpenML
mirrors the same file publicly, which means no Kaggle account or API key is needed.

Source: https://www.openml.org/d/1597  (dataset id 1597, version 1)

Usage:
    python scripts/download_data.py
"""

import gzip
import os
import sys
import urllib.request

# OpenML file id for dataset 1597 (the ARFF file).
OPENML_FILE_ID = 1673544
URL = f"https://api.openml.org/data/v1/download/{OPENML_FILE_ID}"

# Where the raw file and the cleaned CSV go (both relative to the repo root).
RAW_PATH = os.path.join("data", "creditcard.arff")
OUT_PATH = os.path.join("data", "creditcard.csv.gz")


def download(url: str, path: str) -> None:
    """Download a URL to a local file, skipping the download if it already exists."""
    if os.path.exists(path):
        print(f"Already downloaded: {path}")
        return
    print(f"Downloading {url} ... (about 144 MB, this takes a minute)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(url, path)
    print(f"Saved {path}")


def arff_to_csv(raw_path: str, out_path: str) -> None:
    """Convert the dense numeric ARFF file to a gzipped CSV.

    The ARFF file has a short header (lines starting with @) followed by one
    comma-separated row per transaction. All columns are numeric and there are no
    missing values, so a line-by-line conversion is enough and is much faster than
    a general ARFF parser.
    """
    with open(raw_path, "r") as f_in, gzip.open(out_path, "wt") as f_out:
        in_data = False
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                    f_out.write("Time,V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,"
                                "V15,V16,V17,V18,V19,V20,V21,V22,V23,V24,V25,V26,V27,"
                                "V28,Amount,Class\n")
                continue
            # Class is written as '0' or '1' in the ARFF file; strip the quotes.
            line = line.replace("'", "")
            f_out.write(line + "\n")
    print(f"Wrote {out_path}")


def main() -> None:
    download(URL, RAW_PATH)
    arff_to_csv(RAW_PATH, OUT_PATH)


if __name__ == "__main__":
    sys.exit(main())
