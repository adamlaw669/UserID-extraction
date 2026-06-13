# ID Extractor (images -> CSV/XLSX)

Streamlit app and CLI for extracting OneDash IDs from screenshots, folders, or ZIP files.

Setup (macOS):

1. Install Tesseract (system dependency):

```bash
brew install tesseract
```

2. Install Python deps (use a venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

Usage notes:
- Upload image files or a ZIP in Streamlit.
- The CLI accepts a folder, a ZIP, or a single image:

```bash
python3 extract_ids.py /path/to/input output.xlsx
```

- Make sure the `tesseract` binary is available on your PATH.
