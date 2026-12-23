# AI-Based Intelligent Image Processing and Analysis System (DSC4019)

## 1. Dataset
Download https://www.kaggle.com/datasets/fareselmenshawii/face-detection-dataset and unzip it.
It must contain `images/train`, `images/val`, `labels/train`, `labels/val`.

## 2. Run in VS Code (Python 3.12)
Open this folder, then in the terminal:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python make_sample.py "C:\path\to\dataset"
    streamlit run app.py

If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`

## 3. Deploy
1. Create a GitHub repository.
2. Run:

       git init
       git add .
       git commit -m "DIP project"
       git branch -M main
       git remote add origin https://github.com/YOUR_NAME/YOUR_REPO.git
       git push -u origin main

3. Open https://share.streamlit.io, choose Create app, pick the repo, file `app.py`,
   and under Advanced settings choose Python 3.12. Deploy.
