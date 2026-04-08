### **Project: Multi-label Toxic Comment Classification System**

**Context:** Developed an end-to-end NLP pipeline to detect and categorize 6 types of toxicity (toxic, severe_toxic, obscene, threat, insult, identity_hate) in online comments using the Jigsaw dataset.

**Technologies used:** 
*   **Frameworks:** PyTorch, Hugging Face Transformers (`Trainer` API), Datasets.
*   **Models:** XLM-RoBERTa (State-of-the-Art Cross-lingual model).
*   **Analysis:** Pandas, Seaborn, Matplotlib, Scikit-learn.

**Key Contributions:**
*   **Exploratory Data Analysis (EDA):** Performed statistical analysis on 160k+ samples; analyzed label correlation and identified severe class imbalance (90% clean vs 10% toxic).
*   **Data Preprocessing:** Built a custom cleaning pipeline using Regex to remove technical noise (IP addresses, URLs, special chars) while preserving semantic meaning.
*   **Multi-label Engineering:** Designed a custom tokenization and label-vectorization workflow to map 6 binary outputs into a single tensor for efficient model training.
*   **Fine-tuning & Optimization:** Configured a fine-tuning setup for XLM-RoBERTa with custom metrics (Micro/Macro F1-score, ROC-AUC) and implemented Early Stopping to prevent overfitting.

**Results (Expected):**
*   Achieved robust performance on highly imbalanced labels.
*   Built a reusable inference function for real-time toxicity scoring of new comments.
