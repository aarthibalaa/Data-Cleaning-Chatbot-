import streamlit as st
import pandas as pd
from pipeline import run_full_pipeline
import os

st.set_page_config(page_title="AI Powered Data Cleaning Chatbot", layout="wide")
st.title("🤖 AI Powered Data Cleaning Chatbot")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv", "xlsx", "parquet"])

if uploaded_file is not None:
    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file, keep_default_na=False)
        elif name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file, keep_default_na=False)
        elif name.endswith(".parquet"):
            df = pd.read_parquet(uploaded_file, keep_default_na=False)
        else:
            st.error("Unsupported file type.")
            st.stop()

        st.subheader("Original Dataset")
        st.dataframe(df.head(100), use_container_width=True)
        st.write(f"Rows: {len(df)}")
        st.write(f"Columns: {len(df.columns)}")

        if st.button("Run Cleaning Pipeline", type="primary"):
            with st.spinner("Cleaning dataset..."):
                cleaned_df = run_full_pipeline(df)
                # Create a copy only for displaying the cleaned dataset
                display_df = cleaned_df.copy()

                # Convert Boolean columns back to Yes/No for display
                bool_columns = display_df.select_dtypes(include=["bool"]).columns

                for col in bool_columns:
                    display_df[col] = display_df[col].map({True: "Yes", False: "No"})
            st.subheader("Cleaned Dataset")
            st.dataframe(display_df, use_container_width=True)
            st.success("Cleaning completed!")
            st.subheader("Cleaned Dataset")

            csv = cleaned_df.to_csv(index=False).encode("utf-8")
            original_file_name = uploaded_file.name
            base_name = os.path.splitext(original_file_name)[0]
            cleaned_file_name = f"{base_name}_cleaned_dataset.csv"

            st.download_button(
                "📥 Download Cleaned Dataset",
                data=csv,
                file_name=cleaned_file_name,
                mime="text/csv",
            )
    except Exception as exc:
        st.error(f"Could not process the dataset: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)
