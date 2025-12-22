"""
Bedrock + LangExtract Demo Script

This script demonstrates how to use Amazon Bedrock models with LangExtract.
It covers unstructured extraction, structured extraction, and visualization.

Requirements:
- boto3
- langextract
- python-dotenv (optional, for .env file support)

Authentication:
LangExtract uses standard Boto3 credential resolution. It will automatically
detect your credentials from:
1. Environment variables (AWS_ACCESS_KEY_ID, etc.)
2. IAM roles (when running on SageMaker, EC2, or Lambda)
3. AWS shared credentials file (~/.aws/credentials)
"""

import os
import langextract as lx
from langextract.core import data

# Try to load .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Use an available Bedrock model ID. 
# Meta Llama 3 is used here as a reliable default.
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.meta.llama3-1-8b-instruct-v1:0")
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

def run_demo():
    print(f"Starting Bedrock Demo (Model: {MODEL_ID}, Region: {REGION})")
    
    # 1. Unstructured Extraction
    print("\n[STEP 1] Unstructured Extraction")
    examples = [
        data.ExampleData(
            text="Apple launched Vision Pro in 2024.",
            extractions=[
                data.Extraction(extraction_class="company", extraction_text="Apple"),
                data.Extraction(extraction_class="product", extraction_text="Vision Pro"),
            ],
        )
    ]
    
    text = "LangExtract was announced in 2025 by Google DeepMind."
    result_1 = lx.extract(
        text_or_documents=text,
        prompt_description="Extract companies, products, and organizations.",
        examples=examples,
        model_id=MODEL_ID,
        region_name=REGION
    )
    
    for e in result_1.extractions:
        print(f"  - {e.extraction_class}: {e.extraction_text}")

    # 2. Structured (Schema-Driven) Extraction
    print("\n[STEP 2] Structured Extraction")
    examples_2 = [
        data.ExampleData(
            text="The project 'Alpha' was released on 2023-05-10.",
            extractions=[
                data.Extraction(
                    extraction_class="release",
                    extraction_text="Alpha",
                    attributes={"date": "2023-05-10"}
                )
            ]
        )
    ]
    
    text_2 = "LangExtract was officially released on January 1st, 2025."
    result_2 = lx.extract(
        text_or_documents=text_2,
        prompt_description="Extract release events with a 'date' attribute.",
        examples=examples_2,
        model_id=MODEL_ID,
        region_name=REGION
    )
    
    for e in result_2.extractions:
        print(f"  - {e.extraction_class}: {e.extraction_text} (Attrs: {e.attributes})")

    # 3. Save and Visualize
    print("\n[STEP 3] Generating Visualization")
    all_results = [result_1, result_2]
    lx.io.save_annotated_documents(all_results, output_name="bedrock_demo_results.jsonl", output_dir=".")
    
    html = lx.visualize("bedrock_demo_results.jsonl")
    with open("bedrock_demo_viz.html", "w") as f:
        f.write(html.data if hasattr(html, 'data') else html)
    
    print("Done! View results in 'bedrock_demo_results.jsonl' and 'bedrock_demo_viz.html'")

if __name__ == "__main__":
    try:
        run_demo()
    except Exception as e:
        print(f"\nError: {e}")
        print("\nEnsure:")
        print("1. AWS credentials are set or IAM role is attached.")
        print("2. Model access is enabled in the Bedrock console.")
        print("3. 'boto3' is installed.")
