import os
import io
import zipfile
import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

def get_s3_client():
    """Initializes the boto3 client for LocalStack."""
    return boto3.client(
        's3',
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_DEFAULT_REGION"),
        endpoint_url=os.getenv("AWS_ENDPOINT_URL")
    )

def read_csv_from_s3(s3_client, bucket, key):
    """Downloads a file from S3. Unzips it if it ends with .zip, then returns a DataFrame."""
    print(f"Fetching {key} from bucket {bucket}...")
    
    # Get object bytes directly into memory
    response = s3_client.get_object(Bucket=bucket, Key=key)
    file_bytes = response['Body'].read()
    
    if key.endswith('.zip'):
        # Unzip in memory without writing a physical zip file to disk
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
            # Get the name of the CSV file inside the zip archive
            csv_filename = z.namelist()[0]
            with z.open(csv_filename) as f:
                return pd.read_csv(f)
    else:
        # Read standard CSV bytes straight into pandas
        return pd.read_csv(io.BytesIO(file_bytes))

def main():
    bucket_name = os.getenv("AWS_BUCKET_NAME")
    s3 = get_s3_client()
    
    # 1. Fetch all 3 essential data pieces
    train_df = read_csv_from_s3(s3, bucket_name, "train.csv.zip")
    features_df = read_csv_from_s3(s3, bucket_name, "features.csv.zip")
    stores_df = read_csv_from_s3(s3, bucket_name, "stores.csv")
    
    print("\nData pulled successfully! Starting Merge Process...")
    
    # 2. Recreate your original 421k-row data merge pipeline
    # First, merge train and stores data on 'Store'
    merged_df = pd.merge(train_df, stores_df, on="Store", how="left")
    
    # Next, merge the features data on 'Store', 'Date', and 'IsHoliday'
    # Note: Ensure 'IsHoliday' columns don't conflict or duplicate during merge
    if 'IsHoliday' in features_df.columns:
        final_df = pd.merge(merged_df, features_df, on=["Store", "Date", "IsHoliday"], how="left")
    else:
        final_df = pd.merge(merged_df, features_df, on=["Store", "Date"], how="left")
    
    print(f"✅ Pipeline complete! Unified DataFrame Shape: {final_df.shape}")
    
    # Save the consolidated dataset locally for model validation/feature engineering
    os.makedirs("data", exist_ok=True)
    final_df.to_csv("data/unified_walmart_data.csv", index=False)
    print("Saved merged dataset to data/unified_walmart_data.csv")

if __name__ == "__main__":
    main()