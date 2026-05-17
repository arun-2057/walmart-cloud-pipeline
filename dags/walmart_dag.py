from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

# Import the main pipeline execution logic you already built!
# (Ensure your project path is added to your Python path or copy your script logic here)
def run_s3_pipeline_task():
    import sys
    # Point this path to your exact local project directory
    sys.path.append('/home/shoyo_/Desktop/Kaggle/walmart')
    import build_pipeline
    
    print("Starting automated S3 data ingestion and processing pipeline...")
    build_pipeline.main()
    print("Pipeline run successfully completed!")

# 1. Define default configuration parameters for the DAG
default_args = {
    'owner': 'shoyo',
    'depends_on_past': False,
    'start_date': datetime(2026, 5, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# 2. Instantiate the DAG object
with DAG(
    'walmart_sales_pipeline',
    default_args=default_args,
    description='Automated ETL pipeline pulling data from LocalStack S3 and merging components',
    schedule_interval='@weekly',  # Runs automatically every week
    catchup=False,
) as dag:

    # Task A: A simple system health check using a Bash command
    check_storage_health = BashOperator(
        task_id='check_storage_health',
        bash_command='curl -s http://localhost:4566/health | grep s3 || exit 1',
    )

    # Task B: Execute your Python ingestion and merge script
    execute_etl_pipeline = PythonOperator(
        task_id='execute_etl_pipeline',
        python_callable=run_s3_pipeline_task,
    )

    # 3. Set the explicit execution order (Dependency chain)
    check_storage_health >> execute_etl_pipeline