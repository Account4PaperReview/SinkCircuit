import pandas as pd
import pyarrow.parquet as pq
import os

debug = os.environ.get("DEBUG", "0") == "1"

def read_in_batches(file_path, batch_size, field=None):
    parquet_file_obj = pq.ParquetFile(file_path)

    if debug:
        print("\n" + "=" * 60)
        print(f"file_path: {file_path}")
        print("=" * 60)
        print(f"num_rows: {parquet_file_obj.metadata.num_rows}")
        print(f"num_columns:{parquet_file_obj.metadata.num_columns}")
        print(f"num_row_groups:{parquet_file_obj.metadata.num_row_groups}")
        print(f"\nSchema:")
        print(parquet_file_obj.schema_arrow)
        print("=" * 60)

    for batch in parquet_file_obj.iter_batches(batch_size=batch_size):
        df_batch = batch.to_pandas()
        if field is not None:
            yield df_batch[field].tolist()
        else:
            yield df_batch

if __name__ == "__main__":
    import load_privacy
    # test data path & load data
    parquet_file = os.environ["DEFAULT_DATA"]
    for idx, df in enumerate(read_in_batches(parquet_file, 5)):
        print(f"batch {idx}:")
        print(df)
        print("=" * 60)
        if idx >= 2:
            break

    for idx, df in enumerate(read_in_batches(parquet_file, 5, field="text")):
        print(f"batch {idx}:")
        print(df)
        print("=" * 60)
        if idx >= 2:
            break


