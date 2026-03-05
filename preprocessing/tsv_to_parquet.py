from pathlib import Path

import duckdb


def sql_quote(path: Path) -> str:
    return str(path).replace("'", "''")


"""
Convert files to parquet, need this because original data files were so large they could not be loaded to memory. You can ignore this file
"""


def main() -> None:
    # this it optimized for my machine, it may not work on yours
    data_dir = Path("datasets")
    threads = 4
    memory_limit = "16GB"
    temp_dir = Path("/tmp/duckdb_tmp")
    max_temp_size = "45GiB"
    force = False

    files = [
        "rna_expression_tcga_rsem_tpm.tsv",
        "dna_methylation_hm27.tsv",
        "cnv_gistic2_thresholded_by_gene.tsv",
        "clinical_labels_tcga.tsv",
    ]

    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        con.execute(f"SET threads={int(threads)}")
        con.execute("SET preserve_insertion_order=false")
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET temp_directory='{sql_quote(temp_dir)}'")
        con.execute(f"SET max_temp_directory_size='{max_temp_size}'")

        for filename in files:
            tsv = data_dir / filename
            out = tsv.with_suffix(".parquet")

            if not tsv.exists():
                print(f"Missing file, skipping: {tsv}")
                continue
            if out.exists() and not force:
                print(f"Skipping (exists): {out}")
                continue

            print(f"Converting {tsv} -> {out}")
            con.execute(f"""
                COPY (
                    SELECT * FROM read_csv_auto('{sql_quote(tsv)}', delim='\\t', header=true)
                ) TO '{sql_quote(out)}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """)
    finally:
        con.close()

    print("Done.")


if __name__ == "__main__":
    main()
