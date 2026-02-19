import csv
from qdrant_client import QdrantClient


def export_to_csv(storage_path="./local_qdrant_storage_new1", output_file="papers_library1.csv"):
    client = QdrantClient(path=storage_path)
    collection_name = "academic_points"

    # 1. 从数据库拉取所有数据 (scroll 方法)
    # limit 设置大一点，确保能导出所有文献
    points, _ = client.scroll(
        collection_name=collection_name,
        with_payload=True,
        with_vectors=False,
        limit=1000
    )

    if not points:
        print("Empty database!")
        return

    # 2. 写入 CSV
    with open(output_file, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(["ID", "Title", "Abstract", "Link"])

        for p in points:
            payload = p.payload
            # 使用 .get() 防止字段缺失导致报错
            writer.writerow([
                p.id,
                payload.get("title", "N/A"),
                payload.get("abstract", "N/A"),
                payload.get("link", "N/A")
            ])

    print(f"✅ 成功导出 {len(points)} 篇文献到 {output_file}")


if __name__ == "__main__":
    export_to_csv()