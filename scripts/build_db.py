"""Build SQLite from the Excel workbook and print a quick sanity summary."""
from gtagent.data.loader import build_db
from gtagent.data.repo import Repo

if __name__ == "__main__":
    path = build_db()
    repo = Repo(path)
    print(f"Built {path}: {len(repo.retailers)} retailers, {len(repo.products)} SKUs, "
          f"{sum(len(v) for v in repo.history.values())} history rows, {len(repo.stock)} stock rows, "
          f"{len(repo.scenarios)} scenarios")
