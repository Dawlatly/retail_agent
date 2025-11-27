import sqlite3
from rich import print


class SQLiteTool:
    def __init__(self, path="data/northwind.sqlite"):
        self.path = path

    def introspect_schema(self):
        conn = sqlite3.connect(self.path)
        cur = conn.cursor()

        schema = {}

        # Get views first (prefer lowercase views)
        cur.execute("SELECT name FROM sqlite_master WHERE type='view';")
        views = [row[0] for row in cur.fetchall()]

        # Include lowercase compatibility views
        preferred_views = ["orders", "order_items", "products", "customers"]
        for view in views:
            if view in preferred_views:
                cur.execute(f"PRAGMA table_info('{view}')")
                cols = [row[1] for row in cur.fetchall()]
                schema[view] = cols

        # Then get tables, but use lowercase aliases for common tables
        cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cur.fetchall()]

        # Map of canonical table names to preferred lowercase names
        # SQLite is case-insensitive, so we can use lowercase in queries
        table_aliases = {
            "Orders": "orders",
            "Order Details": "order_items",
            "Products": "products",
            "Customers": "customers",
            "Categories": "categories",
        }

        for table in tables:
            # Skip internal tables
            if table == "sqlite_sequence":
                continue

            # Use lowercase alias if available, otherwise use original name
            display_name = table_aliases.get(table, table)

            # Skip if we already have a view with this name
            if display_name in schema:
                continue

            cur.execute(f"PRAGMA table_info('{table}')")
            cols = [row[1] for row in cur.fetchall()]
            schema[display_name] = cols

        conn.close()
        return schema

    def run_query(self, sql):
        try:
            conn = sqlite3.connect(self.path)
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description] if cur.description else []
            conn.close()
            return {"success": True, "rows": rows, "columns": cols, "error": None}
        except Exception as e:
            print(f"[red]SQL Error: {e}[/red]")
            return {"success": False, "rows": [], "columns": [], "error": str(e)}
