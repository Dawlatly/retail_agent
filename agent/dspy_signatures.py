import dspy
from agent.dspy_config import init_dspy

# Initialize DSPy with Ollama before creating programs
init_dspy()


router_sig = dspy.Signature(
    "question -> label",
    """Classify the question as "rag", "sql", or "hybrid" based on what information is needed.

AVAILABLE DOCUMENTS:
- marketing_calendar.md: Marketing campaign dates and product focus (e.g., "Summer Beverages 1997: 1997-06-01 to 1997-06-30")
- kpi_definitions.md: KPI formulas (AOV, Gross Margin calculations)
- product_policy.md: Return policies and product rules
- catalog.md: Product categories reference

CLASSIFICATION CRITERIA:

"rag" - Answerable from documents only, no database queries needed:
- Questions about policies, definitions, or document content
- Examples:
  * "According to the product policy, what is the return window for beverages?"
  * "What is the definition of AOV?"
  * "What dates are covered by Summer Beverages 1997?"

"sql" - Requires database queries only, no document context needed:
- Questions about data, counts, aggregations from the database
- Examples:
  * "How many orders were placed?"
  * "Top 3 products by revenue all-time"
  * "Total revenue from all orders"

"hybrid" - Requires BOTH documents AND database queries:
- Questions that reference document content (dates, KPIs, policies) AND need SQL
- Examples:
  * "What was AOV during Winter Classics 1997?" (needs calendar dates + SQL)
  * "Total revenue from Beverages during Summer Beverages 1997" (needs dates + SQL)
  * "Top customer by gross margin in 1997" (needs KPI formula + SQL)

Return only: "rag", "sql", or "hybrid".""",
)


nl2sql_sig = dspy.Signature(
    "question, constraints, schema, retrieved -> sql",
    """Generate a valid SQLite SQL query to answer the question.

The 'retrieved' parameter contains relevant document chunks that may include:
- Marketing calendar dates
- KPI formulas
- Product policies and categories

Use information from retrieved chunks to:
- Extract date ranges for WHERE clauses
- Apply KPI formulas in SELECT/calculations
- Reference categories or policies mentioned in documents

CRITICAL RULES:
1. Output ONLY the SQL query, no comments, no explanations, no markdown, no rationale
2. Use SQLite syntax ONLY (NOT MySQL, NOT SQL Server):
   - For date arithmetic: use julianday() function, NOT DATEDIFF
   - Example: (julianday('now') - julianday(date_column)) for days difference
   - Use datetime() and date() functions for date operations
3. Use exact table and column names from the provided schema
4. Prefer lowercase table names (orders, order_items, products, customers, categories) - no quotes needed
5. JOIN all tables you reference - if you use a column from a table, that table MUST be in FROM/JOIN
6. The schema shows available tables and columns - use only these exact names
7. Your output must be a complete, executable SQL query with proper JOINs
8. Example: SELECT p.ProductName FROM products p JOIN categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = 'Beverages';

REPAIR MODE:
If constraints contain 'previous_sql_error', the previous SQL failed with that error. Fix the issue:
- Check for syntax errors (missing keywords, typos, incomplete statements)
- Verify all table/column names exist in the schema
- Ensure proper JOIN syntax
- Fix date function usage (use julianday, not DATEDIFF)

Return ONLY the SQL statement, nothing else.""",
)


synth_sig = dspy.Signature(
    "question, sql_rows, retrieved, format_hint -> final_answer, reasoning, citations",
    """Synthesize the final answer from SQL results and retrieved documents.

INPUTS:
- question: The user's question
- sql_rows: Formatted SQL query results (columns and rows)
- retrieved: Formatted retrieved document chunks with chunk IDs
- format_hint: Required output format (int, float, dict, list, etc.)

OUTPUT FORMAT - Use field headers followed by values:
final_answer: [value matching format_hint exactly]
reasoning: [1-2 sentences maximum]
citations: [list of citation strings]

EXAMPLES:
For format_hint "int":
```json
{{
        "final_answer": 14,
"reasoning": "The return window for unopened beverages is 14 days per product policy.",
"citations": ["product_policy::chunk0"]}}
```
For format_hint "float":
```json
{{
        "final_answer": 123.45,
"reasoning": "AOV calculated by dividing total revenue by number of orders.",
"citations": ["Orders", "kpi_definitions::chunk1"]
}}

For format_hint "category:str, quantity:int":
```json
{{
        "final_answer": ```json{{"category": "Beverages", "quantity": 100}}```,
"reasoning": "Beverages category had the highest quantity sold.",
"citations": ["orders", "products"]
}}
CRITICAL: Use the sql_rows data to calculate the answer. Match format_hint exactly.
CRTICIAL: DO NOT add placeholder values like "N/A" or "Unknown" in the final answer. If the answer is not available, return None.""",
)


router_program = dspy.ChainOfThought(router_sig)
nl2sql_program = dspy.ChainOfThought(nl2sql_sig)
# Use Predict instead of ChainOfThought for synthesizer to avoid parsing issues
synthesizer_program = dspy.ChainOfThought(synth_sig)


def load_optimized_nl2sql():
    """Load optimized NL2SQL program if available.

    Uses ChainOfThought to match the original nl2sql_program.
    The optimized program contains few-shot examples from LabeledFewShot.
    """
    import os

    optimized_path = os.path.join(
        os.path.dirname(__file__), "nl2sql_program_optimized.json"
    )
    if os.path.exists(optimized_path):
        # Use ChainOfThought to match the original program
        optimized = dspy.ChainOfThought(nl2sql_sig)
        optimized.load(optimized_path)
        return optimized
    return nl2sql_program
