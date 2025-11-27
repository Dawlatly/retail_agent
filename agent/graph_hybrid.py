from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from typing import Any, Dict, List
import re
from agent.dspy_signatures import router_program, nl2sql_program, synthesizer_program
from agent.rag.retrieval import Retriever
from agent.tools.sqlite_tool import SQLiteTool
from rich import print


class AgentState(BaseModel):
    id: str = ""
    question: str = ""
    format_hint: str = ""
    retrieved_chunks: List[Dict[str, Any]] = []
    constraints: Dict[str, Any] = Field(default_factory=dict)
    sql: str = ""
    sql_result: Dict[str, Any] = Field(default_factory=dict)
    final_answer: Any = None
    explanation: str = ""
    citations: List[str] = Field(default_factory=list)
    attempts: int = 0


class HybridAnalyticsGraph:
    def __init__(self):
        self.graph = StateGraph(AgentState)
        self.retriever = Retriever()
        self.sqlite = SQLiteTool()

        self.graph.add_node("router", self.route)
        self.graph.add_node("retrieval", self.retrieve_docs)
        self.graph.add_node("planner", self.plan)
        self.graph.add_node("nl2sql", self.gen_sql)
        self.graph.add_node("executor", self.execute_sql)
        self.graph.add_node("synthesizer", self.synthesize)
        self.graph.add_node("repair", self.repair)

        self.graph.set_entry_point("router")

        # Router conditional: route based on classification
        def router_condition(state: AgentState):
            route = state.constraints.get("route", "hybrid")
            return route  # Returns "rag", "sql", or "hybrid"

        self.graph.add_conditional_edges(
            "router",
            router_condition,
            {
                "rag": "retrieval",  # RAG-only: retrieval then synthesizer
                "sql": "planner",  # SQL-only: skip retrieval, go straight to SQL
                "hybrid": "retrieval",  # Hybrid: retrieval then SQL
            },
        )

        # After retrieval, route based on classification
        def retrieval_condition(state: AgentState):
            route = state.constraints.get("route", "hybrid")
            if route == "rag":
                return "synthesizer"  # Skip SQL for RAG-only
            else:
                return "planner"  # Continue to SQL for hybrid (sql already skipped retrieval)

        self.graph.add_conditional_edges(
            "retrieval",
            retrieval_condition,
            {
                "synthesizer": "synthesizer",
                "planner": "planner",
            },
        )

        self.graph.add_edge("planner", "nl2sql")
        self.graph.add_edge("nl2sql", "executor")
        self.graph.add_edge("synthesizer", END)

        def executor_condition(state: AgentState):
            return "ok" if state.sql_result.get("success", False) else "error"

        self.graph.add_conditional_edges(
            "executor",
            executor_condition,
            {
                "ok": "synthesizer",
                "error": "repair",
            },
        )

        def repair_condition(state: AgentState):
            return "retry" if state.attempts < 2 else "give_up"

        self.graph.add_conditional_edges(
            "repair",
            repair_condition,
            {
                "retry": "nl2sql",
                "give_up": "synthesizer",
            },
        )

        self.app = self.graph.compile()

    ###################################################################
    # NODE: Router
    ###################################################################
    def route(self, state: AgentState) -> AgentState:
        label = router_program(question=state.question).label
        print(f"[bold yellow]Router chose: {label}[/bold yellow]")
        state.constraints["route"] = label
        return state

    ###################################################################
    # NODE: Retrieval
    ###################################################################
    def retrieve_docs(self, state: AgentState) -> AgentState:
        chunks = self.retriever.retrieve(state.question, top_k=5)
        print(f"[dim]Retrieved chunks:[/dim] {chunks}")
        state.retrieved_chunks = chunks
        return state

    ###################################################################
    # NODE: Planner
    ###################################################################
    def plan(self, state: AgentState) -> AgentState:
        # TODO: parse date ranges, categories, KPI formulas from doc chunks
        # Minimal implementation:
        constraints = {"dates": [], "category": None, "kpi": None}
        state.constraints.update(constraints)
        return state

    ###################################################################
    # NODE: NL2SQL (DSPy optimized)
    ###################################################################
    def gen_sql(self, state: AgentState) -> AgentState:
        schema = self.sqlite.introspect_schema()
        # Format schema as a readable string for better LLM understanding
        schema_str = self._format_schema_for_llm(schema)

        # Format constraints for the model (including error info if in repair mode)
        constraints_str = self._format_constraints(state.constraints)

        # Format retrieved chunks for the model (for hybrid questions)
        retrieved_str = self._format_retrieved_for_sql(state.retrieved_chunks)

        result = nl2sql_program(
            question=state.question,
            constraints=constraints_str,
            schema=schema_str,
            retrieved=retrieved_str,
        )
        raw_sql = result.sql
        print(f"[dim]Raw SQL output:[/dim] {raw_sql[:300]}...")

        # Clean up SQL: remove markdown, comments, and extra text
        sql = self._clean_sql(raw_sql)

        # Validate SQL - reject obviously invalid queries
        if not sql or sql.strip() == "SELECT;" or len(sql.strip()) < 10:
            print(f"[red]Invalid SQL detected:[/red] {sql}")
            # Try to get rationale if available (ChainOfThought adds this)
            if hasattr(result, "rationale"):
                print(f"[dim]Model rationale:[/dim] {result.rationale}")
            sql = ""  # Set empty to trigger repair

        state.sql = sql
        print(f"[cyan]Generated SQL:[/cyan] {sql}")
        return state

    def _format_constraints(self, constraints: Dict[str, Any]) -> str:
        """Format constraints dictionary as a readable string for the model."""
        if not constraints:
            return "No constraints."

        parts = []

        # Add repair information if present
        if "previous_sql_error" in constraints:
            parts.append(f"PREVIOUS SQL ERROR: {constraints['previous_sql_error']}")
            if "previous_sql" in constraints:
                parts.append(
                    f"Previous SQL (had error): {constraints['previous_sql'][:200]}"
                )
            parts.append("Fix the error in your new SQL query.")

        # Add other constraints
        if "route" in constraints:
            parts.append(f"Route: {constraints['route']}")
        if "force_safe_sql" in constraints:
            parts.append("Use safe SQL syntax only.")

        return "\n".join(parts) if parts else "No constraints."

    def _format_retrieved_for_sql(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks as a readable string for SQL generation."""
        if not retrieved_chunks:
            return "No retrieved documents."

        parts = ["Relevant document information:"]
        for chunk in retrieved_chunks:
            chunk_id = chunk.get("chunk_id", "unknown")
            text = chunk.get("text", "")
            parts.append(f"{chunk_id}: {text}")

        return "\n".join(parts)

    def _format_schema_for_llm(self, schema: Dict[str, List[str]]) -> str:
        """Format schema dictionary as a readable string for the LLM."""
        lines = ["Available tables and columns:"]
        for table, columns in schema.items():
            if table != "sqlite_sequence":  # Skip internal tables
                lines.append(f"  {table}: {', '.join(columns)}")
        return "\n".join(lines)

    def _clean_sql(self, sql: str) -> str:
        """Minimal SQL cleaning - just remove markdown code blocks."""
        if not sql:
            return ""

        # Remove markdown code blocks if present
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"```\s*", "", sql)

        # Just trim whitespace and return
        sql = sql.strip()

        return sql

    ###################################################################
    # NODE: SQL Executor
    ###################################################################
    def execute_sql(self, state: AgentState) -> AgentState:
        result = self.sqlite.run_query(state.sql)
        state.sql_result = result

        if not result["success"]:
            print("[red]SQL error detected — will repair.[/red]")
            return state

        return state

    ###################################################################
    # NODE: Synthesizer
    ###################################################################
    def synthesize(self, state: AgentState) -> Dict[str, Any]:
        # Determine if this is RAG-only (no SQL executed successfully)
        is_rag_only = (
            state.constraints.get("route") == "rag"
            or not state.sql
            or not state.sql_result.get("success")
        )

        # Build citations: SQL tables + RAG chunks
        citations = []

        # Extract SQL table names if SQL was used
        if state.sql and state.sql_result.get("success"):
            sql_tables = self._extract_table_names(state.sql)
            citations.extend(sql_tables)

        # Add RAG chunk citations
        for chunk in state.retrieved_chunks:
            chunk_id = chunk.get("chunk_id")
            if chunk_id and chunk_id not in citations:
                citations.append(chunk_id)

        # Format inputs for better model understanding
        sql_rows = state.sql_result.get("rows", [])
        sql_columns = state.sql_result.get("columns", [])

        # Format SQL rows as a readable string
        if sql_rows and sql_columns:
            sql_data_str = f"Columns: {', '.join(sql_columns)}\n"
            sql_data_str += "Rows:\n"
            for i, row in enumerate(sql_rows[:10]):  # Limit to first 10 rows
                sql_data_str += f"  Row {i + 1}: {dict(zip(sql_columns, row))}\n"
            if len(sql_rows) > 10:
                sql_data_str += f"  ... ({len(sql_rows) - 10} more rows)\n"
        else:
            sql_data_str = "No SQL data available."

        # Format retrieved chunks as a readable string
        retrieved_str = ""
        for chunk in state.retrieved_chunks:
            chunk_id = chunk.get("chunk_id", "unknown")
            text = chunk.get("text", "")[:200]  # Limit text length
            retrieved_str += f"{chunk_id}: {text}\n"

        print(f"[dim]SQL data preview:[/dim] {sql_data_str[:200]}...")
        print(f"[dim]Retrieved chunks:[/dim] {len(state.retrieved_chunks)} chunks")

        # Handle RAG-only or failed SQL cases
        if is_rag_only and not state.sql_result.get("success"):
            # RAG-only or SQL failed - use only RAG
            out = synthesizer_program(
                question=state.question,
                sql_rows=sql_data_str,
                retrieved=retrieved_str,
                format_hint=state.format_hint,
            )
            answer = out.final_answer
            explanation = out.reasoning
            # Citations already built above (only RAG chunks)
        else:
            # Hybrid or SQL-only - use both SQL results and RAG
            out = synthesizer_program(
                question=state.question,
                sql_rows=sql_data_str,
                retrieved=retrieved_str,
                format_hint=state.format_hint,
            )
            answer = out.final_answer
            explanation = out.reasoning

        # Ensure explanation is <= 2 sentences
        explanation = self._truncate_explanation(explanation)

        return {
            "id": state.id,
            "final_answer": answer,
            "sql": state.sql if not is_rag_only else "",
            "confidence": 0.0,  # As per contract example
            "explanation": explanation,
            "citations": citations,
        }

    def _extract_table_names(self, sql: str) -> List[str]:
        """Extract table names from SQL query for citations."""
        # Common Northwind table names (canonical and lowercase views)
        northwind_tables = {
            "orders",
            "order_items",
            "order details",
            "products",
            "customers",
            "categories",
            "suppliers",
            "employees",
            "shippers",
        }

        found_tables = []

        # Check for each table name
        for table in northwind_tables:
            # Match table name in FROM, JOIN, etc.
            pattern = rf"\b{re.escape(table)}\b"
            if re.search(pattern, sql, re.IGNORECASE):
                # Use canonical name for citations
                if table == "order_items":
                    found_tables.append("Order Details")
                elif table == "orders":
                    found_tables.append("Orders")
                elif table == "products":
                    found_tables.append("Products")
                elif table == "customers":
                    found_tables.append("Customers")
                elif table == "categories":
                    found_tables.append("Categories")
                elif table == "suppliers":
                    found_tables.append("Suppliers")
                elif table == "employees":
                    found_tables.append("Employees")
                elif table == "shippers":
                    found_tables.append("Shippers")
                else:
                    found_tables.append(table.title())

        return found_tables

    def _truncate_explanation(self, explanation: str) -> str:
        """Ensure explanation is <= 2 sentences."""
        sentences = re.split(r"[.!?]+\s+", explanation.strip())
        if len(sentences) <= 2:
            return explanation

        # Take first 2 sentences and add period if needed
        result = ". ".join(sentences[:2])
        if not result.endswith((".", "!", "?")):
            result += "."
        return result

    ###################################################################
    # NODE: Repair Loop
    ###################################################################
    def repair(self, state: AgentState) -> AgentState:
        state.attempts += 1
        print(f"[magenta]Repair attempt {state.attempts}[/magenta]")

        # Pass the SQL error to help the model fix it
        sql_error = state.sql_result.get("error", "")
        previous_sql = state.sql

        if sql_error:
            print(f"[yellow]Previous SQL error:[/yellow] {sql_error}")
            state.constraints["previous_sql_error"] = sql_error
            state.constraints["previous_sql"] = previous_sql

        # Add repair-specific constraints
        state.constraints["force_safe_sql"] = True
        state.constraints["repair_attempt"] = state.attempts

        return state

    ###################################################################
    # RUN
    ###################################################################
    def run(self, item: Dict[str, Any]) -> Dict[str, Any]:
        init_state = AgentState(
            id=item["id"],
            question=item["question"],
            format_hint=item.get("format_hint", ""),
        )
        out = self.app.invoke(init_state)
        return out
