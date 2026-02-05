import sqlite3
from datetime import datetime
from typing import Annotated, Optional, Literal, TypedDict, List, Union

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START, add_messages
from langgraph.types import interrupt
from langgraph.prebuilt import ToolNode

# --- 1. Database Setup ---
DB_PATH = "expenses.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                amount REAL NOT NULL,
                category TEXT NOT NULL,
                note TEXT,
                counterparty TEXT
            )
        """)
init_db()

# --- 2. Tool Definitions ---

@tool
def record_expense(
    amount: Annotated[float, "Số tiền. ÂM nếu là chi tiêu, DƯƠNG nếu là thu nhập."],
    category: Annotated[str, "Hạng mục: Mua sắm, Tiền lương, Du lịch, Giải trí, Học phí, Nhà ở, Ăn uống, Khác"],
    note: Annotated[Optional[str], "Ghi chú chi tiết"] = None,
    counterparty: Annotated[Optional[str], "Người nhận/người gửi"] = None,
    timestamp: Annotated[Optional[str], "Định dạng dd/mm/yyyy. Mặc định là hôm nay."] = None
) -> str:
    """Ghi lại một giao dịch tài chính mới."""
    try:
        dt_obj = datetime.strptime(timestamp, "%d/%m/%Y") if timestamp else datetime.now()
        db_timestamp = dt_obj.strftime("%Y-%m-%d")
    except ValueError:
        return "Lỗi: Định dạng ngày phải là dd/mm/yyyy."

    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO transactions (timestamp, amount, category, note, counterparty) VALUES (?, ?, ?, ?, ?)",
            (db_timestamp, amount, category, note, counterparty)
        )
        return f"Thành công: Đã ghi nhận ID {cur.lastrowid}."

@tool
def query_expenses(sql_query: Annotated[str, "SQL query cho bảng 'transactions'. Các cột: id, timestamp, amount, category, note, counterparty."]) -> str:
    """Truy vấn lịch sử chi tiêu bằng SQL."""
    with sqlite3.connect(DB_PATH) as conn:
        try:
            cur = conn.cursor()
            cur.execute(sql_query)
            return str(cur.fetchall())
        except Exception as e:
            return f"Lỗi SQL: {e}"

# --- 3. State & Logic ---

class AgentState(TypedDict):
    # use add_messages to append to history instead of overwriting
    messages: Annotated[List[BaseMessage], add_messages]

# Define LLM once
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash") # Use stable version
tools = [record_expense, query_expenses]
llm_with_tools = llm.bind_tools(tools)

def call_gemini(state: AgentState):
    system_prompt = SystemMessage(content=f"""Bạn là trợ lý quản lý tài chính. Nhiệm vụ của bạn là:
1. Giúp người dùng ghi lại lịch sử giao dịch 
2. Giúp người dùng truy vấn lịch sử giao dịch
3. Trả lời câu hỏi như bình thường ở các trường hợp khác
                                  
Nguyên tắc
- Chi tiêu: Số ÂM. Thu nhập: Số DƯƠNG.
- Từ yêu câu người dùng phân loại giao dịch vào một trong những hạng mục sau: Mua sắm, Tiền lương, Du lịch, Giải trí, Học phí, Nhà ở, Ăn uống, Khác.
""")
    response = llm_with_tools.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def human_confirmation_node(state: AgentState):
    """
    Node này tạm dừng luồng để chờ xác nhận từ người dùng.
    """
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]
    
    # Trigger the interrupt
    conf = interrupt({
        "question": "Bạn có chắc chắn muốn ghi lại giao dịch này không? Trả lời 'yes' để xác nhận, hoặc đưa lý do từ chối.",
        "data": tool_call["args"]
    })

    # If user says yes, we return an empty update (continue to tools)
    if isinstance(conf, str) and conf.lower() == "yes":
        return {"messages": []} 
    
    # If user cancels, we inject a ToolMessage to tell the LLM it was cancelled
    return {
        "messages": [
            ToolMessage(
                tool_call_id=tool_call["id"],
                content=f"Người dùng đã hủy yêu cầu: {conf}"
            )
        ]
    }

def router(state: AgentState):
    last_message = state["messages"][-1]
    if not last_message.tool_calls:
        return END
    
    # If the LLM wants to record, go to confirmation
    if any(tc["name"] == "record_expense" for tc in last_message.tool_calls):
        # We check if the confirmation ToolMessage is already there
        # to avoid infinite loops
        if any(isinstance(m, ToolMessage) for m in state["messages"][-1:]):
             return "tools"
        return "confirmation"
    
    return "tools"

# --- 4. Building the Graph ---

builder = StateGraph(AgentState)
builder.add_node("agent", call_gemini)
builder.add_node("confirmation", human_confirmation_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", router, {
    "confirmation": "confirmation",
    "tools": "tools",
    END: END
})
# After confirmation, it goes to tools (if confirmed) or back to agent (if rejected)
builder.add_edge("confirmation", "tools")
builder.add_edge("tools", "agent")

graph = builder.compile()