# Expense Tracking Agent

A LangGraph-based agent for tracking expenses and querying expense data.

## Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

Setup environment variable for Gemini and Langsmith in .env file. Refer to .env.example.

## Running the Server

Start the LangGraph development server with LangSmith integration:
```bash
langgraph dev
```

This will:
- Start the local LangGraph server
- Connect to LangSmith cloud for monitoring and debugging
- Enable the LangGraph Studio interface
