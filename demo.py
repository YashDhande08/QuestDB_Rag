from rag import answer_question

# Sample table schema
table_schema = {
    "table_name": "sensor_data",
    "columns": [
        {"name": "device_id", "type": "STRING"},
        {"name": "temperature", "type": "DOUBLE"},
        {"name": "ts", "type": "TIMESTAMP"},
    ],
    "partition_by": "DAY",
    "wal_enabled": True,
}

# Ask a question
question = "what is the meaning of the column 'device_id' in the table 'sensor_data'?"

# Get answer
answer, docs = answer_question(table_schema, question)

# Print results
print("Retrieved documents:")
for doc in docs:
    print(f"- {doc['title']} ({doc['source_url']})")

print("\nAnswer:")
print(answer)


